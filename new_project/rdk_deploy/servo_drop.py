#!/usr/bin/env python3
"""
Three-step servo release controller.

Subscribe to /pr_select. Commands 0x0B, 0x0C, and 0x0D move the same servo to
three fixed release positions. Each command is executed only once; repeated
commands are ignored by this node. Flight-controller ACKs are handled in
fc_bridge.py.
"""

import os
import errno
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32


SERVO_PIN = 32
SYSFS_CHIP = "pwmchip0"
SYSFS_CHANNEL = 0
PERIOD_NS = 20_000_000

# Duty cycle = pulse_us / 20000us * 100.
DUTY = {
    "begin": 2.0,   # 400us, initial position
    "first": 5.0,   # 1000us, command 0x0B
    "second": 7.0,  # 1400us, command 0x0C
    "third": 9.5,   # 1900us, command 0x0D
}

DROP_MAP = {
    0x0B: "first",
    0x0C: "second",
    0x0D: "third",
}


class SysfsPWM:
    def __init__(self, chip: str, channel: int):
        self._chip_path = f"/sys/class/pwm/{chip}"
        self._path = f"{self._chip_path}/pwm{channel}"
        self._channel = channel
        self.reset_to_duty(DUTY["begin"])

    def _reset_channel(self):
        self._disable()
        if os.path.exists(self._path):
            try:
                with open(f"{self._chip_path}/unexport", "w") as f:
                    f.write(str(self._channel))
                time.sleep(0.1)
            except OSError:
                pass
        with open(f"{self._chip_path}/export", "w") as f:
            f.write(str(self._channel))
        time.sleep(0.1)

    def _write(self, attr: str, value: int):
        with open(f"{self._path}/{attr}", "w") as f:
            f.write(str(value))

    def _disable(self):
        try:
            self._write("enable", 0)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOENT):
                raise

    def _duty_to_ns(self, duty: float) -> int:
        ns = int(PERIOD_NS * duty / 100)
        return max(0, min(ns, PERIOD_NS))

    def reset_to_duty(self, duty: float):
        ns = self._duty_to_ns(duty)
        self._reset_channel()
        self._write("period", PERIOD_NS)
        self._write("duty_cycle", ns)
        self._write("enable", 1)

    def set_duty(self, duty: float):
        ns = self._duty_to_ns(duty)
        self._write("period", PERIOD_NS)
        self._write("duty_cycle", ns)
        self._write("enable", 1)

    def stop(self):
        self._write("enable", 0)


class ServoDropNode(Node):
    def __init__(self):
        super().__init__("servo_drop")
        self._pwm = None
        self._done_cmds = set()
        self._init_pwm()
        self.create_subscription(Int32, "/pr_select", self._on_cmd, 10)
        self.get_logger().info("servo_drop ready: waiting for 0x0B/0x0C/0x0D")

    def _init_pwm(self):
        self._pwm = SysfsPWM(SYSFS_CHIP, SYSFS_CHANNEL)
        self.get_logger().info(
            f"servo pin={SERVO_PIN}, sysfs={SYSFS_CHIP}/pwm{SYSFS_CHANNEL}, "
            f"init begin duty={DUTY['begin']}% ({self._pulse_us(DUTY['begin'])}us)"
        )

    def _on_cmd(self, msg: Int32):
        cmd = int(msg.data) & 0xFF
        if cmd not in DROP_MAP:
            return

        pos = DROP_MAP[cmd]
        duty = DUTY[pos]

        if cmd in self._done_cmds:
            self.get_logger().info(
                f"drop command ignored: cmd=0x{cmd:02X} already executed at {pos}"
            )
            return

        if self._pwm is None:
            self.get_logger().error(f"PWM not initialized; cannot execute cmd=0x{cmd:02X}")
            return

        self._pwm.set_duty(duty)
        self._done_cmds.add(cmd)
        self.get_logger().info(
            f"drop executed: cmd=0x{cmd:02X} -> {pos}, duty={duty}% ({self._pulse_us(duty)}us)"
        )

    @staticmethod
    def _pulse_us(duty: float) -> int:
        return int(duty * 200)

    def destroy_node(self):
        if self._pwm is not None:
            self._pwm.stop()
        super().destroy_node()


def main():
    rclpy.init()
    node = ServoDropNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
