"""Low-level flight control for the Mavic 2 Pro.

The attitude and altitude loop is taken from the Webots mavic2pro_patrol
example (Cyberbotics, Apache License 2.0). On top of it, a velocity controller
moves the drone in any horizontal direction without turning, and a small yaw
loop holds the initial heading, so the camera image keeps the same
orientation during the whole search.
"""

import math

# Attitude/altitude constants from the Webots example (found empirically)
K_VERTICAL_THRUST = 68.5
K_VERTICAL_OFFSET = 0.6
K_VERTICAL_P = 3.0
K_ROLL_P = 50.0
K_PITCH_P = 30.0

# Horizontal velocity control. In the first test a constant tilt command of 2
# gave a steady speed of about 0.87 m/s, i.e. roughly 2.3 command units per m/s.
# A command of 8 applied in one step flipped the drones, so the command is
# limited to 3 and may only change gradually (slew limit).
K_FEEDFORWARD = 2.3       # command per m/s of desired speed
K_VELOCITY = 0.3          # command per m/s of speed error
VELOCITY_FILTER_TIME = 0.3  # s; GPS-differenced speed is noisy and made the drones shake
MAX_TILT_COMMAND = 3.0
TILT_SLEW = 2.0           # maximum change of the command per second

# Heading hold
K_YAW = 0.3
MAX_YAW_COMMAND = 0.4

MOTOR_NAMES = ["front left propeller", "front right propeller",
               "rear left propeller", "rear right propeller"]


def clamp(value, low, high):
    """Limit a value to the range [low, high]."""
    return max(low, min(value, high))


def wrap_angle(angle):
    """Wrap an angle to the range [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Flight:
    """Low-level controller: holds altitude and heading and tracks a horizontal velocity."""
    def __init__(self, robot, timestep):
        """Enable the IMU, GPS and gyro and put the four motors in velocity mode."""
        self.dt = timestep / 1000.0
        self.imu = robot.getDevice("inertial unit")
        self.gps = robot.getDevice("gps")
        self.gyro = robot.getDevice("gyro")
        for sensor in (self.imu, self.gps, self.gyro):
            sensor.enable(timestep)
        self.motors = [robot.getDevice(name) for name in MOTOR_NAMES]
        for motor in self.motors:
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)

        self.target_altitude = 0.0
        self.heading_ref = None
        self.x = self.y = self.altitude = 0.0
        self.roll = self.pitch = self.yaw = 0.0
        self.vx = self.vy = 0.0
        self._last_xy = None
        self._forward_cmd = self._left_cmd = 0.0

    def read_sensors(self):
        """Update position, attitude and a filtered horizontal speed from the sensors."""
        self.roll, self.pitch, self.yaw = self.imu.getRollPitchYaw()
        self.x, self.y, self.altitude = self.gps.getValues()
        if self._last_xy is not None:
            # Low-pass filtered speed from successive GPS positions
            alpha = self.dt / (VELOCITY_FILTER_TIME + self.dt)
            self.vx += alpha * ((self.x - self._last_xy[0]) / self.dt - self.vx)
            self.vy += alpha * ((self.y - self._last_xy[1]) / self.dt - self.vy)
        self._last_xy = (self.x, self.y)
        if self.heading_ref is None:
            self.heading_ref = self.yaw

    def update(self, vx_des=0.0, vy_des=0.0):
        """Track a horizontal velocity (world frame, m/s) at the target altitude."""
        cos_y, sin_y = math.cos(self.yaw), math.sin(self.yaw)
        forward_des = cos_y * vx_des + sin_y * vy_des
        left_des = -sin_y * vx_des + cos_y * vy_des
        forward = cos_y * self.vx + sin_y * self.vy
        left = -sin_y * self.vx + cos_y * self.vy

        forward_cmd = K_FEEDFORWARD * forward_des + K_VELOCITY * (forward_des - forward)
        left_cmd = K_FEEDFORWARD * left_des + K_VELOCITY * (left_des - left)
        # Close to the ground the drone only climbs or descends.
        if self.altitude < 1.0:
            forward_cmd = left_cmd = 0.0
        forward_cmd = clamp(forward_cmd, -MAX_TILT_COMMAND, MAX_TILT_COMMAND)
        left_cmd = clamp(left_cmd, -MAX_TILT_COMMAND, MAX_TILT_COMMAND)

        step = TILT_SLEW * self.dt
        self._forward_cmd += clamp(forward_cmd - self._forward_cmd, -step, step)
        self._left_cmd += clamp(left_cmd - self._left_cmd, -step, step)

        pitch_d = -self._forward_cmd
        roll_d = self._left_cmd
        yaw_d = clamp(K_YAW * wrap_angle(self.heading_ref - self.yaw),
                      -MAX_YAW_COMMAND, MAX_YAW_COMMAND)

        roll_rate, pitch_rate, _ = self.gyro.getValues()
        roll_input = K_ROLL_P * clamp(self.roll, -1, 1) + roll_rate + roll_d
        pitch_input = K_PITCH_P * clamp(self.pitch, -1, 1) + pitch_rate + pitch_d

        dz = clamp(self.target_altitude - self.altitude + K_VERTICAL_OFFSET, -1, 1)
        base = K_VERTICAL_THRUST + K_VERTICAL_P * dz ** 3

        self.motors[0].setVelocity(base - yaw_d + pitch_input - roll_input)
        self.motors[1].setVelocity(-(base + yaw_d + pitch_input + roll_input))
        self.motors[2].setVelocity(-(base + yaw_d - pitch_input - roll_input))
        self.motors[3].setVelocity(base - yaw_d - pitch_input + roll_input)

    def is_upset(self):
        """True if the drone has tipped over (crash)."""
        return abs(self.roll) > 1.0 or abs(self.pitch) > 1.0

    def stop_motors(self):
        """Stop all propellers (used on the ground and after a crash)."""
        self._forward_cmd = self._left_cmd = 0.0
        for motor in self.motors:
            motor.setVelocity(0.0)
