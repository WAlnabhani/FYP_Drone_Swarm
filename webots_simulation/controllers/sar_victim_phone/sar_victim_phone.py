"""Mobile phone carried by a victim (simulated).

Sends a short beacon with the phone's ID once per second through a Webots
radio Emitter (range 30 m, see the world file). The supervisor places the
phone at its victim's position at the start of every run. The phone knows
nothing about where it is; the drones only measure how strong its signal is.
"""

from controller import Robot

BEACON_INTERVAL = 1.0   # s

robot = Robot()
timestep = int(robot.getBasicTimeStep())
emitter = robot.getDevice("phone")
phone_id = robot.getName()
next_beacon = 0.0

while robot.step(timestep) != -1:
    now = robot.getTime()
    if now >= next_beacon:
        next_beacon = now + BEACON_INTERVAL
        emitter.send(phone_id)
