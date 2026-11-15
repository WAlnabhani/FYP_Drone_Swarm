"""Simulated battery (not Mavic telemetry).

Charge falls with flight time (hovering power) and with distance flown. The
rates follow the DJI Mavic 2 Pro specification: about 31 min maximum flight
time at no wind (100 % / 1860 s = 0.054 %/s), and about 25 min when moving at
search speed, which gives the extra drain per metre. One drone starts the run
with a low charge so that the return, swap and rejoin are shown.
"""

HOVER_DRAIN = 0.055       # % per second in the air (~31 min hover)
MOVE_DRAIN = 0.01         # % per metre flown (~25 min at 1.2 m/s)
RESERVE = 8.0             # % that must remain after landing
RETURN_SPEED = 1.3        # m/s, transit speed used to fly home
LANDING_TIME = 90.0       # s to land from 10 m, including waiting for the pad area


class Battery:
    """Simulated battery charge of one drone, in percent."""
    def __init__(self, percent):
        """Start with the given charge (%)."""
        self.percent = float(percent)

    def drain(self, seconds, metres):
        """Reduce the charge for the time spent in the air and the distance flown."""
        self.percent = max(0.0, self.percent - HOVER_DRAIN * seconds - MOVE_DRAIN * metres)

    @staticmethod
    def needed_to_return(distance_home):
        """Charge needed to fly home, land and keep the reserve."""
        flight_time = distance_home / RETURN_SPEED + LANDING_TIME
        return RESERVE + HOVER_DRAIN * flight_time + MOVE_DRAIN * distance_home

    def must_return(self, distance_home):
        """True when the charge left is just enough to fly home, land and keep the reserve."""
        return self.percent <= self.needed_to_return(distance_home)

    def replace(self):
        """Simulated battery swap at the rescue vehicle: back to 100 %."""
        self.percent = 100.0
