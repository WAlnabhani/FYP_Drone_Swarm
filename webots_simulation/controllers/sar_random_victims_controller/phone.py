"""Phone-signal sensor of one drone (simulated mobile-phone detection).

Every victim carries a phone that sends a short beacon with its ID once per
second (controller sar_victim_phone, a Webots radio Emitter with a 30 m range).
The drone's Receiver hears the beacons of the phones within range and Webots
gives the strength of each one as 1/d^2, d being the distance between the
phone and the drone. This is turned into a received power in dBm with the
free-space path-loss model, plus random shadowing, as a real radio would
measure it. The radio passes through debris, so a phone is heard even when
its owner is completely covered.

While flying at search altitude, the drone keeps one reading per phone every
half second and sends them, tagged with its own position, in small batches to
the rescue vehicle, which locates each phone (sar_random_victims_dispatch.py).
"""

import json
import math
import os
import random

TRANSMIT_POWER_DBM = 0.0     # weak phone signal (unknown to the vehicle, estimated there)
LOSS_AT_1M_DB = 40.0         # free-space path loss at 1 m, 2.4 GHz
SHADOWING_DB = 3.0           # standard deviation of the random variation of the signal
MIN_ALTITUDE = 8.0           # m; readings only at search altitude, not on the ground
SAMPLE_INTERVAL = 0.5        # s between two readings of the same phone
SEND_INTERVAL = 2.0          # s between two batches sent to the vehicle


class PhoneReceiver:
    """Measures the signal strength of nearby phones and reports it to the rescue vehicle."""
    def __init__(self, robot, timestep, drone_name, inbox, seed):
        """Enable the drone's radio receiver and prepare the reading batches."""
        self.receiver = robot.getDevice("phone receiver")
        if self.receiver is None:
            print(f"[{drone_name}] WARNING: no 'phone receiver' device; phone signals are not measured",
                  flush=True)
        else:
            self.receiver.enable(timestep)
        self.drone = drone_name
        self.tag = drone_name.lower().replace(" ", "_")
        self.inbox = inbox
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(seed)
        self.last_reading = {}
        self.batch = []
        self.next_send = 0.0
        self.sequence = 0
        self.readings = 0

    def _packet(self):
        """Return the text of the current radio packet (the phone ID).

        The method name differs between Webots versions, so the available one is used.
        """
        for read in ("getString", "getBytes", "getData"):
            if hasattr(self.receiver, read):
                data = getattr(self.receiver, read)()
                return data if isinstance(data, str) else bytes(data).decode("utf-8")
        raise RuntimeError("Receiver has no method to read a packet")

    def update(self, now, x, y, altitude):
        """Read the beacons heard in this step; send a batch to the vehicle when due."""
        if self.receiver is None:
            return
        heard = {}
        while self.receiver.getQueueLength() > 0:
            heard[self._packet()] = self.receiver.getSignalStrength()
            self.receiver.nextPacket()

        if altitude >= MIN_ALTITUDE:
            for phone, strength in heard.items():
                if now - self.last_reading.get(phone, -1e9) < SAMPLE_INTERVAL or strength <= 0:
                    continue
                self.last_reading[phone] = now
                distance = 1.0 / math.sqrt(strength)
                rssi = (TRANSMIT_POWER_DBM - LOSS_AT_1M_DB - 20.0 * math.log10(distance)
                        + self.rng.gauss(0.0, SHADOWING_DB))
                self.batch.append({"phone": phone, "t": round(now, 2), "x": round(x, 2),
                                   "y": round(y, 2), "z": round(altitude, 2), "rssi": round(rssi, 1)})

        if self.batch and now >= self.next_send:
            self.next_send = now + SEND_INTERVAL
            self._send()

    def _send(self):
        """Send the collected readings to the rescue vehicle as one batch file."""
        self.sequence += 1
        path = self.inbox / f"rssi_{self.tag}_{self.sequence:05d}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"kind": "SAR_PHONE_RSSI_V1", "drone": self.drone,
                                    "readings": self.batch}), encoding="utf-8")
        os.replace(temp, path)
        self.readings += len(self.batch)
        self.batch = []
