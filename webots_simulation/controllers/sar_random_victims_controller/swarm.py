"""File-based coordination between the drones (shared mission state).

Every drone owns one status file that only it writes. Task transfers and work
requests are small message files addressed to one drone, which deletes them
after reading. Files are written to a temporary name and then renamed, so a
reader never sees a half-written file. Each run uses its own folder.
On Windows the rename fails while another drone is reading the old file, so
it is retried for a short moment.
"""

import json
import os
import time
from pathlib import Path


def tag(name):
    """Turn a drone name such as "SAR Drone 1" into a file-name tag ("sar_drone_1")."""
    return name.lower().replace(" ", "_")


class Swarm:
    """Shared mission state of one drone: its own status file and its message files."""
    def __init__(self, runtime_dir, run_id, name):
        """Create (or reuse) the run folder and remember this drone's name and tag."""
        self.folder = Path(runtime_dir) / "swarm" / run_id
        self.folder.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.me = tag(name)
        self.sequence = 0

    def _write(self, path, data, attempts=50):
        """Write JSON to a temporary file, then rename it so readers never see a partial file.

        The rename is retried because Windows refuses it while another drone is reading.
        Returns True on success.
        """
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data), encoding="utf-8")
        for _ in range(attempts):
            try:
                os.replace(temp, path)
                return True
            except PermissionError:      # file is open in another drone's controller
                time.sleep(0.002)
        return False

    def publish_status(self, status):
        """Overwrite this drone's status file (position, state, battery, pending lanes)."""
        # A missed status is not a problem: the next one follows 0.5 s later.
        self._write(self.folder / f"status_{self.me}.json", status, attempts=10)

    def others(self):
        """Return the latest status of every other drone (unreadable files are skipped)."""
        result = []
        for path in self.folder.glob("status_*.json"):
            if path.stem == f"status_{self.me}":
                continue
            try:
                result.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        return result

    def send(self, kind, receiver, payload):
        """Send one message (e.g. "handoff" or "request") to another drone as its own file."""
        self.sequence += 1
        name = f"{kind}_{self.me}_to_{tag(receiver)}_{self.sequence}.json"
        if not self._write(self.folder / name, dict(payload, sender=self.name), attempts=500):
            raise RuntimeError(f"could not deliver {name}")

    def receive(self, kind):
        """Read and delete all messages of one kind addressed to this drone, oldest first."""
        messages = []
        for path in sorted(self.folder.glob(f"{kind}_*_to_{self.me}_*.json")):
            try:
                messages.append(json.loads(path.read_text(encoding="utf-8")))
                path.unlink()
            except (OSError, ValueError):
                pass
        return messages
