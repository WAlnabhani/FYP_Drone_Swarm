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
    return name.lower().replace(" ", "_")


class Swarm:
    def __init__(self, runtime_dir, run_id, name):
        self.folder = Path(runtime_dir) / "swarm" / run_id
        self.folder.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.me = tag(name)
        self.sequence = 0

    def _write(self, path, data, attempts=50):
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
        # A missed status is not a problem: the next one follows 0.5 s later.
        self._write(self.folder / f"status_{self.me}.json", status, attempts=10)

    def others(self):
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
        self.sequence += 1
        name = f"{kind}_{self.me}_to_{tag(receiver)}_{self.sequence}.json"
        if not self._write(self.folder / name, dict(payload, sender=self.name), attempts=500):
            raise RuntimeError(f"could not deliver {name}")

    def receive(self, kind):
        messages = []
        for path in sorted(self.folder.glob(f"{kind}_*_to_{self.me}_*.json")):
            try:
                messages.append(json.loads(path.read_text(encoding="utf-8")))
                path.unlink()
            except (OSError, ValueError):
                pass
        return messages
