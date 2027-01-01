"""Live audio: read the shared-memory ring buffers written by ova-daemon."""

import mmap
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from ova.audio import RATE

SHM = Path("/dev/shm")
RINGS = {"others": "ova-monitor", "me": "ova-mic"}

# The layout of `struct ova_ring` in ova-daemon/src/ring.h.
HEADER = np.dtype(
    {
        "names": ["magic", "version", "rate", "capacity", "state", "reserve", "write"],
        "formats": ["u4", "u4", "u4", "u4", "u4", "u8", "u8"],
        "offsets": [0, 4, 8, 12, 16, 32, 40],
        "itemsize": 64,
    }
)
MAGIC = 0x5241564F
VERSION = 1
STOPPED = 2


class DaemonError(Exception):
    """ova-daemon is not running, or it stopped delivering audio."""


class Ring:
    """One channel of the daemon, read from the moment it is opened.

    `read` always returns as many samples as the daemon wrote since the last
    call, so times stay correct: lost samples come back as silence.
    """

    def __init__(self, path: Path):
        try:
            with path.open("rb") as file:
                memory = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        except (FileNotFoundError, ValueError):  # ValueError: still empty
            raise DaemonError("ova-daemon is not running") from None
        if len(memory) < HEADER.itemsize:
            raise DaemonError(f"{path} is not an ova-daemon buffer")
        self._header = np.frombuffer(memory, HEADER, count=1)
        found = tuple(int(self._get(name)) for name in ("magic", "version", "rate"))
        if found != (MAGIC, VERSION, RATE):
            raise DaemonError(f"{path} has an unsupported format")
        self._capacity = self._get("capacity")
        self._samples = np.frombuffer(
            memory, np.float32, count=self._capacity, offset=HEADER.itemsize
        )
        self._pos = self._get("write")
        self.lost = 0

    def _get(self, name: str) -> int:
        return int(self._header[name][0])

    @property
    def stopped(self) -> bool:
        return self._get("state") == STOPPED

    def _oldest(self) -> int:
        """First position the daemon has not started to overwrite."""
        return self._get("reserve") - self._capacity

    def read(self) -> np.ndarray:
        end = self._get("write")
        start = min(max(self._pos, self._oldest()), end)
        samples = self._samples[np.arange(start, end) % self._capacity]
        # The daemon keeps writing while we copy, so check again afterwards.
        overwritten = min(max(self._oldest() - start, 0), len(samples))
        samples[:overwritten] = 0
        missing = start - self._pos
        self.lost += missing + overwritten
        self._pos = end
        return np.concatenate([np.zeros(missing, np.float32), samples])


def open_rings(shm: Path = SHM) -> dict[str, Ring]:
    return {channel: Ring(shm / name) for channel, name in RINGS.items()}


def live_channels(
    rings: dict[str, Ring],
    stop: Callable[[], bool],
    poll_s: float = 0.02,
    timeout_s: float = 5.0,
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (channel, block) pairs until `stop()` is true or the daemon exits."""
    last_audio = time.monotonic()
    while True:
        # Checked before reading, so the last samples are not missed.
        done = stop() or all(ring.stopped for ring in rings.values())
        for channel, ring in rings.items():
            if len(samples := ring.read()):
                last_audio = time.monotonic()
                yield channel, samples
        if done:
            return
        if time.monotonic() - last_audio > timeout_s:
            raise DaemonError("ova-daemon stopped delivering audio")
        time.sleep(poll_s)
