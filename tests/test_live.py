import os
import signal
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from ova import cli, live
from ova.audio import RATE
from ova.live import HEADER, MAGIC, STOPPED, DaemonError, Ring, live_channels

JFK = Path(__file__).parent / "data" / "jfk.wav"


class FakeDaemon:
    """Writes one ring the way ova-daemon does."""

    def __init__(self, path: Path, capacity: int = 1000):
        size = HEADER.itemsize + 4 * capacity
        memory = np.memmap(path, np.uint8, mode="w+", shape=size)
        self.header = memory[: HEADER.itemsize].view(HEADER)
        self.samples = memory[HEADER.itemsize :].view(np.float32)
        self.header["version"], self.header["rate"] = 1, RATE
        self.header["capacity"], self.header["state"] = capacity, 1
        self.header["magic"] = MAGIC

    def reserve(self, count: int) -> None:
        self.header["reserve"] = self.header["write"] + count

    def write(self, samples: np.ndarray) -> None:
        pos = int(self.header["write"][0])
        self.reserve(len(samples))
        slots = np.arange(pos, pos + len(samples)) % len(self.samples)
        self.samples[slots] = samples
        self.header["write"] = pos + len(samples)

    def stop(self) -> None:
        self.header["state"] = STOPPED


def ramp(start: int, end: int) -> np.ndarray:
    return np.arange(start, end, dtype=np.float32)


def test_ring_starts_at_the_newest_sample_and_wraps(tmp_path):
    daemon = FakeDaemon(tmp_path / "ring")
    daemon.write(ramp(1, 901))
    ring = Ring(tmp_path / "ring")
    assert len(ring.read()) == 0
    daemon.write(ramp(901, 1301))
    np.testing.assert_array_equal(ring.read(), ramp(901, 1301))
    assert ring.lost == 0


def test_lost_samples_come_back_as_silence(tmp_path):
    daemon = FakeDaemon(tmp_path / "ring")
    ring = Ring(tmp_path / "ring")
    for start in range(1, 1501, 500):
        daemon.write(ramp(start, start + 500))
    samples = ring.read()
    assert len(samples) == 1500 and ring.lost == 500
    assert not samples[:500].any()
    np.testing.assert_array_equal(samples[500:], ramp(501, 1501))


def test_samples_being_overwritten_are_not_returned(tmp_path):
    daemon = FakeDaemon(tmp_path / "ring")
    ring = Ring(tmp_path / "ring")
    daemon.write(ramp(1, 1001))
    daemon.reserve(100)  # the daemon is in the middle of the next block
    samples = ring.read()
    assert len(samples) == 1000 and ring.lost == 100
    assert not samples[:100].any()
    np.testing.assert_array_equal(samples[100:], ramp(101, 1001))


def test_ring_rejects_missing_empty_and_foreign_files(tmp_path):
    with pytest.raises(DaemonError, match="not running"):
        Ring(tmp_path / "missing")
    (tmp_path / "empty").touch()
    with pytest.raises(DaemonError, match="not running"):
        Ring(tmp_path / "empty")
    (tmp_path / "zeros").write_bytes(bytes(1000))
    with pytest.raises(DaemonError, match="unsupported"):
        Ring(tmp_path / "zeros")


def test_live_channels_end_with_the_daemon_and_keep_its_last_samples(tmp_path):
    daemon = FakeDaemon(tmp_path / "ring")
    rings = {"me": Ring(tmp_path / "ring")}
    daemon.write(ramp(1, 11))
    daemon.stop()
    blocks = list(live_channels(rings, lambda: False))
    assert [channel for channel, _ in blocks] == ["me"]
    np.testing.assert_array_equal(blocks[0][1], ramp(1, 11))


def test_live_channels_fail_when_audio_stops_coming(tmp_path):
    FakeDaemon(tmp_path / "ring")
    rings = {"me": Ring(tmp_path / "ring")}
    with pytest.raises(DaemonError, match="stopped delivering"):
        list(live_channels(rings, lambda: False, timeout_s=0.1))


def test_record_live_without_the_daemon(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "open_rings", lambda: live.open_rings(tmp_path))
    with pytest.raises(SystemExit, match="ova-daemon is not running"):
        cli.main(["record", "--live", "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_record_live_finishes_on_ctrl_c(tmp_path, monkeypatch, capsys):
    with wave.open(str(JFK)) as wav:
        speech = np.frombuffer(wav.readframes(wav.getnframes()), "<i2") / 32768
    daemons = [
        FakeDaemon(tmp_path / name, capacity=30 * RATE)
        for name in ("ova-monitor", "ova-mic")
    ]
    monkeypatch.setattr(cli, "open_rings", lambda: live.open_rings(tmp_path))
    previous = signal.getsignal(signal.SIGINT)

    def talk() -> None:
        time.sleep(1)
        for daemon in daemons:
            daemon.write(speech)
        time.sleep(1)
        os.kill(os.getpid(), signal.SIGINT)

    thread = threading.Thread(target=talk)
    thread.start()
    try:
        cli.main(
            ["record", "--live", "--out", str(tmp_path / "out")]
            + ["--model", "tiny", "--device", "cpu", "--language", "en"]
        )
    finally:
        thread.join()
        signal.signal(signal.SIGINT, previous)
    printed = capsys.readouterr().out
    assert "Me: " in printed and "Others: " in printed
    text = (tmp_path / "out" / "transcript.md").read_text(encoding="utf-8")
    assert text.lower().count("country") >= 2
