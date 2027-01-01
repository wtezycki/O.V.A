"""Spike S4: how much audio do `soundcard` and `ova-daemon` lose?

Both record the same known noise at the same time, from a virtual speaker in
a private PipeWire instance, so nothing is audible and the user's own sound
setup is not touched. Every recorded block is then located in the original
noise: a jump between two blocks is lost audio.

Usage (Linux, needs pipewire-pulse, wireplumber, stress-ng and a built daemon):
    uv run python spikes/s4_capture_loss.py --daemon ../ova-daemon/build/ova-daemon

Result (2027-01-01, i5-12450H, Ubuntu 22.04, PipeWire 0.3.48, one run):
neither loses audio in normal use or under CPU load. soundcard buffers about
65 s for a stalled reader, the daemon 30 s, but only the daemon reports the
loss. After the default speaker changes, soundcard records silence without an
error, while the daemon follows the new speaker and loses nothing.
"""

import argparse
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 16_000
BLOCK = RATE // 10  # 100 ms, as in S1
MATCH = 0.6  # correlation above which a block is found in the original


@dataclass
class Result:
    lost: int | None  # samples missing from the recording, None: it hung
    reported: int | None  # samples the program itself knows it lost


def make_noise(seconds: float) -> np.ndarray:
    return np.random.default_rng(0).uniform(-0.3, 0.3, int(seconds * RATE))


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def count_lost(recorded: np.ndarray, original: np.ndarray) -> int:
    """Samples of `original` missing since the first found block.

    The noise never pauses, so recorded silence is lost audio too.
    """
    size = len(original) + BLOCK
    spectrum = np.fft.rfft(original, size)
    shifts: list[int] = []
    silent = 0
    for start in range(0, len(recorded) - BLOCK + 1, BLOCK):
        block = recorded[start : start + BLOCK]
        if not block.any():
            silent += BLOCK if shifts else 0
            continue
        at = start + shifts[-1] if shifts else -1  # where it is if nothing was lost
        expected = original[at : at + BLOCK] if at >= 0 else block[:0]
        if len(expected) < BLOCK or similarity(expected, block) < MATCH:
            match = np.fft.irfft(spectrum * np.conj(np.fft.rfft(block, size)), size)
            at = int(match[: len(original) - BLOCK].argmax())
            if similarity(original[at : at + BLOCK], block) < MATCH:
                continue
        shifts.append(at - start)
    if not shifts:
        raise RuntimeError("the recording does not contain the test signal")
    return shifts[-1] - shifts[0] + silent


def read_all(read, seconds: float, pause: float) -> np.ndarray:
    """Read for `seconds`, but stop reading for `pause` seconds after 3 s."""
    start, blocks, paused = time.monotonic(), [], False
    while time.monotonic() - start < seconds:
        if pause and not paused and time.monotonic() - start > 3:
            time.sleep(pause)
            paused = True
        blocks.append(read())
    return np.concatenate(blocks)


def record_soundcard(seconds: float, pause: float, out) -> None:
    import soundcard as sc  # connects to the server when imported

    speaker = sc.default_speaker()
    source = sc.get_microphone(id=str(speaker.id), include_loopback=True)
    with source.recorder(samplerate=RATE, channels=1) as recorder:
        audio = read_all(lambda: recorder.record(numframes=BLOCK)[:, 0], seconds, pause)
    out.put(("soundcard", audio, None))


def record_daemon(seconds: float, pause: float, out) -> None:
    from ova.live import SHM, Ring

    ring = Ring(SHM / "ova-monitor")

    def read() -> np.ndarray:
        time.sleep(0.02)
        return ring.read()

    audio = read_all(read, seconds, pause)
    out.put(("ova-daemon", audio, ring.lost))


def measure(
    original: np.ndarray, seconds: float, pauses: list[float], switch: bool = False
) -> dict[tuple[str, float], Result]:
    context = multiprocessing.get_context("spawn")
    jobs = []
    for pause in pauses:
        for target in (record_soundcard, record_daemon):
            out = context.Queue()
            process = context.Process(
                target=target,
                args=(seconds, pause, out),
                name=target.__name__.removeprefix("record_"),
                daemon=True,
            )
            process.start()
            jobs.append((pause, process, out))
    if switch:
        time.sleep(7)
        subprocess.run(["pactl", "set-default-sink", "speaker2"], check=True)
    deadline = time.monotonic() + seconds + 10
    results = {}
    for pause, process, out in jobs:
        while out.empty() and time.monotonic() < deadline:
            if process.exitcode:
                raise RuntimeError("a recorder crashed")
            time.sleep(0.2)
        if out.empty():
            process.terminate()
            results[process.name, pause] = Result(None, None)
            continue
        name, audio, reported = out.get()
        process.join()
        results[name, pause] = Result(count_lost(audio, original), reported)
    return results


def start_server(run: Path, log) -> list[subprocess.Popen]:
    """Start a private PipeWire with one virtual speaker and microphone."""
    config = run / "wireplumber"
    shutil.copytree("/usr/share/wireplumber", config)
    main = config / "wireplumber.conf"
    lines = main.read_text().splitlines()
    main.write_text("\n".join(x for x in lines if "name = bluetooth.lua" not in x))
    (config / "main.lua.d" / "90-enable-all.lua").write_text(
        'load_module("metadata")\ndefault_access.enable()\n'
        "device_defaults.enable()\nstream_defaults.enable()\n"
    )
    os.environ |= {
        "XDG_RUNTIME_DIR": str(run),
        "XDG_STATE_HOME": str(run / "state"),
        "WIREPLUMBER_CONFIG_DIR": str(config),
        "PULSE_SERVER": f"unix:{run}/pulse/native",
    }
    servers = []
    for name in ("pipewire", "wireplumber", "pipewire-pulse"):
        servers.append(subprocess.Popen([name], stdout=log, stderr=log))
        time.sleep(1)
    for name, kind in (
        ("speaker", "Audio/Sink"),
        ("speaker2", "Audio/Sink"),
        ("mic", "Audio/Source/Virtual"),
    ):
        subprocess.run(
            ["pactl", "load-module", "module-null-sink"]
            + [f"sink_name={name}", f"media.class={kind}"]
            + ["channel_map=front-left,front-right"],
            check=True,
            stdout=log,
        )
    subprocess.run(["pactl", "set-default-sink", "speaker"], check=True)
    return servers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--daemon", type=Path, required=True)
    args = parser.parse_args()
    if "S4_PRIVATE_BUS" not in os.environ:  # WirePlumber needs its own D-Bus
        os.environ["S4_PRIVATE_BUS"] = "1"
        command = ["dbus-run-session", "--", sys.executable, *sys.argv]
        raise SystemExit(subprocess.run(command).returncode)
    if Path("/dev/shm/ova-monitor").exists():
        raise SystemExit("stop the running ova-daemon first")

    original = make_noise(115)
    children: list[subprocess.Popen] = []
    with tempfile.TemporaryDirectory(prefix="ova-s4-") as tmp:
        run = Path(tmp)
        with wave.open(str(run / "noise.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes((original * 32767).astype("<i2").tobytes())
        log = (run / "log").open("w")
        try:
            children += start_server(run, log)
            children.append(subprocess.Popen([args.daemon.resolve()], stderr=log))
            time.sleep(1)
            if children[-1].poll() is not None:
                raise RuntimeError("ova-daemon did not start")
            rows = []
            for load, seconds, pauses in (
                ("idle", 105, [0, 10, 40, 90]),
                ("stress-ng", 25, [0]),
                ("speaker changed", 20, [0]),
            ):
                play = subprocess.Popen(["paplay", str(run / "noise.wav")])
                children.append(play)
                if load == "stress-ng":
                    stress = ["stress-ng", "--cpu", "0", "--vm", "2"]
                    stress += ["--timeout", f"{seconds + 3}s"]
                    children.append(
                        subprocess.Popen(
                            stress, stdout=log, stderr=log, env={**os.environ}
                        )
                    )
                time.sleep(1)
                for (name, pause), result in measure(
                    original, seconds, pauses, switch=load == "speaker changed"
                ).items():
                    rows.append((load, pause, name, result))
                play.terminate()
                play.wait()
        except Exception:
            log.flush()
            print((run / "log").read_text()[-2000:])
            raise
        finally:
            for child in reversed(children):
                child.terminate()
            for child in children:
                child.wait(timeout=10)
            log.close()

    print("| conditions | reader pause | program | lost | reported by the program |")
    print("|---|---|---|---|---|")
    for load, pause, name, result in rows:
        known = "no" if result.reported is None else f"{result.reported / RATE:.2f} s"
        lost = "stopped" if result.lost is None else f"{result.lost / RATE:.2f} s"
        print(f"| {load} | {pause} s | {name} | {lost} | {known} |")


if __name__ == "__main__":
    main()
