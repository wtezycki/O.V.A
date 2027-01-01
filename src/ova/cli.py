"""Command line: `ova record`."""

import argparse
import signal
import sys
import threading
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

import numpy as np

from ova.audio import wav_channels
from ova.live import RINGS, DaemonError, live_channels, open_rings
from ova.stt import Transcriber
from ova.transcript import LABELS, Line, append_jsonl, markdown
from ova.vad import Segmenter, SileroVad


def stop_on_ctrl_c() -> threading.Event:
    """The first Ctrl+C asks for a clean end, the second one interrupts."""
    stop = threading.Event()

    def handler(*_) -> None:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print("Finishing the transcript...", file=sys.stderr)
        stop.set()

    signal.signal(signal.SIGINT, handler)
    return stop


def record(args: argparse.Namespace) -> None:
    rings = open_rings() if args.live else {}
    out = args.out or Path("sessions") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    error: DaemonError | None = None
    transcriber = Transcriber(args.model, args.device, args.language)
    segmenters = {channel: Segmenter(SileroVad()) for channel in RINGS}
    lines: list[Line] = []

    def save(new: Iterable[Line]) -> None:
        for line in new:
            append_jsonl(out / "transcript.jsonl", line)
            lines.append(line)
            if args.live:
                print(f"{LABELS[line.channel]}: {line.text}", flush=True)

    blocks: Iterator[tuple[str, np.ndarray]]
    if args.live:
        stop = stop_on_ctrl_c()
        blocks = live_channels(rings, stop.is_set)
        print("Listening, press Ctrl+C to finish.", file=sys.stderr)
    else:
        paths = {"others": args.from_wav}
        if args.mic_wav:
            paths["me"] = args.mic_wav
        blocks = wav_channels(paths)

    try:
        for channel, block in blocks:
            for segment in segmenters[channel].feed(block):
                transcriber.submit(channel, segment)
            save(transcriber.ready())  # a crash later on keeps the lines so far
    except DaemonError as exc:
        error = exc  # still transcribe what was heard before
    for channel, segmenter in segmenters.items():
        if segment := segmenter.flush():
            transcriber.submit(channel, segment)
    transcriber.close()
    save(transcriber)

    (out / "transcript.md").write_text(markdown(lines) + "\n", encoding="utf-8")
    print(out / "transcript.md")
    if lost := sum(ring.lost for ring in rings.values()):
        print(f"Lost {lost} samples, replaced with silence.", file=sys.stderr)
    if error:
        raise error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ova")
    commands = parser.add_subparsers(required=True)
    rec = commands.add_parser("record", help="transcribe a meeting")
    source = rec.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--live", action="store_true", help="microphone and system audio (ova-daemon)"
    )
    source.add_argument("--from-wav", type=Path, help="system audio, 16 kHz mono WAV")
    rec.add_argument("--mic-wav", type=Path, help="your microphone, same format")
    rec.add_argument("--out", type=Path, help="default: sessions/<timestamp>")
    rec.add_argument("--model", default="large-v3-turbo", help="Whisper model")
    rec.add_argument("--device", default="auto", help="auto, cuda or cpu")
    rec.add_argument("--language", help="e.g. pl; default: detect once")
    rec.set_defaults(run=record)
    args = parser.parse_args(argv)
    if args.live and args.mic_wav:
        parser.error("--mic-wav works only with --from-wav")
    try:
        args.run(args)
    except DaemonError as error:
        sys.exit(f"ova: {error}")
