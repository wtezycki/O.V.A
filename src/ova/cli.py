"""Command line: `ova record`."""

import argparse
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from ova.audio import wav_channels
from ova.stt import Transcriber
from ova.transcript import Line, append_jsonl, markdown
from ova.vad import Segmenter, SileroVad


def record(args: argparse.Namespace) -> None:
    out = args.out or Path("sessions") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    paths = {"others": args.from_wav}
    if args.mic_wav:
        paths["me"] = args.mic_wav
    transcriber = Transcriber(args.model, args.device, args.language)
    segmenters = {channel: Segmenter(SileroVad()) for channel in paths}
    lines: list[Line] = []

    def save(new: Iterable[Line]) -> None:
        for line in new:
            append_jsonl(out / "transcript.jsonl", line)
            lines.append(line)

    for channel, block in wav_channels(paths):
        for segment in segmenters[channel].feed(block):
            transcriber.submit(channel, segment)
        save(transcriber.ready())  # a crash later on keeps the lines so far
    for channel, segmenter in segmenters.items():
        if segment := segmenter.flush():
            transcriber.submit(channel, segment)
    transcriber.close()
    save(transcriber)

    (out / "transcript.md").write_text(markdown(lines) + "\n", encoding="utf-8")
    print(out / "transcript.md")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ova")
    commands = parser.add_subparsers(required=True)
    rec = commands.add_parser("record", help="transcribe a meeting")
    rec.add_argument(
        "--from-wav", type=Path, required=True, help="system audio, 16 kHz mono WAV"
    )
    rec.add_argument("--mic-wav", type=Path, help="your microphone, same format")
    rec.add_argument("--out", type=Path, help="default: sessions/<timestamp>")
    rec.add_argument("--model", default="large-v3-turbo", help="Whisper model")
    rec.add_argument("--device", default="auto", help="auto, cuda or cpu")
    rec.add_argument("--language", help="e.g. pl; default: detect once")
    rec.set_defaults(run=record)
    args = parser.parse_args(argv)
    args.run(args)
