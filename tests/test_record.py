import json
from pathlib import Path

from ova import cli
from ova.transcript import Line

JFK = Path(__file__).parent / "data" / "jfk.wav"  # public domain, 11 s


def read_rows(out: Path) -> list[dict]:
    lines = (out / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_record_from_wav_writes_transcript(tmp_path):
    cli.main(
        ["record", "--from-wav", str(JFK), "--mic-wav", str(JFK)]
        + ["--out", str(tmp_path)]
        + ["--model", "tiny", "--device", "cpu", "--language", "en"]
    )
    rows = read_rows(tmp_path)
    for channel in ("me", "others"):
        mine = [row for row in rows if row["channel"] == channel]
        assert 0 <= mine[0]["t0"] < mine[-1]["t1"] <= 11.5
        assert "country" in " ".join(row["text"] for row in mine).lower()
    text = (tmp_path / "transcript.md").read_text(encoding="utf-8")
    assert "Others:" in text and "Me:" in text


def test_record_saves_lines_before_the_audio_ends(tmp_path, monkeypatch):
    saved_at_close = []

    class FakeTranscriber:
        def __init__(self, *args):
            self.lines = []

        def submit(self, channel, segment):
            self.lines.append(Line(channel, segment.start, segment.end, "text"))

        def ready(self):
            while self.lines:
                yield self.lines.pop(0)

        def close(self):
            saved_at_close.extend(read_rows(tmp_path))

        def __iter__(self):
            return self.ready()

    monkeypatch.setattr(cli, "Transcriber", FakeTranscriber)
    cli.main(["record", "--from-wav", str(JFK), "--out", str(tmp_path)])
    assert saved_at_close
    assert {row["channel"] for row in saved_at_close} == {"others"}
