import wave
from pathlib import Path

import numpy as np

from ova.audio import RATE, wav_channels


def write_wav(path: Path, samples: int) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(np.zeros(samples, dtype="<i2").tobytes())
    return path


def test_wav_channels_alternate_and_keep_every_sample(tmp_path):
    block = RATE // 10
    paths = {
        "others": write_wav(tmp_path / "others.wav", 3 * block),
        "me": write_wav(tmp_path / "me.wav", block + 7),
    }
    out = [(channel, len(samples)) for channel, samples in wav_channels(paths)]
    assert out == [
        ("others", block),
        ("me", block),
        ("others", block),
        ("me", 7),
        ("others", block),
    ]
