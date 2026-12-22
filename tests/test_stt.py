import time

import pytest

from ova.stt import Transcriber


def test_ready_reports_a_dead_worker():
    transcriber = Transcriber("no-such-model", "cpu")
    deadline = time.monotonic() + 30
    with pytest.raises(RuntimeError, match="worker died"):
        while time.monotonic() < deadline:
            assert list(transcriber.ready()) == []
            time.sleep(0.05)
