import numpy as np

from spikes.s4_capture_loss import BLOCK, count_lost, make_noise


def test_count_lost_finds_cut_and_silenced_audio():
    noise = make_noise(5)
    heard = noise[1234:60_000]
    assert count_lost(heard, noise) == 0
    assert count_lost(np.delete(heard, slice(20_000, 20_777)), noise) == 777
    silenced = heard.copy()
    silenced[10 * BLOCK : 13 * BLOCK] = 0
    assert count_lost(silenced, noise) == 3 * BLOCK
