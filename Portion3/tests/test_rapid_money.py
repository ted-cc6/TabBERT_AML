from __future__ import annotations

import numpy as np

from Portion3 import sequence_features as sf

SENT, RECEIVED = 3, 4


def _events(rows):
    """rows: (direction, amount_bucket, timestamp_minute) per event."""
    tokens = np.zeros((len(rows), 6), dtype=np.int32)
    stamps = np.zeros(len(rows), dtype=np.int64)
    for i, (direction, amount, minute) in enumerate(rows):
        tokens[i, 3] = direction
        tokens[i, 4] = amount
        stamps[i] = minute
    return tokens, stamps


def _window(tokens, stamps, start, target, hours=24):
    W, M = sf.windows_for(tokens, np.array([start]), np.array([target]))
    positions = target - np.arange(sf.MAX_LEN - 1, -1, -1)
    T = stamps[np.where(M, positions, 0)]
    return sf.rapid_money_window_features(W, M, T, hours=hours)


def test_recent_same_bucket_flags_and_reports_most_recent_gap():
    tokens, stamps = _events([
        (RECEIVED, 20, 1000),
        (SENT, 10, 1010),
        (RECEIVED, 20, 1500),
        (SENT, 10, 1510),
        (SENT, 10, 1520),
        (SENT, 20, 1600),
    ])
    out = _window(tokens, stamps, start=0, target=5)
    assert out["rapid_money_24h"][0] == 1.0
    assert out["minutes_since_matching_received_24h"][0] == 100.0


def test_older_than_24h_is_rejected():
    tokens, stamps = _events([(RECEIVED, 20, 100), (SENT, 20, 2000)])
    out = _window(tokens, stamps, start=0, target=1)
    assert out["rapid_money_24h"][0] == 0.0
    assert out["minutes_since_matching_received_24h"][0] == -1.0


def test_different_amount_bucket_is_rejected():
    tokens, stamps = _events([(RECEIVED, 21, 1900), (SENT, 20, 2000)])
    out = _window(tokens, stamps, start=0, target=1)
    assert out["rapid_money_24h"][0] == 0.0


def test_exact_24h_boundary_is_included():
    tokens, stamps = _events([(RECEIVED, 20, 560), (SENT, 20, 2000)])
    out = _window(tokens, stamps, start=0, target=1)
    assert out["rapid_money_24h"][0] == 1.0
    assert out["minutes_since_matching_received_24h"][0] == 1440.0


def test_padding_is_never_matched():
    # Event 0 sits before the window start and would match if padding leaked through.
    tokens, stamps = _events([
        (RECEIVED, 20, 1599),
        (SENT, 10, 10),
        (SENT, 10, 20),
        (SENT, 10, 30),
        (SENT, 10, 40),
        (SENT, 20, 1600),
    ])
    out = _window(tokens, stamps, start=4, target=5)
    assert out["rapid_money_24h"][0] == 0.0
    assert out["minutes_since_matching_received_24h"][0] == -1.0


def test_build_rapid_money_chunks_to_the_same_values():
    tokens, stamps = _events([
        (RECEIVED, 20, 1000),
        (SENT, 10, 1010),
        (RECEIVED, 10, 1100),
        (SENT, 20, 1200),
        (SENT, 10, 1300),
    ])
    starts = np.array([0, 0, 2, 3])
    targets = np.array([3, 4, 3, 4])
    full = sf.build_rapid_money(tokens, stamps, starts, targets, chunk_rows=100)
    chunked = sf.build_rapid_money(tokens, stamps, starts, targets, chunk_rows=1)
    for name in sf.RAPID_FEATURE_NAMES:
        np.testing.assert_array_equal(full[name], chunked[name])
    assert full["rapid_money_24h"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert full["minutes_since_matching_received_24h"].tolist() == [200.0, 200.0, -1.0, -1.0]
