from collections import Counter
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.run_e1_payload_correlation import (
    BASE_PAYLOAD_NBYTES,
    make_base_payloads,
    payload_for,
    shared_batch_segment,
)


def test_payload_a_and_b_have_identical_byte_histograms_but_different_order():
    payload_a, payload_b = make_base_payloads(20261208)

    assert len(payload_a) == BASE_PAYLOAD_NBYTES
    assert len(payload_b) == BASE_PAYLOAD_NBYTES
    assert Counter(payload_a) == Counter(payload_b)
    assert payload_a != payload_b


def test_independent_permutations_preserve_histogram_but_change_sequence():
    payload_a, payload_b = make_base_payloads(20261208)
    common = {
        "payload_a": payload_a,
        "payload_b": payload_b,
        "master_seed": 20261208,
        "repeat": 2,
        "x": 8,
    }

    first = payload_for("independent_permuted", row_index=17, **common)
    second = payload_for("independent_permuted", row_index=29, **common)
    first_again = payload_for("independent_permuted", row_index=17, **common)

    assert Counter(first) == Counter(payload_a)
    assert Counter(second) == Counter(payload_a)
    assert first != second
    assert first == first_again


def test_independent_random_matches_historical_e1_deterministic_scheme():
    payload_a, payload_b = make_base_payloads(20261208)
    common = {
        "payload_a": payload_a,
        "payload_b": payload_b,
        "master_seed": 20261208,
        "repeat": 2,
        "x": 8,
    }

    first = payload_for("independent_random", row_index=17, **common)
    second = payload_for("independent_random", row_index=29, **common)
    first_again = payload_for("independent_random", row_index=17, **common)

    assert len(first) == 16384
    assert first != second
    assert first == first_again


def test_shared_batch_segment_matches_upstream_tiling_and_row_offsets():
    source = bytes(range(256))
    per_row_bytes = 2864

    offset_0, segment_0 = shared_batch_segment(source, 0, per_row_bytes)
    offset_1, segment_1 = shared_batch_segment(source, 1, per_row_bytes)
    expected_stream = source * 12

    assert offset_0 == 0
    assert offset_1 == (per_row_bytes % len(source))
    assert len(segment_0) == per_row_bytes
    assert len(segment_1) == per_row_bytes
    assert segment_0 == expected_stream[:per_row_bytes]
    assert segment_1 == expected_stream[offset_1:offset_1 + per_row_bytes]
    assert segment_0 != segment_1


def test_aligned_payload_policy_is_same_sequence_for_each_checkpoint():
    payload_a, payload_b = make_base_payloads(20261208)
    common = {
        "payload_a": payload_a,
        "payload_b": payload_b,
        "master_seed": 20261208,
        "repeat": 1,
        "x": 23,
        "row_index": None,
    }

    assert payload_for("aligned_A", **common) == payload_for("aligned_A", **common)
    assert payload_for("aligned_A", **common) != payload_for("aligned_B", **common)
