from collections import Counter
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.run_e1_payload_correlation import (
    BASE_PAYLOAD_NBYTES,
    make_base_payloads,
    make_batch_stream,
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



def test_upstream_batch_embedding_assigns_consecutive_payload_segments(tmp_path):
    import numpy as np
    from model_xray.configs.models import EmbedPayloadConfig, XLSBExtractConfig
    from model_xray.procedures.embedding_procs import MalBytes, x_lsb_attack, x_lsb_extract

    payload_a, _ = make_base_payloads(20261208)
    shared_stream = make_batch_stream(
        payload_a, master_seed=20261208, repeat=0, x=8, variant="A"
    )
    payload_path = tmp_path / "payload_A.bin"
    payload_path.write_bytes(shared_stream)
    config = EmbedPayloadConfig.ret_filebytes_x_lsb_attack_fill_config(
        8, str(payload_path)
    )
    rng = np.random.default_rng(42)
    hosts = rng.normal(size=(3, 2864)).astype(np.float32)

    attacked_batch = x_lsb_attack(
        hosts.copy(), config.embed_proc_config,
        MalBytes(embed_payload_config=config, appended_bytes=None),
        chunk_size=None,
    )
    for position in range(3):
        recovered = x_lsb_extract(
            attacked_batch[position],
            XLSBExtractConfig(x=8, fill=True, msb=False),
        )
        _, expected = shared_batch_segment(shared_stream, position, 2864)
        assert recovered == expected
    assert len({hashlib.sha256(
        shared_batch_segment(shared_stream, position, 2864)[1]
    ).hexdigest() for position in range(3)}) == 3


def test_upstream_single_checkpoint_embedding_restarts_at_payload_offset_zero(tmp_path):
    import numpy as np
    from model_xray.configs.models import EmbedPayloadConfig, XLSBExtractConfig
    from model_xray.procedures.embedding_procs import MalBytes, x_lsb_attack, x_lsb_extract

    payload_a, _ = make_base_payloads(20261208)
    payload_path = tmp_path / "payload_A.bin"
    payload_path.write_bytes(payload_a)
    config = EmbedPayloadConfig.ret_filebytes_x_lsb_attack_fill_config(
        8, str(payload_path)
    )
    rng = np.random.default_rng(43)
    hosts = rng.normal(size=(3, 2864)).astype(np.float32)

    recovered = []
    for position in range(3):
        attacked = x_lsb_attack(
            hosts[position:position + 1].copy(), config.embed_proc_config,
            MalBytes(embed_payload_config=config, appended_bytes=None),
            chunk_size=None,
        )
        recovered.append(x_lsb_extract(
            attacked[0], XLSBExtractConfig(x=8, fill=True, msb=False)
        ))

    _, expected_aligned = shared_batch_segment(payload_a, 0, 2864)
    assert recovered == [expected_aligned] * 3



def test_all_controlled_modes_have_exact_per_checkpoint_byte_histograms():
    payload_a, payload_b = make_base_payloads(20261208)
    for x in (8, 16, 23):
        per_row_bytes = x * 358
        stream_a = make_batch_stream(
            payload_a, master_seed=20261208, repeat=0, x=x, variant="A"
        )
        stream_b = make_batch_stream(
            payload_b, master_seed=20261208, repeat=0, x=x, variant="B"
        )
        expected_histogram = Counter(payload_a * x)

        assert len(stream_a) == 69 * 358
        assert len(stream_b) == 69 * 358
        assert stream_a != stream_b
        assert Counter(stream_a) == Counter(stream_b)

        for position in range(3):
            _, segment_a = shared_batch_segment(stream_a, position, per_row_bytes)
            _, segment_b = shared_batch_segment(stream_b, position, per_row_bytes)
            assert len(segment_a) == per_row_bytes
            assert len(segment_b) == per_row_bytes
            assert Counter(segment_a) == expected_histogram
            assert Counter(segment_b) == expected_histogram

        common = {
            "payload_a": payload_a,
            "payload_b": payload_b,
            "master_seed": 20261208,
            "repeat": 0,
            "x": x,
        }
        aligned = payload_for("aligned_A", row_index=None, **common)
        independent = payload_for(
            "independent_permuted", row_index=17, **common
        )
        assert len(aligned) == 358
        assert len(independent) == 358
        assert Counter(aligned * x) == expected_histogram
        assert Counter(independent * x) == expected_histogram


def test_upstream_batch_embedding_tiles_stream_and_wraps_for_large_batches(tmp_path):
    """Exercise upstream payload tiling beyond the 69-block stream boundary."""
    import numpy as np
    from model_xray.configs.models import EmbedPayloadConfig, XLSBExtractConfig
    from model_xray.procedures.embedding_procs import MalBytes, x_lsb_attack, x_lsb_extract

    payload_a, _ = make_base_payloads(20261208)
    shared_stream = make_batch_stream(
        payload_a, master_seed=20261208, repeat=0, x=8, variant="A"
    )
    payload_path = tmp_path / "payload_A_large_batch.bin"
    payload_path.write_bytes(shared_stream)
    config = EmbedPayloadConfig.ret_filebytes_x_lsb_attack_fill_config(
        8, str(payload_path)
    )

    # 73 rows require substantially more bytes than the 69-block source,
    # forcing MalBytes.get_bytes() to tile the shared stream.
    rng = np.random.default_rng(20261208)
    hosts = rng.normal(size=(73, 2864)).astype(np.float32)
    attacked = x_lsb_attack(
        hosts.copy(), config.embed_proc_config,
        MalBytes(embed_payload_config=config, appended_bytes=None),
        chunk_size=None,
    )

    # Positions 8 and 68 exercise segments around the stream boundary;
    # 69 verifies the modulo cycle; later rows verify the tiled continuation.
    for position in (0, 1, 8, 68, 69, 70, 72):
        recovered = x_lsb_extract(
            attacked[position],
            XLSBExtractConfig(x=8, fill=True, msb=False),
        )
        _, expected = shared_batch_segment(shared_stream, position, 2864)
        assert recovered == expected

