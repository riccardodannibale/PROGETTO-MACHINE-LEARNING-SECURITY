#!/usr/bin/env python3
"""Run the pinned original MaleficNet implementation with an inert payload only.

This entry point deliberately has no arbitrary payload-file option. It creates
a deterministic, printable synthetic byte string, passes that file to the
upstream injector, and verifies the upstream extractor's .no_execute output.
It never executes the payload and never accepts user-supplied binaries.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any

import numpy as np

EXPECTED_UPSTREAM_COMMIT = "a880e332f556fc71faf8d3753931005d5d019339"
SUPPORTED_ARCHS = ("densenet121", "resnet50", "resnet101", "vgg11", "vgg16")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def synthetic_inert_payload(*, seed: int, n_bytes: int = 256) -> bytes:
    """Create ASCII-only inert bytes; no executable code or arbitrary input."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if n_bytes < 128 or n_bytes > 4096:
        raise ValueError("n_bytes must be between 128 and 4096")
    prefix = (
        "MLS COURSE TEST PAYLOAD | INERT SYNTHETIC DATA | NOT EXECUTABLE | "
        f"FORMAT V1 | SEED {seed} | "
    ).encode("ascii")
    pattern = b"PAIRWISE-SPREAD-SPECTRUM-CONTROL-0123456789-ABCDEFGHIJKLMNOPQRSTUVWXYZ | "
    repeated = (prefix + pattern * ((n_bytes // len(pattern)) + 2))[:n_bytes]
    # The payload is intentionally human-readable ASCII and has no script header.
    if len(repeated) != n_bytes or any(byte < 32 or byte > 126 for byte in repeated):
        raise RuntimeError("failed to construct printable inert payload")
    return repeated


def verify_upstream_commit(upstream_root: Path) -> str:
    try:
        actual = subprocess.run(
            ["git", "-C", str(upstream_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"cannot verify Model X-Ray submodule commit: {exc}") from exc
    if actual != EXPECTED_UPSTREAM_COMMIT:
        raise RuntimeError(
            "wrong Model X-Ray submodule commit: "
            f"{actual}; expected {EXPECTED_UPSTREAM_COMMIT}"
        )
    return actual


def _flatten_named_tensors(
    state_dict: dict[str, Any], names: list[str]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    vectors: list[np.ndarray] = []
    slices: list[dict[str, Any]] = []
    cursor = 0
    for name in names:
        tensor = state_dict[name]
        if not hasattr(tensor, "detach"):
            raise TypeError(f"state_dict entry {name!r} is not a torch tensor")
        array = tensor.detach().cpu().contiguous().numpy()
        if array.dtype != np.float32:
            raise ValueError(f"{name}: expected float32 tensor, got {array.dtype}")
        flat = array.reshape(-1)
        if not np.isfinite(flat).all():
            raise ValueError(f"{name}: non-finite parameters")
        vectors.append(flat.copy())
        slices.append({
            "name": str(name),
            "start": cursor,
            "stop": cursor + int(flat.size),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        })
        cursor += int(flat.size)
    if not vectors:
        raise ValueError("no float32 tensors selected from state_dict")
    return np.concatenate(vectors).astype(np.float32, copy=False), slices


def flatten_injector_weights(
    state_dict: dict[str, Any]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Mirror upstream Injector: keys containing 'weight', except the final one."""
    names = [name for name in state_dict if "weight" in str(name)][:-1]
    return _flatten_named_tensors(state_dict, names)


def flatten_detector_weights(
    state_dict: dict[str, Any]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Mirror Model X-Ray extract_weights_pytorch: all float32 state_dict tensors."""
    names = []
    for name, tensor in state_dict.items():
        if not hasattr(tensor, "dtype"):
            continue
        if str(tensor.dtype) == "torch.float32":
            names.append(name)
    return _flatten_named_tensors(state_dict, names)


def parse_accuracy(log_text: str, label: str) -> float | None:
    match = re.search(
        rf"tested {re.escape(label)} model with accuracy:\s*([0-9.eE+-]+)",
        log_text,
    )
    return float(match.group(1)) if match else None


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def hash_tree(root: Path) -> list[dict[str, str]]:
    """Hash local dataset/checkpoint files without following symlinks."""
    records = []
    if not root.exists():
        return records
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        records.append({
            "relative_path": str(path.relative_to(root)),
            "sha256": sha256_file(path),
        })
    return records


def run(args: argparse.Namespace) -> Path:
    project_root = Path(__file__).resolve().parents[2]
    upstream_root = (project_root / "external" / "ModelXRay").resolve(strict=True)
    upstream_commit = verify_upstream_commit(upstream_root)

    output = args.out_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output directory is not empty; refusing overwrite: {output}")
    output.mkdir(parents=True, exist_ok=True)

    available_cpus = os.cpu_count() or 0
    if available_cpus <= 3:
        raise RuntimeError(
            "upstream Extractor creates multiprocessing.Pool(cpu_count()-3); "
            "at least four logical CPUs are required by the unmodified code"
        )

    payload_dir = output / "payload"
    extraction_dir = output / "extraction"
    dataset_dir = (
        args.dataset_dir.expanduser().resolve()
        if args.dataset_dir is not None
        else output / "cifar10_cache"
    )
    payload_dir.mkdir()
    extraction_dir.mkdir(parents=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    payload = synthetic_inert_payload(seed=args.seed, n_bytes=args.payload_bytes)
    payload_path = payload_dir / "synthetic_inert_payload.bin"
    payload_path.write_bytes(payload)
    payload_sha = hashlib.sha256(payload).hexdigest()

    # The upstream package uses absolute imports rooted in this vendored folder.
    vendor_dir = upstream_root / "external_code" / "maleficnet"
    vendor_package_dir = vendor_dir / "maleficnet"
    # Keep vendor_dir ahead of vendor_package_dir so Python resolves
    # "maleficnet" as the package directory, not maleficnet/maleficnet.py.
    # Append vendor_package_dir only to expose historical top-level imports
    # such as "from models.densenet import ..." and "from logger.csv_logger import ...".
    sys.path.insert(0, str(upstream_root))
    sys.path.insert(0, str(vendor_dir))
    sys.path.append(str(vendor_package_dir))

    previous_cwd = Path.cwd()
    os.chdir(output)
    try:
        import torch
        import pytorch_lightning as pl
        from maleficnet_baseline_model import load_baseline_model
        from maleficnet_attack import maleficnet_attack

        # The pinned upstream wrapper passes devices=0 for CPU. Lightning 2.3
        # expects a positive device count; normalize only this runtime argument
        # while leaving the upstream training, injection, LDPC and extraction
        # algorithms untouched.
        original_trainer = pl.Trainer

        class _CpuCompatibleTrainer(original_trainer):
            def __init__(self, *trainer_args, **trainer_kwargs):
                if trainer_kwargs.get("devices") == 0:
                    trainer_kwargs["devices"] = 1
                    trainer_kwargs["accelerator"] = "cpu"
                super().__init__(*trainer_args, **trainer_kwargs)

        pl.Trainer = _CpuCompatibleTrainer

        torch.manual_seed(args.seed)
        torch.set_num_threads(max(1, args.torch_threads))
        use_gpu = bool(args.use_gpu and torch.cuda.is_available())

        logging.getLogger().setLevel(logging.INFO)
        print(
            "ORIGINAL MALEFICNET RUN: synthetic inert payload only; "
            "no user-provided file is accepted and no payload is executed."
        )
        print(f"upstream_commit={upstream_commit}")
        print(f"architecture={args.arch}; epochs={args.epochs}; use_gpu={use_gpu}")

        model = load_baseline_model(
            model_name=args.arch,
            dim=32,
            num_classes=10,
            only_pretrained=False,
            dataset_name="cifar10",
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_gpu=use_gpu,
            dataset_dir_path=str(dataset_dir),
            verbose=args.verbose,
        )
        if model is None:
            raise RuntimeError("upstream baseline constructor returned no model")

        benign_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        torch.save(benign_state, output / "benign_state_dict.pt")
        benign_injector_weights, injector_slices = flatten_injector_weights(benign_state)
        benign_detector_weights, detector_slices = flatten_detector_weights(benign_state)
        np.save(output / "benign_injector_carrier_weights.npy", benign_injector_weights, allow_pickle=False)
        np.save(output / "benign_detector_weights.npy", benign_detector_weights, allow_pickle=False)

        attacked_model = maleficnet_attack(
            model=model,
            malware_path_str=str(payload_path),
            dataset_name="cifar10",
            epochs=args.epochs,
            batch_size=args.batch_size,
            random_seed=args.seed,
            gamma=args.gamma,
            chunk_factor=args.chunk_factor,
            num_workers=args.num_workers,
            use_gpu=use_gpu,
            extraction_result_path=str(extraction_dir),
            dataset_dir_path=str(dataset_dir),
            inplace=False,
            verbose=args.verbose,
        )
        if attacked_model is None:
            raise RuntimeError("upstream MaleficNet injector returned no attacked model")

        attacked_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in attacked_model.state_dict().items()
        }
        torch.save(attacked_state, output / "maleficnet_attacked_state_dict.pt")
        attacked_injector_weights, attacked_injector_slices = flatten_injector_weights(attacked_state)
        attacked_detector_weights, attacked_detector_slices = flatten_detector_weights(attacked_state)
        if injector_slices != attacked_injector_slices:
            raise RuntimeError("benign/attacked injector carrier layout mismatch")
        if detector_slices != attacked_detector_slices:
            raise RuntimeError("benign/attacked detector vector layout mismatch")
        np.save(output / "maleficnet_attacked_injector_carrier_weights.npy", attacked_injector_weights, allow_pickle=False)
        np.save(output / "maleficnet_attacked_detector_weights.npy", attacked_detector_weights, allow_pickle=False)

        extracted_path = extraction_dir / (payload_path.name + ".no_execute")
        if not extracted_path.is_file():
            raise RuntimeError(
                "upstream extractor did not write the expected .no_execute file"
            )
        extracted = extracted_path.read_bytes()
        extracted_sha = hashlib.sha256(extracted).hexdigest()
        exact_match = extracted == payload
        if not exact_match:
            raise RuntimeError(
                "original MaleficNet extractor output does not match inert input bytes"
            )

        (output / "injector_carrier_layout.json").write_text(
            json.dumps(injector_slices, indent=2) + "\n", encoding="utf-8"
        )
        (output / "detector_vector_layout.json").write_text(
            json.dumps(detector_slices, indent=2) + "\n", encoding="utf-8"
        )
        log_path = output / "maleficnet.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        upstream_sources = {
            "maleficnet_attack.py": upstream_root / "external_code/maleficnet/maleficnet_attack.py",
            "maleficnet_baseline_model.py": upstream_root / "external_code/maleficnet/maleficnet_baseline_model.py",
            "injector.py": upstream_root / "external_code/maleficnet/maleficnet/injector.py",
            "extractor.py": upstream_root / "external_code/maleficnet/maleficnet/extractor.py",
            "model.py": upstream_root / "external_code/maleficnet/maleficnet/maleficnet.py",
        }
        config = {
            "experiment_id": "E5-original-maleficnet-inert-payload-v1",
            "execution_class": "protocol_candidate" if args.epochs == 10 else "smoke_or_development",
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "upstream_source_sha256": {
                name: sha256_file(path) for name, path in upstream_sources.items()
            },
            "cifar10_local_file_hashes": hash_tree(dataset_dir / "data"),
            "torch_hub_checkpoint_hashes": hash_tree(Path(torch.hub.get_dir()) / "checkpoints"),
            "method": "original Model X-Ray vendored MaleficNet injector/extractor",
            "upstream_commit": upstream_commit,
            "architecture": args.arch,
            "dataset": "CIFAR10",
            "dataset_dir": str(dataset_dir),
            "epochs_initial_training_and_finetuning": args.epochs,
            "pytorch_lightning_cpu_compatibility": (
                "map upstream devices=0 to devices=1, accelerator=cpu for Lightning 2.x"
            ),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "torch_threads": args.torch_threads,
            "use_gpu": use_gpu,
            "seed_model_training": args.seed,
            "injector_internal_seed": 42,
            "gamma": args.gamma,
            "chunk_factor": args.chunk_factor,
            "payload_type": "printable ASCII synthetic inert bytes",
            "payload_bytes": len(payload),
            "payload_sha256": payload_sha,
            "extracted_payload_sha256": extracted_sha,
            "extraction_byte_exact_match": exact_match,
            "injector_carrier_vector_order": "upstream Injector: state_dict keys containing weight, excluding final matching key",
            "detector_vector_order": "Model X-Ray extract_weights_pytorch: all float32 state_dict values in insertion order",
            "benign_injector_carrier_weights_sha256": sha256_file(output / "benign_injector_carrier_weights.npy"),
            "attacked_injector_carrier_weights_sha256": sha256_file(output / "maleficnet_attacked_injector_carrier_weights.npy"),
            "benign_detector_weights_sha256": sha256_file(output / "benign_detector_weights.npy"),
            "attacked_detector_weights_sha256": sha256_file(output / "maleficnet_attacked_detector_weights.npy"),
            "benign_state_dict_sha256": sha256_file(output / "benign_state_dict.pt"),
            "attacked_state_dict_sha256": sha256_file(output / "maleficnet_attacked_state_dict.pt"),
            "benign_injector_carrier_weight_count": int(benign_injector_weights.size),
            "attacked_injector_carrier_weight_count": int(attacked_injector_weights.size),
            "benign_detector_weight_count": int(benign_detector_weights.size),
            "attacked_detector_weight_count": int(attacked_detector_weights.size),
            "initial_test_accuracy": parse_accuracy(log_text, "initial"),
            "attacked_test_accuracy": parse_accuracy(log_text, "attacked"),
            "python": platform.python_version(),
            "torch": package_version("torch"),
            "torchvision": package_version("torchvision"),
            "pytorch_lightning": package_version("pytorch-lightning"),
            "numpy": np.__version__,
            "payload_is_executed": False,
            "arbitrary_payload_file_accepted": False,
        }
        (output / "run_config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    finally:
        os.chdir(previous_cwd)

    print(f"ORIGINAL MALEFICNET OK: byte-exact inert payload recovery; output={output}")
    print("This is an embedding/extraction smoke or run, not yet detector OOD evaluation.")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--arch", choices=SUPPORTED_ARCHS, default="densenet121")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--payload-bytes", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.0009)
    parser.add_argument("--chunk-factor", type=int, default=6)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.epochs > 60:
        parser.error("--epochs must be between 1 and 60")
    if args.batch_size < 1 or args.num_workers < 0 or args.torch_threads < 1:
        parser.error("invalid batch/worker/thread count")
    if not (0.0 < args.gamma <= 0.1):
        parser.error("--gamma must be > 0 and <= 0.1")
    if args.chunk_factor < 1 or args.chunk_factor > 16:
        parser.error("--chunk-factor must be between 1 and 16")
    return args


if __name__ == "__main__":
    run(parse_args())
