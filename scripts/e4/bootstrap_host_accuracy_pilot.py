#!/usr/bin/env python3
"""Stratified paired-checkpoint bootstrap for E4 host-accuracy pilot."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="results/e4/pilot_stratified_100_median_rms_ubuntu/"
                "host_accuracy_per_model.csv",
    )
    parser.add_argument(
        "--output",
        default="results/e4/pilot_stratified_100_median_rms_ubuntu/"
                "host_accuracy_paired_bootstrap_ci.csv",
    )
    parser.add_argument("--n-bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    required = [
        "model_id", "row_index", "source_pool", "rms_band",
        "source_split", "delta_ratio_gamma", "noise_ratio_eta",
        "acc_delta_stego_awgn_vs_benign_awgn",
        "benign_awgn_accuracy", "stego_awgn_accuracy", "all_finite",
    ]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Colonne mancanti: {missing}")

    finite = df["all_finite"].astype(str).str.lower().eq("true")
    if not finite.all():
        raise ValueError("Trovati record con all_finite diverso da True.")

    if not df["source_split"].astype(str).str.lower().eq("train").all():
        raise ValueError("Il file contiene record non appartenenti a TRAIN.")

    numeric_cols = [
        "delta_ratio_gamma", "noise_ratio_eta",
        "acc_delta_stego_awgn_vs_benign_awgn",
        "benign_awgn_accuracy", "stego_awgn_accuracy",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"Valori non finiti nella colonna {col}.")

    config_cols = ["delta_ratio_gamma", "noise_ratio_eta"]
    if df.duplicated(config_cols + ["model_id"]).any():
        raise ValueError("Duplicati model_id nella stessa configurazione.")

    configs = (
        df[config_cols]
        .drop_duplicates()
        .sort_values(config_cols)
        .itertuples(index=False, name=None)
    )

    results = []

    for config_index, (gamma, eta) in enumerate(configs):
        sub = df[
            np.isclose(df["delta_ratio_gamma"], gamma)
            & np.isclose(df["noise_ratio_eta"], eta)
        ].copy()

        if len(sub) != 100 or sub["model_id"].nunique() != 100:
            raise ValueError(
                f"gamma={gamma}, eta={eta}: attesi 100 checkpoint "
                f"unici, trovati {len(sub)} righe e "
                f"{sub['model_id'].nunique()} checkpoint."
            )

        strata = list(
            sub.groupby(["source_pool", "rms_band"], dropna=False, sort=True)
        )

        if len(strata) != 20:
            raise ValueError(
                f"gamma={gamma}, eta={eta}: attesi 20 strati, "
                f"trovati {len(strata)}."
            )

        if any(len(group) != 5 for _, group in strata):
            sizes = [len(group) for _, group in strata]
            raise ValueError(
                f"gamma={gamma}, eta={eta}: attesi 5 checkpoint per "
                f"strato; dimensioni osservate: {sizes}."
            )

        # La differenza è già appaiata per checkpoint:
        # stego+AWGN accuracy - benign+AWGN accuracy.
        delta_groups = [
            group["acc_delta_stego_awgn_vs_benign_awgn"]
            .to_numpy(dtype=float)
            for _, group in strata
        ]

        observed_delta_pp = sub[
            "acc_delta_stego_awgn_vs_benign_awgn"
        ].mean() * 100.0

        rng = np.random.default_rng(args.seed + config_index)
        bootstrap_means = np.zeros(args.n_bootstrap, dtype=float)

        # Ricampionamento con reinserimento separato in ciascuno
        # dei 20 strati, mantenendo 5 checkpoint per strato.
        for values in delta_groups:
            sampled = rng.integers(
                low=0,
                high=len(values),
                size=(args.n_bootstrap, len(values)),
            )
            bootstrap_means += values[sampled].sum(axis=1)

        bootstrap_means = bootstrap_means / 100.0 * 100.0
        ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])

        results.append({
            "gamma": gamma,
            "eta": eta,
            "n_checkpoints": len(sub),
            "n_strata": len(strata),
            "mean_benign_awgn_accuracy":
                sub["benign_awgn_accuracy"].mean(),
            "mean_stego_awgn_accuracy":
                sub["stego_awgn_accuracy"].mean(),
            "mean_delta_stego_vs_benign_awgn_pp": observed_delta_pp,
            "bootstrap_ci95_low_pp": ci_low,
            "bootstrap_ci95_high_pp": ci_high,
            "n_bootstrap": args.n_bootstrap,
            "bootstrap_seed": args.seed + config_index,
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(output_path, index=False, float_format="%.8f")

    metadata = {
        "input_file": str(input_path),
        "input_sha256": sha256_file(input_path),
        "output_file": str(output_path),
        "method": "stratified paired-checkpoint percentile bootstrap",
        "resampling_unit": "checkpoint",
        "strata": ["source_pool", "rms_band"],
        "expected_checkpoints_per_stratum": 5,
        "expected_number_of_strata": 20,
        "bootstrap_replicates_per_configuration": args.n_bootstrap,
        "base_seed": args.seed,
        "confidence_level": 0.95,
        "reported_unit": "percentage_points",
        "interpretation_limit": (
            "Intervals are conditional on the fixed 256 STL-10 images "
            "used in the host-accuracy audit; image-level uncertainty "
            "is not estimated."
        ),
    }

    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Bootstrap completato: {len(result_df)} configurazioni")
    print(f"CSV:  {output_path}")
    print(f"JSON: {metadata_path}")
    print("\nConfigurazione candidata gamma=0.05, eta=0.005:")
    candidate = result_df[
        np.isclose(result_df["gamma"], 0.05)
        & np.isclose(result_df["eta"], 0.005)
    ]
    if candidate.empty:
        raise ValueError("Configurazione candidata non trovata.")
    print(candidate.to_string(index=False))


if __name__ == "__main__":
    main()
