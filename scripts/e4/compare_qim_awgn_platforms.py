#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/e4")
MAC = ROOT / "pilot_stratified_100_median_rms_mac"
UBU = ROOT / "pilot_stratified_100_median_rms_ubuntu"

KEYS = ["model_id", "delta_ratio_gamma", "noise_ratio_eta"]

EXPERIMENTS = {
    "qim_awgn": {
        "file": "qim_awgn_pilot_per_model.csv",
        "metrics": [
            "bit_errors", "ber", "exact_recovery",
            "benign_blind_ber", "delta_absolute",
            "noise_sigma_target", "noise_rms_realized",
            "stego_clean_relative_l2",
            "benign_noisy_relative_l2",
            "stego_noisy_vs_stego_relative_l2",
            "stego_noisy_vs_benign_relative_l2",
            "noisy_pair_relative_l2",
        ],
        "identity": [
            "row_index", "source_pool", "rms_band",
            "checkpoint_sha256", "source_split",
            "checkpoint_rms", "reference_rms_train_only",
            "repeat", "seed", "n_bits", "repetitions",
            "scale_mode", "payload_sha256",
        ],
        "finite": [
            "benign_all_finite", "stego_all_finite", "all_finite",
        ],
    },
    "host_accuracy": {
        "file": "host_accuracy_per_model.csv",
        "metrics": [
            "benign_correct", "benign_accuracy", "benign_loss",
            "stego_correct", "stego_accuracy", "stego_loss",
            "benign_awgn_correct", "benign_awgn_accuracy",
            "benign_awgn_loss", "stego_awgn_correct",
            "stego_awgn_accuracy", "stego_awgn_loss",
            "acc_delta_stego_vs_benign",
            "acc_delta_benign_awgn_vs_benign",
            "acc_delta_stego_awgn_vs_benign",
            "acc_delta_stego_awgn_vs_benign_awgn",
            "bit_errors", "ber", "exact_recovery",
            "stego_clean_relative_l2",
            "benign_noisy_relative_l2",
            "stego_noisy_vs_stego_relative_l2",
            "stego_noisy_vs_benign_relative_l2",
            "delta_absolute", "noise_sigma_target",
        ],
        "identity": [
            "row_index", "source_pool", "rms_band",
            "checkpoint_sha256", "source_split",
            "checkpoint_rms", "reference_rms_train_only",
            "activation", "dropout", "scale_mode", "n_images",
        ],
        "finite": ["all_finite"],
    },
}


def flatten(obj, prefix=""):
    result = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key
            result.update(flatten(value, path))
    else:
        result[prefix] = obj
    return result


def check_finite(df, columns, label):
    for col in columns:
        if col not in df:
            continue
        valid = df[col].astype(str).str.lower().isin(["true", "1"])
        if not valid.all():
            raise ValueError(f"{label}: valori non finiti in {col}")


def compare_experiment(name, spec):
    path = spec["file"]

    mac = pd.read_csv(MAC / path)
    ubu = pd.read_csv(UBU / path)

    for label, df in [("Mac", mac), ("Ubuntu", ubu)]:
        missing = set(KEYS + spec["metrics"]) - set(df.columns)
        if missing:
            raise ValueError(f"{label} {name}: colonne mancanti {missing}")
        if df.duplicated(KEYS).any():
            raise ValueError(f"{label} {name}: chiavi duplicate")
        if len(df) != 2000:
            raise ValueError(f"{label} {name}: attese 2000 righe, trovate {len(df)}")
        if df["model_id"].nunique() != 100:
            raise ValueError(f"{label} {name}: attesi 100 checkpoint")
        if not df["source_split"].astype(str).str.lower().eq("train").all():
            raise ValueError(f"{label} {name}: trovati checkpoint non TRAIN")
        check_finite(df, spec["finite"], label)

    merged = mac.merge(
        ubu,
        on=KEYS,
        how="outer",
        suffixes=("_mac", "_ubuntu"),
        indicator=True,
        validate="one_to_one",
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError(
            f"{name}: checkpoint/configurazioni non coincidenti:\n"
            + str(merged["_merge"].value_counts())
        )

    if len(merged) != 2000:
        raise ValueError(f"{name}: numero di coppie inatteso")

    if merged.groupby(KEYS[1:]).size().ne(100).any():
        raise ValueError(f"{name}: non ci sono 100 checkpoint per configurazione")

    # Controllo dell'identità e della provenienza dei checkpoint.
    for col in spec["identity"]:
        a = merged[f"{col}_mac"]
        b = merged[f"{col}_ubuntu"]

        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            equal = np.isclose(
                a.astype(float), b.astype(float),
                rtol=0, atol=1e-12, equal_nan=True,
            )
        else:
            equal = (
                a.fillna("<NA>").astype(str).to_numpy()
                == b.fillna("<NA>").astype(str).to_numpy()
            )

        if not np.all(equal):
            raise ValueError(
                f"{name}: identità/protocollo non coincidente nella colonna {col}"
            )

    rows = []

    for metric in spec["metrics"]:
        a = merged[f"{metric}_mac"].astype(float)
        b = merged[f"{metric}_ubuntu"].astype(float)
        diff = a - b

        temp = pd.DataFrame({
            "gamma": merged["delta_ratio_gamma"],
            "eta": merged["noise_ratio_eta"],
            "mac": a,
            "ubuntu": b,
            "abs_diff": diff.abs(),
        })

        for (gamma, eta), group in temp.groupby(["gamma", "eta"]):
            rows.append({
                "experiment": name,
                "metric": metric,
                "gamma": gamma,
                "eta": eta,
                "n_pairs": len(group),
                "mean_mac": group["mac"].mean(),
                "mean_ubuntu": group["ubuntu"].mean(),
                "mean_difference_mac_minus_ubuntu": (
                    group["mac"] - group["ubuntu"]
                ).mean(),
                "mean_absolute_difference": group["abs_diff"].mean(),
                "max_absolute_difference": group["abs_diff"].max(),
                "n_equal_at_1e-12": int(
                    (group["abs_diff"] <= 1e-12).sum()
                ),
            })

    print(
        f"{name}: OK — {len(mac)} righe Mac, "
        f"{len(ubu)} righe Ubuntu, 2000 coppie verificate."
    )
    return rows


def main():
    required = [
        "qim_awgn_pilot_config.json",
        "qim_awgn_pilot_per_model.csv",
        "qim_awgn_pilot_stratified_summary.csv",
        "qim_awgn_pilot_summary.csv",
        "host_accuracy_config.json",
        "host_accuracy_per_model.csv",
        "host_accuracy_stratified_summary.csv",
        "host_accuracy_summary.csv",
    ]

    for directory in [MAC, UBU]:
        missing = [f for f in required if not (directory / f).is_file()]
        if missing:
            raise FileNotFoundError(f"{directory}: file mancanti: {missing}")

    rows = []
    for name, spec in EXPERIMENTS.items():
        rows.extend(compare_experiment(name, spec))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(
        ROOT / "platform_comparison_ubuntu_vs_mac_metrics.csv",
        index=False,
    )

    # Le differenze di configurazione sono documentate, non ignorate:
    # alcune possono essere specifiche del sistema operativo.
    config_diffs = {}
    for filename in [
        "qim_awgn_pilot_config.json",
        "host_accuracy_config.json",
    ]:
        with (MAC / filename).open() as f:
            mac_cfg = flatten(json.load(f))
        with (UBU / filename).open() as f:
            ubu_cfg = flatten(json.load(f))

        differences = []
        for key in sorted(set(mac_cfg) | set(ubu_cfg)):
            a = mac_cfg.get(key, "<MISSING>")
            b = ubu_cfg.get(key, "<MISSING>")
            if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
                differences.append({
                    "field": key, "mac": a, "ubuntu": b,
                })
        config_diffs[filename] = differences

    (ROOT / "platform_comparison_config_differences.json").write_text(
        json.dumps(config_diffs, indent=2) + "\n"
    )

    candidate = metrics[
        np.isclose(metrics["gamma"], 0.05)
        & np.isclose(metrics["eta"], 0.005)
    ]

    report = {
        "platforms": ["Mac ARM64", "Ubuntu x86_64"],
        "models_per_configuration": 100,
        "configurations": 20,
        "paired_rows_per_experiment": 2000,
        "candidate_gamma": 0.05,
        "candidate_eta": 0.005,
        "config_differences": {
            name: len(differences)
            for name, differences in config_diffs.items()
        },
        "status": "paired CSV comparison completed; inspect all differences",
    }

    (ROOT / "platform_comparison_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("\nConfigurazione candidata gamma=0.05, eta=0.005:")
    print(candidate.to_string(index=False))
    print("\nCreati:")
    print(ROOT / "platform_comparison_ubuntu_vs_mac_metrics.csv")
    print(ROOT / "platform_comparison_config_differences.json")
    print(ROOT / "platform_comparison_report.json")


if __name__ == "__main__":
    main()
