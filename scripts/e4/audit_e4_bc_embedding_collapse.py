from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path.home() / "mlsec-local/runs/e4/detectors_bc_qim_v1"
OUT = Path("results/e4/embedding_collapse_audit_v1")
OUT.mkdir(parents=True, exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

records = []
input_hashes = {}
support_ids_by_fit = {}

for detector in ("B", "C"):
    for repeat in range(10):
        fit = ROOT / f"detector_{detector}" / f"fit_{repeat:02d}"
        npz_path = fit / "support_artifacts.npz"
        csv_path = fit / "support_manifest.csv"

        if not npz_path.is_file() or not csv_path.is_file():
            raise FileNotFoundError(f"Artefatti mancanti: {fit}")

        input_hashes[str(npz_path)] = sha256(npz_path)
        input_hashes[str(csv_path)] = sha256(csv_path)

        with np.load(npz_path) as data:
            E = np.asarray(data["support_embeddings"], dtype=np.float64)
            y = np.asarray(data["support_labels"], dtype=np.int64)

        manifest = pd.read_csv(csv_path)
        if "row_index" not in manifest.columns:
            raise ValueError(f"row_index assente in {csv_path}")

        rows = manifest["row_index"].to_numpy(dtype=np.int64)

        if E.ndim != 2 or E.shape[0] != 6 or y.shape != (6,):
            raise ValueError(f"Shape inattesa: {detector} fit {repeat}")
        if len(rows) != 6 or not np.isfinite(E).all():
            raise ValueError(f"Supporti non validi: {detector} fit {repeat}")
        if set(np.unique(y)) != {0, 1}:
            raise ValueError(f"Etichette inattese: {detector} fit {repeat}")

        unique_rows, counts = np.unique(rows, return_counts=True)
        if len(unique_rows) != 3 or not np.all(counts == 2):
            raise ValueError(f"Attese 3 identità appaiate: {detector} fit {repeat}")

        for row in unique_rows:
            labels_for_row = y[rows == row]
            if sorted(labels_for_row.tolist()) != [0, 1]:
                raise ValueError(f"Coppia benign/stego non valida: {detector} fit {repeat}")

        support_ids_by_fit[(detector, repeat)] = sorted(unique_rows.tolist())

        D2 = np.sum((E[:, None, :] - E[None, :, :]) ** 2, axis=2)
        upper = np.triu(np.ones((6, 6), dtype=bool), k=1)
        same_row = rows[:, None] == rows[None, :]
        same_label = y[:, None] == y[None, :]

        masks = {
            "paired": upper & same_row & ~same_label,
            "same_class_cross_id": upper & ~same_row & same_label,
            "different_class_cross_id": upper & ~same_row & ~same_label,
        }

        values = {}
        for name, mask in masks.items():
            if mask.sum() == 0:
                raise ValueError(f"Nessuna coppia per {name}: {detector} fit {repeat}")
            values[name] = float(D2[mask].mean())

        centroid_d2 = float(np.sum(
            (E[y == 0].mean(axis=0) - E[y == 1].mean(axis=0)) ** 2
        ))

        records.append({
            "detector": detector,
            "repeat": repeat,
            "n_support_identities": len(unique_rows),
            "embedding_dim": int(E.shape[1]),
            **values,
            "cross_class_over_same_class": (
                values["different_class_cross_id"] /
                values["same_class_cross_id"]
            ),
            "centroid_d2": centroid_d2,
        })

# B e C devono usare le stesse identità per ogni ripetizione.
for repeat in range(10):
    if support_ids_by_fit[("B", repeat)] != support_ids_by_fit[("C", repeat)]:
        raise ValueError(f"Supporti B/C non appaiati nel fit {repeat}")

df = pd.DataFrame(records).sort_values(["detector", "repeat"])
metrics = [
    "paired",
    "same_class_cross_id",
    "different_class_cross_id",
    "cross_class_over_same_class",
    "centroid_d2",
]

summary = {}
for detector, group in df.groupby("detector"):
    summary[detector] = {}
    for metric in metrics:
        values = group[metric].to_numpy(dtype=float)
        summary[detector][metric] = {
            "mean": float(values.mean()),
            "std_sample": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

csv_out = OUT / "embedding_collapse_per_fit.csv"
json_out = OUT / "embedding_collapse_summary.json"
config_out = OUT / "audit_config.json"

df.to_csv(csv_out, index=False, float_format="%.12g")

config = {
    "audit": "E4 B/C post-hoc embedding collapse",
    "scope": "support TRAIN artifacts only",
    "training_performed": False,
    "validation_read": False,
    "test_read": False,
    "detectors": ["B", "C"],
    "fits_per_detector": 10,
    "support_identities_per_fit": 3,
    "paired_supports_B_C_verified": True,
    "distance": "squared Euclidean distance on exported support embeddings",
    "ratio": "mean different-class cross-ID distance / mean same-class cross-ID distance",
    "input_root": str(ROOT),
    "input_sha256": input_hashes,
    "script_sha256": sha256(Path(__file__)),
}

json_out.write_text(
    json.dumps({"metrics": summary}, indent=2, sort_keys=True) + "\n"
)
config_out.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

checksum_path = OUT / "SHA256SUMS"
files = [csv_out, json_out, config_out]
checksum_path.write_text(
    "".join(f"{sha256(path)}  {path.name}\n" for path in files)
)

print("===== RIEPILOGO AUDIT E4 B/C =====")
print(df.groupby("detector")[metrics].agg(["mean", "std", "min", "max"]).to_string())
print("\n===== VERIFICHE =====")
print("Fit analizzati:", len(df))
print("Supporti B/C appaiati per tutte le 10 ripetizioni: PASS")
print("Training eseguito: NO")
print("Validation letta: NO")
print("TEST letto: NO")
print("\n===== OUTPUT =====")
for path in [csv_out, json_out, config_out, checksum_path]:
    print(path)
