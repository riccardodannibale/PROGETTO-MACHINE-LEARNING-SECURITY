#!/usr/bin/env python3
"""Check the lean submission layout and relative Markdown links."""
from pathlib import Path
import csv
import math
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
LINK_RE = re.compile(r"!?\[[^]]*\]\(([^)]+)\)")

required = (
    "README.md",
    "REPRODUCIBILITY.md",
    "LICENSE",
    "CITATION.cff",
    "docs/SUBMISSION_CHECKLIST.md",
    "docs/e4/E4_TEST_EVALUATION.md",
    "docs/e4/E4_TEST_EVALUATION_PREFLIGHT.md",
    "docs/e4/E4_BC_TRAINING_RUNNER_SPEC.md",
    "scripts/check_setup.sh",
    "results/e4/heldout_test_v1/detector_centroid_fpr05_summary.csv",
    "results/e4/heldout_test_v1/detector_paired_bc_auroc.csv",
    "results/e4/heldout_test_v1/detector_paired_bc_auprc.csv",
    "results/e4/heldout_test_v1/decoder_summary.csv",
    "results/e4/heldout_test_v1/host_function_summary.csv",
    "report/final_report.md",
    "scripts/export_report_pdf.sh",
    "scripts/verify_published_results.py",
    "scripts/run_e2_paired_v0.py",
    "scripts/e2/INDEX.md",
    "scripts/run_modelxray_on_maleficnet_pair.py",
    "docs/MaleficNet_pair_diagnostic.md",
    "docs/PAYLOAD_CORRELATION_EXPERIMENT.md",
    "scripts/run_e1_payload_correlation.py",
    "scripts/finalize_e1_payload_correlation.py",
    "scripts/run_maleficnet_payload_transfer.py",
    "tests/e1/test_maleficnet_payload_transfer.py",
    "tests/e1/test_payload_correlation_protocol.py",
    "presentation/main.tex",
    "presentation/main.pdf",
    "presentation/README.md",
    "results/e1/payload_correlation_pilot_20261208/README.md",
    "results/e1/payload_correlation_paper_distinct_20261209/README.md",
    "Beyond_the_X-Ray_final_report.pdf",
    "results/e2/matched_l2_detector_train_only_v1/README.md",
    "results/e4/train_only_diagnostics_v2/README.md",
    "results/e5/heldout_test_v2/README.md",
    "results/maleficnet_pair_diagnostic_v1/README.md",

    "scripts/e1/make_e1_frozen_splits.py",
    "scripts/e1/plot_e1_comparison.py",
    "scripts/e1/run_e1_v2_matrix.sh",
    "scripts/e1/run_e1_v2_test_matrix.sh",
    "scripts/e3/e3_matched_controls.py",
    "scripts/e3/e3_compare_controls.py",
    "tests/e2/test_g5_preflight.py",
    "tests/e2/test_g7_release_contract.py",
    "tests/e4/test_bc_data_generator.py",
    "tests/e4/test_bc_training_runner.py",
    "tests/e4/test_detector_a_xlsb.py",
    "tests/e4/test_final_preflight.py",
    "tests/e4/test_host_accuracy.py",
    "tests/e4/test_prepare_dataset.py",
    "tests/e4/test_qim.py",
    "tests/e4/test_qim_awgn_pilot.py",
    "tests/e4/test_qim_pilot.py",
    "tests/e4/test_test_evaluator.py",
    "tests/e5/test_published_results.py",
    "tests/e1/test_maleficnet_pair_diagnostic.py",
    "tests/repository/test_layout.py",
    "tests/repository/test_published_results_verifier.py",
    "tests/e2/test_g5_preflight.py",
    "tests/e2/test_g7_release_contract.py",
    "docs/E2_PROTOCOL_FROZEN.md",
    "docs/E2_G7_TEST_RELEASE_NOTICE.md",
    "docs/E2_G3_UTILITY_RESULTS.md",
    "docs/E2_PROTOCOL_FINAL_REVIEW.md",
    "manifests/e1_uniform_v1/splits.csv",
    "external/ModelXRay",
)
# Inspect only files tracked by Git: pytest and other tools create cache
# directories (for example .pytest_cache/README.md) during the test run.
tracked = subprocess.run(
    ["git", "ls-files", "-z"],
    cwd=ROOT,
    check=True,
    capture_output=True,
).stdout.decode("utf-8").split(chr(0))
readmes = {
    p for p in tracked
    if p.endswith("/README.md") and p != "README.md" and not p.startswith("external/")
}
# The root README remains the project entry point. These scoped READMEs are
# intentionally retained because they document the oral slides and published
# result bundles; unexpected nested README files still fail the layout check.
allowed_readmes = {
    "presentation/README.md",
    "results/e1/payload_correlation_pilot_20261208/README.md",
    "results/e1/payload_correlation_paper_distinct_20261209/README.md",
    "results/e2/matched_l2_detector_train_only_v1/README.md",
    "results/e4/train_only_diagnostics_v2/README.md",
    "results/e5/heldout_test_v2/README.md",
    "results/maleficnet_pair_diagnostic_v1/README.md",
}
if readmes != allowed_readmes:
    unexpected = sorted(readmes - allowed_readmes)
    missing_docs = sorted(allowed_readmes - readmes)
    details = []
    if unexpected:
        details.append("unexpected: " + ", ".join(unexpected))
    if missing_docs:
        details.append("missing: " + ", ".join(missing_docs))
    raise SystemExit("Nested README allowlist mismatch (" + "; ".join(details) + ")")

missing = [p for p in required if not (ROOT / p).exists()]
if missing:
    raise SystemExit("Missing required submission paths: " + ", ".join(missing))

# The frozen E2 protocol is a historical integrity record. Its references
# describe the original experiment-time layout and are intentionally not
# rewritten as part of the submission cleanup.
broken = []
for doc in ROOT.rglob("*.md"):
    if ".git" in doc.parts or "external" in doc.parts or doc.name == "E2_PROTOCOL_FROZEN.md":
        continue
    content = doc.read_text(encoding="utf-8")
    for match in LINK_RE.finditer(content):
        target = match.group(1).strip().split()[0].strip("<>")
        parts = urlsplit(target)
        if parts.scheme or target.startswith("#") or not parts.path:
            continue
        path = Path(unquote(parts.path))
        resolved = path if path.is_absolute() else doc.parent / path
        if not resolved.exists():
            broken.append(f"{doc.relative_to(ROOT)} -> {target}")
if broken:
    raise SystemExit("Broken Markdown links:\n" + "\n".join(broken))


def read_csv(relative_path: str) -> list[dict[str, str]]:
    path = ROOT / relative_path
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# Published E4 TEST summaries must be complete and numerically self-consistent.
detector = read_csv("results/e4/heldout_test_v1/detector_centroid_fpr05_summary.csv")
if len(detector) != 15:
    raise SystemExit(f"E4 TEST detector summary: expected 15 rows, found {len(detector)}")
if {(r["detector"], r["eta"]) for r in detector} != {
    (d, eta) for d in ("A", "B", "C") for eta in ("0.0000", "0.0050", "0.0075", "0.0100", "0.0200")
}:
    raise SystemExit("E4 TEST detector summary: unexpected detector/eta grid")
for row in detector:
    low, value, high = (float(row[k]) for k in ("AUROC_ci95_low", "AUROC", "AUROC_ci95_high"))
    if not (math.isfinite(low) and math.isfinite(value) and math.isfinite(high) and low <= 0.5 <= high):
        raise SystemExit(f"E4 TEST AUROC interval must include chance level: {row}")
    if not math.isclose(1.0 - float(row["TPR_at_FPR_target"]), float(row["FNR"]), abs_tol=1e-6):
        raise SystemExit(f"E4 TEST TPR/FNR mismatch: {row}")

for metric in ("auroc", "auprc"):
    paired = read_csv(f"results/e4/heldout_test_v1/detector_paired_bc_{metric}.csv")
    if len(paired) != 10:
        raise SystemExit(f"E4 TEST paired B/C {metric}: expected 10 rows, found {len(paired)}")
    if any(float(r["ci95_low"]) > 0.0 or float(r["ci95_high"]) < 0.0 for r in paired):
        raise SystemExit(f"E4 TEST paired B/C {metric}: interval excluding zero")

decoder = read_csv("results/e4/heldout_test_v1/decoder_summary.csv")
if len(decoder) != 5:
    raise SystemExit(f"E4 TEST decoder summary: expected 5 rows, found {len(decoder)}")
decoder = sorted(decoder, key=lambda r: float(r["eta"]))
bers = [float(r["ber"]) for r in decoder]
recoveries = [float(r["exact_recovery"]) for r in decoder]
if any(a > b for a, b in zip(bers, bers[1:])) or any(a < b for a, b in zip(recoveries, recoveries[1:])):
    raise SystemExit("E4 TEST decoder summary: BER/recovery trend is inconsistent with the published grid")

host = read_csv("results/e4/heldout_test_v1/host_function_summary.csv")
if len(host) != 5 or any(not math.isfinite(float(r["delta_stego_awgn_vs_benign_awgn_fraction"])) for r in host):
    raise SystemExit("E4 TEST host-function summary: invalid rows or nonfinite delta")

for path in (".github", "REPRODUCING.md", "docs/experimental_design.md",
             "docs/results_and_limitations.md", "docs/setup.md", "report/final_report.pdf",
             "report/final_report.docx", "results/analysis", "results/validation",
             "results/pilots", "report/Relazione_Beyond_the_XRay.md",
             "report/Relazione_Beyond_the_XRay.pdf", "report/Relazione_Beyond_the_XRay.docx",
             "report/final_report-1.pdf", "docs/E4_QIM_PILOT.md",
             "tests/test_e2_g5_preflight.py", "tests/test_e2_g7_release_contract.py",
             "tests/test_e4_bc_data_generator.py", "tests/test_e4_bc_training_runner.py",
             "tests/test_e4_detector_a_xlsb.py", "tests/test_e4_final_preflight.py",
             "tests/test_e4_host_accuracy.py", "tests/test_e4_prepare_dataset.py",
             "tests/test_e4_qim.py", "tests/test_e4_qim_awgn_pilot.py",
             "tests/test_e4_qim_pilot.py", "tests/test_e4_test_evaluator.py",
             "tests/test_e5_published_results.py", "tests/test_repository_layout.py",
             "tests/test_verify_published_results.py",
             "tests/test_e2_g2_audit_helpers.py",
             "tests/test_e2_g3_utility_helpers.py", "tests/test_e2_g6_csv_roundtrip.py",
             "tests/test_e2_g7_audit_helpers.py", "tests/test_e2_spread_synthetic.py", "tests/test_e3_controls.py"):
    if (ROOT / path).exists():
        raise SystemExit(f"Redundant submission path remains: {path}")

print("SUBMISSION LAYOUT OK: essential files exist and relative Markdown links resolve")
