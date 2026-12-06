# E2 — indice degli entry point storici

I runner E2 restano direttamente in scripts/ perché i gate G5–G7 verificano percorsi, hash e registri storici. Non spostarli in questa cartella: sarebbe una modifica al protocollo, non una semplice riorganizzazione.

Entry point principali:

- scripts/run_e2_paired_v0.py: runner paired ID/OOD.
- scripts/e2_synthetic_spread.py: encoder spread-spectrum specifico del progetto.
- scripts/e2_intensity_train_audit.py, scripts/e2_g3_cnn_forward_train.py, scripts/e2_g3_train_utility.py: audit e pilot di utilità.
- scripts/e2_g6_audit_validation_v2.py, scripts/e2_g6_run_validation.sh: gate validation.
- scripts/e2_g7_prepare_test_release.py, scripts/e2_g7_run_test.sh, scripts/e2_g7_audit_test.py, scripts/e2_g7_compare_platforms.py: rilascio, esecuzione e audit del test.

I risultati pubblicati sono in results/e2_final/; manifest e split condivisi sono in manifests/e1_uniform_v1/. La guida operativa è in [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md) e i dettagli scientifici nel report.

Non riaprire né rieseguire il TEST già valutato.