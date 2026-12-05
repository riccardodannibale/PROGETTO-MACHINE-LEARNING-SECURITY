# E2 — spread-spectrum e gate di integrità

Questa directory è un **indice documentale intenzionale**. I runner E2 storici restano nella radice di `scripts/` perché il protocollo e i gate G5–G7 verificano hash, percorsi esatti, file committati e registri storici. Spostarli in questa cartella cambierebbe la provenienza dell'esperimento e invaliderebbe i controlli; non è un'operazione di sola organizzazione.

Entry point e helper E2 mantenuti in `scripts/`:

- `run_e2_paired_v0.py`: runner principale congelato;
- `e2_synthetic_spread.py`: encoder didattico;
- `e2_intensity_train_audit.py`, `e2_g3_cnn_forward_train.py`, `e2_g3_train_utility.py`: audit e pilot G2/G3;
- `e2_g6_audit_validation_v2.py`, `e2_g6_run_validation.sh`: gate di validation;
- `e2_g7_prepare_test_release.py`, `e2_g7_run_test.sh`, `e2_g7_audit_test.py`, `e2_g7_compare_platforms.py`: autorizzazione, esecuzione e audit del test.

I quattro registri E2 in `docs/` e il manifest in `manifests/e1_uniform_v1/` fanno parte della catena di provenienza. Consultare [la relazione](../../report/final_report.md) e [i registri E2](../../docs/README.md) prima di intervenire.

**Non modificare o rieseguire i gate sul test già aperto.** Il protocollo E2 è storico e i relativi output sono già pubblicati.
