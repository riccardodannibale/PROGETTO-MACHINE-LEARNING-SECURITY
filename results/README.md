# Risultati pubblicati

Questa directory contiene riepiloghi aggregati, figure e artefatti di provenienza selezionati. I checkpoint, i pesi originali, le cache complete e le predizioni per singolo modello restano negli archivi locali indicati nella relazione.

| Percorso | Contenuto |
|---|---|
| `test/e1_uniform_v2/` | Risultati E1 Ubuntu |
| `replicas/e1_mac_m4/` | Replica E1 Mac M4 |
| `e2_final/` | Metriche paired ID/OOD, confronti cross-platform e figure E2 |
| `e3_final/` | Controlli matched e audit cross-platform E3 |
| `e4/` | Pilot QIM/AWGN, host-function summary, confronti e TEST aggregato |
| `e5/validation_v1/` | Riepiloghi E5 di validation |
| `e5/heldout_test_v1/` | Riepiloghi TEST E5, run config e marker write-once |
| `e5/exploratory_validation_gamma_1_2_5/` | Sweep QIM ad alto gamma svolto esclusivamente su VALIDATION |
| `figures/e1/` | Figure E1 versionate |

I nomi storici `test/`, `replicas/`, `e2_final/` ed `e3_final/` vengono conservati perché sono referenziati da verificatori, documentazione e script. Non rinominarli senza aggiornare in modo coordinato codice, test e report.

**Importante:** le tabelle E5 in `heldout_test_v1/` sono gli esiti ufficiali del TEST; lo sweep ad alto gamma è esplorativo e non va aggregato o presentato come un secondo TEST indipendente.
