# Test suite

La suite è organizzata per componente, così è più semplice individuare regressioni senza mescolare test del protocollo con verifiche di repository.

| Directory | Contenuto |
|---|---|
| `e2/` | Preflight e contratto di rilascio del test E2 |
| `e4/` | Generazione dataset, embedding QIM/AWGN, detector, host accuracy e test evaluator E4 |
| `e5/` | Integrità degli aggregati E5, griglie gamma/AWGN, marker write-once e sweep esplorativo validation-only |
| `repository/` | Verifica dei percorsi richiesti, link Markdown e coerenza dei risultati pubblicati |

Eseguire l'intera suite dalla radice:

```bash
python3 -m pytest tests/ -q
```

I test usano fixture sintetiche e controlli sugli artefatti versionati. Non eseguono il training ufficiale e non autorizzano né riaprono i TEST E1/E2/E4/E5. Il comando di consegna completo è `bash scripts/check_setup.sh`.
