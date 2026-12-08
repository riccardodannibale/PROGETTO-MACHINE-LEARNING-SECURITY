# Presentazione orale

La sorgente Beamer è `main.tex`. La presentazione segue il report scientifico e distingue i risultati dei protocolli ufficiali dai follow-up TRAIN-only.

## Compilazione

Su Ubuntu con una distribuzione LaTeX che includa Beamer, TikZ e i pacchetti standard:

```bash
cd presentation
latexmk -pdf -interaction=nonstopmode main.tex
```

In alternativa:

```bash
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Il PDF prodotto è `presentation/main.pdf`. Controllare tutte le slide dopo la compilazione, in particolare le tabelle e la slide 3 (pipeline).

I numeri sono riassunti per l'orale; per intervalli completi, protocolli, provenienza e limiti consultare `report/final_report.md`.
