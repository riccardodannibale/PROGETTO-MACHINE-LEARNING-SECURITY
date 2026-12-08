# Presentazione orale

La sorgente Beamer è `main.tex`. La presentazione segue il report scientifico e distingue i risultati dei protocolli ufficiali dai follow-up TRAIN-only.

## Compilazione

Su Ubuntu/Debian servono una distribuzione LaTeX con Beamer, TikZ e il supporto
linguistico italiano di `babel`. Se la compilazione segnala
`Unknown option 'italian'` o l'assenza di `italian.ldf`, installare il pacchetto:

```bash
sudo apt-get update
sudo apt-get install texlive-lang-italian
```

Poi compilare dalla directory `presentation`:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

In alternativa, eseguire due passaggi:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Usare `-halt-on-error` evita di considerare valida una build che produce un PDF
ma termina comunque con un errore LaTeX (come accade quando manca il modulo
linguistico italiano).

Il PDF prodotto è `presentation/main.pdf`. Controllare tutte le slide dopo la compilazione, in particolare le tabelle e la slide 3 (pipeline).

I numeri sono riassunti per l'orale; per intervalli completi, protocolli, provenienza e limiti consultare `report/final_report.md`.
