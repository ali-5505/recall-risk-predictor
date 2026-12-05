# Vehicle Recall Risk Predictor

![tests](https://github.com/ali-5505/recall-risk-predictor/actions/workflows/ci.yml/badge.svg)

**Can we see a recall coming from customer complaints?** This project uses NHTSA's public records of every vehicle safety complaint and recall to answer that question in two ways:

1. **Spike detector (statistics):** flags vehicle components whose complaints suddenly jump above their normal level, then measures how many real recalls it flagged early and how many months of warning it gave.
2. **Recall risk model (machine learning):** scores every vehicle, model year and component each month on how likely it is to be recalled in the next 6 months.

## Results (real NHTSA data through December 2026)

Everything below is measured on years the detector and model never saw during tuning or training. Full report: [results/report.md](results/report.md).

**Spike detector** (thresholds tuned on 2012 to 2018 recalls, tested on recalls from 2019 on)

| Metric | Value |
|---|---|
| Recall campaigns tested | 1,750 (1,366 had complaints beforehand, so were detectable) |
| Caught early, 1 to 24 months before the recall | 369 of 1,366 (27%) |
| Median warning time | 14 months |
| Alert precision | 7.3% of 14,449 alerts |

**Recall risk model** (trained 2011 to 2018, tested mid-2019 on; predicts a recall within 6 months)

| Metric | Model | Baseline: rank by complaints in last 6 months |
|---|---|---|
| ROC-AUC | 0.791 | 0.571 |
| PR-AUC | 0.040 | 0.017 |
| Precision of the top 50 each month | 7.6% | 4.1% |

Only 1.19% of vehicle-component-months see a recall within 6 months, so the model's top-50 list is about 6x better than random and roughly 2x better than counting complaints.

![Lead time](results/lead_time.png)
![PR curve](results/pr_curve.png)

**Reading the numbers honestly:** most recalls are not preceded by a clear complaint spike, and most spikes never become recalls, so precision is low by nature. The value is in ranking: the model concentrates real upcoming recalls near the top of the list far better than complaint counts alone.

## Why it matters

Recalls are expensive for automakers and suppliers alike, and the cost grows the later a defect is caught. Software and electronics are now the largest recall category. Since the TREAD Act, automakers have been required to report early-warning data to NHTSA, which screens complaints for defect trends. This project is a small, open version of that kind of early-warning analysis.

## How it works

```
NHTSA complaints (millions)   NHTSA recalls
            \                     /
             v                   v
      SQLite database  (cleaned, one row per complaint per component)
                    |
                    v   SQL: monthly complaint counts per vehicle + component
      Monthly panel   (rolling counts, growth, crash/fire/injury flags, vehicle age, brand share)
           /                          \
          v                            v
  Spike detector                 Recall risk model (gradient boosting)
  tuned on 2012 to 2018,         trained on 2011 to 2018,
  tested on 2019 onward          tested on mid-2019 onward
          \                            /
           v                          v
        results/report.md, metrics.json, charts, current watchlist
```

## Avoiding data leakage

Leakage is the main way projects like this produce fake-good results. The rules here:

- **Every feature for a month uses only complaints received in that month or earlier.** A test proves that adding future complaints doesn't change past features.
- **An alert only counts if it fires 1 to 24 months before the recall.** Complaints surge after a recall is announced, because owners hear about it, and that surge gets no credit.
- **Months right after a recall are excluded** from scoring and training, since that is news noise rather than a signal.
- **Time-based splits:** thresholds and the model are fit on older years and evaluated only on newer years.
- **The baseline matters:** the model is compared against simply ranking vehicles by recent complaint count.

## Run it on the real data

1. Download two files from [NHTSA Datasets and APIs](https://www.nhtsa.gov/nhtsa-datasets-and-apis) and put them in a `data/` folder. No need to unzip:
   - Complaints: `FLAT_CMPL.zip`
   - Recalls: `FLAT_RCL_POST_2010.zip`
2. Run:

```
pip install -r requirements.txt
python run_all.py --complaints data/FLAT_CMPL.zip --recalls data/FLAT_RCL_POST_2010.zip
```

Results go to `results/report.md`. Expect a few minutes and about 3 GB of RAM.

Quick demo on fake data in NHTSA's exact file format (used by the tests and CI):

```
python run_all.py --sample
pytest -v
```

## Limitations

- Many recalls come from automakers' own testing and never show a complaint spike, so no complaint-based method can catch them. The report counts these separately as "not detectable."
- Matching is done by make, model, model year and top-level component system, so a recall that NHTSA files under a different component name than the complaints can be missed.
- A high risk score is a statistical flag, not a confirmed defect.

## Project layout

```
recall_risk/
  load.py        NHTSA flat files -> SQLite, plus the monthly SQL aggregation
  features.py    monthly panel and leakage-safe features
  detect.py      spike detector, backtest, threshold tuning
  model.py       gradient boosting model, evaluation, watchlist
  report.py      report.md, metrics.json, charts
  sample_data.py fake data in NHTSA's layout for tests
run_all.py       one command to run everything
tests/           loader, leakage, detector and end-to-end tests
```
