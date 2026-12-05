# Results

Data through **2026-12**: 991,901 complaints, 13,587 recall campaigns, 40,959 vehicle/component combinations tracked.

## Spike detector (test period: recalls from 2019 on, thresholds tuned only on 2012 to 2018)

| Metric | Value |
|---|---|
| Thresholds | 3+ complaints and 2x the past-year average |
| Detectable recall campaigns | 1,366 of 1,750 |
| Caught early (1 to 24 months before) | 369 (27.0%) |
| Median warning time | 14 months |
| Alert precision | 7.3% of 14,449 alerts |

![Lead time](lead_time.png)

## Recall risk model (predicts a recall in the next 6 months; trained 2011 to 2018, tested 2019 on)

| Metric | Model | Baseline (complaints last 6 months) |
|---|---|---|
| ROC-AUC | 0.791 | 0.571 |
| PR-AUC | 0.040 | 0.017 |
| Precision in top 50 per month | 7.6% | 4.1% |

Base rate: 1.19% of vehicle-component-months get a recall within 6 months, so the top-50 list is **6x** better than random.

![PR curve](pr_curve.png)

![Feature importance](feature_importance.png)

## Watchlist: highest predicted risk as of 2026-12

Model output only. These are statistical flags, not confirmed defects.

| Make | Model | Year | System | Complaints (6 mo) | Risk |
|---|---|---|---|---|---|
| TESLA | MODEL Y | 2023 | STEERING | 33 | 51.4% |
| HYUNDAI | SONATA | 2020 | AIR BAGS | 0 | 49.5% |
| TESLA | MODEL Y | 2024 | ELECTRICAL SYSTEM | 10 | 46.2% |
| TESLA | MODEL 3 | 2024 | ELECTRICAL SYSTEM | 6 | 45.7% |
| HONDA | ODYSSEY | 2026 | ELECTRICAL SYSTEM | 36 | 44.1% |
| HYUNDAI | KONA | 2019 | AIR BAGS | 0 | 40.9% |
| CADILLAC | LYRIQ | 2024 | ELECTRICAL SYSTEM | 5 | 39.4% |
| PORSCHE | CAYENNE | 2013 | AIR BAGS | 0 | 39.0% |
| TESLA | MODEL Y | 2023 | ELECTRICAL SYSTEM | 22 | 38.9% |
| HYUNDAI | ELANTRA | 2020 | AIR BAGS | 0 | 38.6% |
| JEEP | WRANGLER | 2024 | ELECTRICAL SYSTEM | 63 | 38.3% |
| TOYOTA | RAV4 | 2021 | AIR BAGS | 1 | 37.9% |
| MAZDA | CX-90 | 2024 | ELECTRICAL SYSTEM | 10 | 37.7% |
| TESLA | MODEL Y | 2026 | STEERING | 23 | 37.4% |
| NISSAN | PATHFINDER | 2015 | LATCHES/LOCKS/LINKAGES | 2 | 36.9% |
| INFINITI | M37 | 2012 | AIR BAGS | 0 | 36.0% |
| HYUNDAI | VENUE | 2020 | ELECTRICAL SYSTEM | 0 | 35.8% |
| HYUNDAI | TUCSON | 2020 | AIR BAGS | 1 | 35.8% |
| KIA | TELLURIDE HYBRID | 2027 | POWER TRAIN | 5 | 35.6% |
| HYUNDAI | SANTA FE | 2024 | ELECTRICAL SYSTEM | 12 | 34.8% |
