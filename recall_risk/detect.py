"""Statistical spike detector and recall backtest."""
import numpy as np
import pandas as pd

from . import config


def spike_alerts(panel, min_count, ratio):
    # A month is a spike if it has enough complaints AND is well above the past year's average
    return (panel["n0"] >= min_count) & (panel["n0"] >= ratio * (panel["base12"] + 0.5))


def backtest(panel, recalls_keyed, alerts, start_month, end_month, data_end):
    """Score a set of alerts against real recalls.

    coverage:  share of detectable recall campaigns with an alert 1 to 24 months BEFORE the recall
    lead:      months between the earliest qualifying alert and the recall date
    precision: share of alerts followed by a recall on that vehicle/component within 24 months
    """
    a = panel.loc[alerts & ~panel["recent_recall"], ["key_id", "month"]]
    alert_months = a.groupby("key_id")["month"].apply(np.array).to_dict()
    first_month = panel.groupby("key_id")["month"].min().to_dict()

    rc = recalls_keyed[(recalls_keyed["month"] >= start_month) & (recalls_keyed["month"] <= end_month)]
    results = []
    for campno, grp in rc.groupby("campno"):
        detectable, best_lead = False, None
        for key_id, rmonth in zip(grp["key_id"], grp["month"]):
            # A recall is only detectable if that vehicle had complaints before the recall
            if first_month.get(key_id, 10**9) >= rmonth:
                continue
            detectable = True
            months = alert_months.get(key_id)
            if months is None:
                continue
            window = months[(months < rmonth) & (months >= rmonth - config.LOOKBACK_MONTHS)]
            if len(window):
                lead = int(rmonth - window.min())
                best_lead = lead if best_lead is None else max(best_lead, lead)
        results.append({"campno": campno, "detectable": detectable, "caught": best_lead is not None, "lead": best_lead})
    res = pd.DataFrame(results, columns=["campno", "detectable", "caught", "lead"])

    det = res[res["detectable"]]
    coverage = det["caught"].mean() if len(det) else 0.0
    leads = det.loc[det["caught"], "lead"].astype(float)

    # Precision only on alerts old enough that we know whether a recall followed
    in_range = a[(a["month"] >= start_month - config.LOOKBACK_MONTHS) &
                 (a["month"] <= min(end_month, data_end - config.LOOKBACK_MONTHS))]
    rmap = recalls_keyed.groupby("key_id")["month"].apply(np.array).to_dict()
    hits = [
        bool(((rmap.get(k, np.array([])) > m) & (rmap.get(k, np.array([])) <= m + config.LOOKBACK_MONTHS)).any())
        for k, m in zip(in_range["key_id"], in_range["month"])
    ]
    precision = float(np.mean(hits)) if hits else 0.0

    return {
        "campaigns": int(len(res)),
        "detectable": int(len(det)),
        "caught": int(det["caught"].sum()),
        "coverage": float(coverage),
        "median_lead": float(leads.median()) if len(leads) else 0.0,
        "mean_lead": float(leads.mean()) if len(leads) else 0.0,
        "alerts_scored": int(len(in_range)),
        "precision": precision,
        "leads": leads.tolist(),
    }


def tune_and_test(panel, recalls_keyed, data_end):
    """Pick spike thresholds on older recalls, then report on newer recalls the tuning never saw."""
    tune_s, tune_e = config.month_index(*config.TUNE_START), config.month_index(*config.TUNE_END)
    test_s = config.month_index(*config.TEST_START)

    grid = []
    for mc in config.SPIKE_MIN_COUNTS:
        for ratio in config.SPIKE_RATIOS:
            r = backtest(panel, recalls_keyed, spike_alerts(panel, mc, ratio), tune_s, tune_e, data_end)
            p, c = r["precision"], r["coverage"]
            f1 = 2 * p * c / (p + c) if (p + c) else 0.0
            grid.append({"min_count": mc, "ratio": ratio, "coverage": c, "precision": p, "f1": f1})
    grid = pd.DataFrame(grid).sort_values("f1", ascending=False)
    best = grid.iloc[0]

    test = backtest(panel, recalls_keyed, spike_alerts(panel, best["min_count"], best["ratio"]),
                    test_s, data_end, data_end)
    return {"grid": grid, "best": {"min_count": int(best["min_count"]), "ratio": float(best["ratio"])}, "test": test}
