"""Write results/report.md, results/metrics.json and charts."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write(out_dir, summary, detector, ml, curves, imp, watch):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    test = detector["test"]

    # Lead time histogram
    if test["leads"]:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(test["leads"], bins=range(1, config.LOOKBACK_MONTHS + 2), color="#2f6db5", edgecolor="white")
        ax.set_xlabel("Months of warning before the recall")
        ax.set_ylabel("Recall campaigns")
        ax.set_title("Spike detector: how early recalls were flagged")
        _save(fig, out / "lead_time.png")

    # Precision-recall: model vs baseline
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for name, (p, r, _) in curves.items():
        ax.plot(r, p, label=name)
    ax.axhline(ml["positive_rate"], ls="--", color="gray", label="random")
    ax.set_xlabel("Recall (share of upcoming recalls found)")
    ax.set_ylabel("Precision")
    ax.set_title("Recall risk model vs complaint-count baseline")
    ax.legend()
    _save(fig, out / "pr_curve.png")

    # Feature importance
    top = imp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(top.index, top.values, color="#2f6db5")
    ax.set_xlabel("Drop in PR-AUC when shuffled")
    ax.set_title("What drives the risk score")
    _save(fig, out / "feature_importance.png")

    metrics = {
        "data": summary,
        "detector": {k: v for k, v in test.items() if k != "leads"} | {"thresholds": detector["best"]},
        "model": ml,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [
        "# Results",
        "",
        f"Data through **{summary['data_end']}**: {summary['complaints']:,} complaints, "
        f"{summary['recall_campaigns']:,} recall campaigns, {summary['tracked_keys']:,} vehicle/component combinations tracked.",
        "",
        "## Spike detector (test period: recalls from "
        f"{config.TEST_START[0]} on, thresholds tuned only on {config.TUNE_START[0]} to {config.TUNE_END[0]})",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Thresholds | {detector['best']['min_count']}+ complaints and {detector['best']['ratio']:g}x the past-year average |",
        f"| Detectable recall campaigns | {test['detectable']:,} of {test['campaigns']:,} |",
        f"| Caught early (1 to {config.LOOKBACK_MONTHS} months before) | {test['caught']:,} ({test['coverage']:.1%}) |",
        f"| Median warning time | {test['median_lead']:.0f} months |",
        f"| Alert precision | {test['precision']:.1%} of {test['alerts_scored']:,} alerts |",
        "",
        "![Lead time](lead_time.png)",
        "",
        f"## Recall risk model (predicts a recall in the next {config.HORIZON_MONTHS} months; trained "
        f"{config.TRAIN_START[0]} to {config.TRAIN_END[0]}, tested {config.TEST_MODEL_START[0]} on)",
        "",
        "| Metric | Model | Baseline (complaints last 6 months) |",
        "|---|---|---|",
        f"| ROC-AUC | {ml['roc_auc']:.3f} | {ml['baseline_roc_auc']:.3f} |",
        f"| PR-AUC | {ml['pr_auc']:.3f} | {ml['baseline_pr_auc']:.3f} |",
        f"| Precision in top {config.TOP_K} per month | {ml['precision_at_k']:.1%} | {ml['baseline_precision_at_k']:.1%} |",
        "",
        f"Base rate: {ml['positive_rate']:.2%} of vehicle-component-months get a recall within {config.HORIZON_MONTHS} months, "
        f"so the top-{config.TOP_K} list is **{ml['lift_at_k']:.0f}x** better than random.",
        "",
        "![PR curve](pr_curve.png)",
        "",
        "![Feature importance](feature_importance.png)",
        "",
        f"## Watchlist: highest predicted risk as of {summary['data_end']}",
        "",
        "Model output only. These are statistical flags, not confirmed defects.",
        "",
        "| Make | Model | Year | System | Complaints (6 mo) | Risk |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in watch.iterrows():
        lines.append(f"| {r['make']} | {r['model']} | {int(r['year'])} | {r['system']} | {int(r['s6'])} | {r['risk']:.1%} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return metrics
