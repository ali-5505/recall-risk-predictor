import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recall_risk import config, detect, features, load, pipeline, sample_data  # noqa: E402

M = config.month_index


def monthly_from(rows):
    # rows: (make, model, year, system, month, n)
    df = pd.DataFrame(rows, columns=["make", "model", "year", "system", "month", "n"])
    for c in ["crash", "fire", "injured", "deaths"]:
        df[c] = 0
    return df


def make_panel(monthly, recalls, end):
    key_index = features.build_key_index(monthly)
    panel = features.build_panel(monthly, key_index, end)
    rk = features.add_keys(recalls, key_index)
    return features.add_recall_context(panel, rk), rk


# ---------- Loader ----------

def test_loader_reads_nhtsa_layout(tmp_path):
    cmpl, rcl = sample_data.generate(tmp_path)
    c = load.load_complaints([cmpl])
    r = load.load_recalls([rcl])
    assert len(c) > 1000 and len(r) > 50
    assert c["month"].between(M(2008, 1), M(2024, 12)).all()
    assert set(r["system"]) <= set(c["system"])


def test_loader_rejects_shifted_columns(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("\n".join("\t".join(["x"] * 51) for _ in range(20)) + "\n")
    with pytest.raises(ValueError, match="layout looks different"):
        load.load_complaints([bad])


# ---------- Leakage ----------

def test_features_never_use_future_complaints():
    base = [("FORD", "ESCAPE", 2015, "ENGINE", M(2015, m), 2) for m in range(1, 13)]
    future = [("FORD", "ESCAPE", 2015, "ENGINE", M(2016, 6), 40)]
    rec = pd.DataFrame(columns=["campno", "make", "model", "year", "system", "month"])
    end = M(2016, 12)
    p1, _ = make_panel(monthly_from(base), rec, end)
    p2, _ = make_panel(monthly_from(base + future), rec, end)
    cols = ["n0", "s3", "s6", "s12", "cum", "base12", "growth"]
    cut = M(2016, 5)
    a = p1[p1["month"] <= cut][cols].reset_index(drop=True)
    b = p2[p2["month"] <= cut][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_label_only_marks_months_before_recall():
    rows = [("JEEP", "CHEROKEE", 2014, "STEERING", M(2014, m), 1) for m in range(1, 13)]
    rmonth = M(2015, 6)
    rec = pd.DataFrame([("15V001000", "JEEP", "CHEROKEE", 2014, "STEERING", rmonth)],
                       columns=["campno", "make", "model", "year", "system", "month"])
    p, _ = make_panel(monthly_from(rows), rec, M(2016, 12))
    lab = p.set_index("month")["label"]
    assert lab[rmonth - 6] == 1 and lab[rmonth - 1] == 1
    assert lab[rmonth - 7] == 0
    # The recall month itself and after are not "upcoming" anymore
    assert lab[rmonth] == 0 and lab[rmonth + 1] == 0
    assert p.set_index("month")["recent_recall"][rmonth + 3]


# ---------- Detector ----------

def test_detector_catches_spike_before_recall_and_ignores_after():
    quiet = [("HONDA", "CIVIC", 2016, "AIR BAGS", M(2016, m), 1) for m in range(1, 13)]
    spike = [("HONDA", "CIVIC", 2016, "AIR BAGS", M(2017, 3), 12)]
    news = [("HONDA", "CIVIC", 2016, "AIR BAGS", M(2017, 9), 30)]
    rmonth = M(2017, 7)
    rec = pd.DataFrame([("17V002000", "HONDA", "CIVIC", 2016, "AIR BAGS", rmonth)],
                       columns=["campno", "make", "model", "year", "system", "month"])
    p, rk = make_panel(monthly_from(quiet + spike + news), rec, M(2020, 12))
    alerts = detect.spike_alerts(p, 3, 3.0)
    r = detect.backtest(p, rk, alerts, M(2017, 1), M(2017, 12), M(2020, 12))
    assert r["caught"] == 1
    assert r["leads"] == [4.0]
    # The post-recall news surge is excluded, so it can't count as a false alarm either
    assert r["precision"] == 1.0


def test_detector_does_not_get_credit_for_alerts_after_recall():
    quiet = [("TOYOTA", "RAV4", 2018, "ENGINE", M(2018, m), 1) for m in range(1, 13)]
    late = [("TOYOTA", "RAV4", 2018, "ENGINE", M(2019, 8), 25)]
    rmonth = M(2019, 6)
    rec = pd.DataFrame([("19V003000", "TOYOTA", "RAV4", 2018, "ENGINE", rmonth)],
                       columns=["campno", "make", "model", "year", "system", "month"])
    p, rk = make_panel(monthly_from(quiet + late), rec, M(2021, 12))
    r = detect.backtest(p, rk, detect.spike_alerts(p, 3, 3.0), M(2019, 1), M(2019, 12), M(2021, 12))
    assert r["detectable"] == 1 and r["caught"] == 0


# ---------- End to end ----------

def test_end_to_end_on_sample(tmp_path):
    cmpl, rcl = sample_data.generate(tmp_path / "data")
    metrics = pipeline.run([cmpl], [rcl], tmp_path / "x.db", tmp_path / "out")
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved["detector"]["detectable"] > 0
    assert 0.5 < saved["model"]["roc_auc"] <= 1.0
    assert (tmp_path / "out" / "report.md").exists()
    assert metrics["model"]["pr_auc"] > metrics["model"]["positive_rate"]
