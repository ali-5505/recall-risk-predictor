"""Turn monthly complaint counts into a dense vehicle-component-month panel.

Every feature for month m uses only complaints received in month m or earlier.
"""
import numpy as np
import pandas as pd

from . import config

KEY_COLS = ["make", "model", "year", "system"]
FEATURES = [
    "n0", "s3", "s6", "s12", "cum", "base12", "growth",
    "crash12", "fire12", "injured12", "deaths12",
    "age", "months_active", "make_share", "alert3", "had_old_recall", "system_code",
]


def add_keys(df, key_index):
    # Map each make/model/year/system to one integer id
    return df.merge(key_index, on=KEY_COLS, how="inner")


def build_key_index(monthly):
    totals = monthly.groupby(KEY_COLS, as_index=False)["n"].sum()
    totals = totals[totals["n"] >= config.MIN_TOTAL_COMPLAINTS]
    totals = totals.sort_values(KEY_COLS).reset_index(drop=True)
    totals["key_id"] = np.arange(len(totals), dtype="int32")
    return totals[KEY_COLS + ["key_id"]]


def _rolling(grouped_cumsum, grouped, k):
    # Sum of the last k months (including this one) from a per-key running total
    prev = grouped_cumsum.groupby(grouped).shift(k).fillna(0)
    return grouped_cumsum - prev


def build_panel(monthly, key_index, end_month):
    m = add_keys(monthly, key_index)
    first = m.groupby("key_id")["month"].min()

    # Dense months: from each key's first complaint to the end of the data (capped at 10 years)
    starts = first.values
    stops = np.minimum(end_month, starts + 120)
    lengths = (stops - starts + 1).astype(int)
    key_ids = np.repeat(first.index.values, lengths)
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    panel = pd.DataFrame({"key_id": key_ids.astype("int32"), "month": (np.repeat(starts, lengths) + offsets).astype("int32")})

    cols = ["n", "crash", "fire", "injured", "deaths"]
    panel = panel.merge(m[["key_id", "month"] + cols], on=["key_id", "month"], how="left")
    panel[cols] = panel[cols].fillna(0).astype("float32")
    panel = panel.sort_values(["key_id", "month"]).reset_index(drop=True)

    g = panel["key_id"]
    cs = panel.groupby(g)["n"].cumsum()
    panel["n0"] = panel["n"]
    panel["cum"] = cs
    panel["s3"] = _rolling(cs, g, 3)
    panel["s6"] = _rolling(cs, g, 6)
    panel["s12"] = _rolling(cs, g, 12)
    panel["base12"] = (_rolling(cs, g, 13) - panel["n0"]) / 12.0
    panel["growth"] = panel["s3"] / (panel["s6"] - panel["s3"] + 1.0)
    for col in ["crash", "fire", "injured", "deaths"]:
        ccs = panel.groupby(g)[col].cumsum()
        panel[f"{col}12"] = _rolling(ccs, g, 12)

    # Raw monthly columns are no longer needed once the rolling features exist
    panel = panel.drop(columns=["n", "crash", "fire", "injured", "deaths"])
    panel = panel.merge(key_index, on="key_id", how="left")
    panel["age"] = (panel["month"] // 12 - panel["year"]).astype("float32")
    panel["months_active"] = (panel["month"] - panel["key_id"].map(first)).astype("float32")

    # Normalize by how many complaints the whole brand gets (big brands get more of everything)
    make_month = monthly.groupby(["make", "month"], as_index=False)["n"].sum()
    make_month = make_month.sort_values(["make", "month"])
    full = make_month.set_index(["make", "month"])["n"]
    make_s12 = _make_rolling_12(full)
    panel = panel.merge(make_s12, on=["make", "month"], how="left")
    panel["make_share"] = (panel["s12"] / panel["make_s12"].clip(lower=1)).fillna(0).astype("float32")

    codes = {s: i for i, s in enumerate(sorted(panel["system"].unique()))}
    panel["system_code"] = panel["system"].map(codes).astype("int16")
    panel.attrs["system_codes"] = codes
    return panel


def _make_rolling_12(make_month_series):
    # Rolling 12-month complaint total per make, on a dense month grid
    out = []
    for make, s in make_month_series.groupby(level=0):
        s = s.droplevel(0)
        idx = np.arange(s.index.min(), s.index.max() + 1)
        dense = s.reindex(idx, fill_value=0)
        roll = dense.rolling(12, min_periods=1).sum()
        out.append(pd.DataFrame({"make": make, "month": idx.astype("int32"), "make_s12": roll.values}))
    return pd.concat(out, ignore_index=True)


def add_recall_context(panel, recalls_keyed):
    """Attach the most recent past recall and the next future recall for each row."""
    r = recalls_keyed[["key_id", "month"]].drop_duplicates().rename(columns={"month": "rmonth"})
    r = r.astype({"key_id": "int64", "rmonth": "int64"}).sort_values("rmonth")
    p = panel.sort_values("month")
    left = p[["key_id", "month"]].astype("int64")

    last = pd.merge_asof(left, r, left_on="month", right_on="rmonth",
                         by="key_id", direction="backward")
    nxt = pd.merge_asof(left, r, left_on="month", right_on="rmonth",
                        by="key_id", direction="forward", allow_exact_matches=False)
    p = p.assign(last_recall=last["rmonth"].values, next_recall=nxt["rmonth"].values)
    p = p.sort_values(["key_id", "month"]).reset_index(drop=True)

    since = p["month"] - p["last_recall"]
    p["recent_recall"] = since.le(config.POST_RECALL_QUIET_MONTHS).fillna(False).astype(bool)
    p["had_old_recall"] = since.gt(config.POST_RECALL_QUIET_MONTHS).fillna(False).astype("int8")
    ahead = p["next_recall"] - p["month"]
    p["label"] = ahead.le(config.HORIZON_MONTHS).fillna(False).astype("int8")
    return p
