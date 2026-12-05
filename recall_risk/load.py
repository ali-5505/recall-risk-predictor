"""Load NHTSA complaint and recall flat files into SQLite."""
import io
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd

from . import config


def _open_text(path):
    # Accept a .zip straight from NHTSA or an already-extracted .txt
    path = Path(path)
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        member = next(n for n in zf.namelist() if n.lower().endswith(".txt"))
        return io.TextIOWrapper(zf.open(member), encoding="latin-1", newline="")
    return open(path, encoding="latin-1", newline="")


def _first_line(path):
    with _open_text(path) as f:
        for line in f:
            if line.strip():
                return line.rstrip("\r\n")
    return ""


def read_flat(paths, cols, header_word, chunk_filter, chunksize=250_000, max_chunks=None):
    """Read one or more tab-delimited NHTSA files, keeping only the columns in `cols`."""
    frames = []
    for path in paths:
        first = _first_line(path)
        has_header = first.upper().startswith(header_word)
        n_fields = max(len(first.split("\t")), max(cols.values()) + 1)
        with _open_text(path) as f:
            reader = pd.read_csv(
                f, sep="\t", header=None, names=list(range(n_fields)),
                usecols=list(cols.values()), dtype=str, quoting=3,
                skiprows=1 if has_header else 0, on_bad_lines="skip",
                chunksize=chunksize, engine="c",
            )
            for i, chunk in enumerate(reader):
                if max_chunks is not None and i >= max_chunks:
                    break
                chunk = chunk.rename(columns={v: k for k, v in cols.items()})
                frames.append(chunk_filter(chunk))
    if not frames:
        return pd.DataFrame(columns=list(cols))
    return pd.concat(frames, ignore_index=True)


def _check_layout(df, checks, kind):
    # Fail loudly if NHTSA ever shifts their columns, instead of producing garbage
    for col, pattern in checks.items():
        share = df[col].astype(str).str.fullmatch(pattern).mean() if len(df) else 0
        if share < 0.8:
            raise ValueError(
                f"{kind} file layout looks different than expected: only {share:.0%} of "
                f"'{col}' values match {pattern}. First row: {df.head(1).to_dict('records')}"
            )


def _system(component):
    # "POWER TRAIN:AUTOMATIC TRANSMISSION:..." -> "POWER TRAIN"
    return component.str.split(":").str[0].str.strip().str.upper()


def _clean_common(df):
    df["make"] = df["make"].str.strip().str.upper()
    df["model"] = df["model"].str.strip().str.upper()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["system"] = _system(df["component"].fillna(""))
    return df


def _filter_complaints(chunk):
    chunk = _clean_common(chunk)
    chunk["received"] = pd.to_datetime(chunk["received"], format="%Y%m%d", errors="coerce")
    keep = (
        chunk["year"].between(config.START_MODEL_YEAR, 2035)
        & (chunk["received"].dt.year >= config.START_RECEIVED_YEAR)
        & (chunk["prod_type"].isna() | (chunk["prod_type"].str.strip() == "V"))
        & (chunk["system"] != "")
    )
    out = chunk.loc[keep, ["odino", "make", "model", "year", "system", "received"]].copy()
    out["crash"] = (chunk.loc[keep, "crash"].str.strip() == "Y").astype("int8")
    out["fire"] = (chunk.loc[keep, "fire"].str.strip() == "Y").astype("int8")
    out["injured"] = pd.to_numeric(chunk.loc[keep, "injured"], errors="coerce").fillna(0).astype("int16")
    out["deaths"] = pd.to_numeric(chunk.loc[keep, "deaths"], errors="coerce").fillna(0).astype("int16")
    out["year"] = out["year"].astype("int16")
    return out


def _filter_recalls(chunk):
    chunk = _clean_common(chunk)
    chunk["rcdate"] = pd.to_datetime(chunk["rcdate"], format="%Y%m%d", errors="coerce")
    is_vehicle = (chunk["rcl_type"].str.strip() == "V") | chunk["campno"].str.contains("V", na=False)
    keep = is_vehicle & chunk["year"].between(config.START_MODEL_YEAR, 2035) & chunk["rcdate"].notna()
    out = chunk.loc[keep, ["campno", "make", "model", "year", "system", "rcdate"]].copy()
    out["year"] = out["year"].astype("int16")
    return out


def load_complaints(paths):
    # Peek at the raw layout before trusting the column positions
    raw = read_flat(paths[:1], config.COMPLAINT_COLS, "CMPLID", lambda c: c, chunksize=500, max_chunks=1)
    _check_layout(raw, {"year": r"\d{4}", "received": r"\d{8}"}, "Complaints")
    df = read_flat(paths, config.COMPLAINT_COLS, "CMPLID", _filter_complaints)
    # One complaint can list several components: count each complaint once per system
    df = df.drop_duplicates(["odino", "make", "model", "year", "system"])
    df["month"] = (df["received"].dt.year * 12 + df["received"].dt.month - 1).astype("int32")
    return df.reset_index(drop=True)


def load_recalls(paths):
    raw = read_flat(paths[:1], config.RECALL_COLS, "RECORD_ID", lambda c: c, chunksize=500, max_chunks=1)
    _check_layout(raw, {"campno": r"\d{2}[VETC]\d{6}", "rcdate": r"\d{8}"}, "Recalls")
    df = read_flat(paths, config.RECALL_COLS, "RECORD_ID", _filter_recalls)
    df = df.drop_duplicates(["campno", "make", "model", "year", "system"])
    df["month"] = (df["rcdate"].dt.year * 12 + df["rcdate"].dt.month - 1).astype("int32")
    return df.reset_index(drop=True)


def to_sqlite(complaints, recalls, db_path):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        complaints.to_sql("complaints", con, if_exists="replace", index=False, chunksize=100_000)
        recalls.to_sql("recalls", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_cmpl ON complaints(make, model, year, system, month)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_rcl ON recalls(make, model, year, system, month)")


MONTHLY_SQL = """
SELECT make, model, year, system, month,
       COUNT(*)      AS n,
       SUM(crash)    AS crash,
       SUM(fire)     AS fire,
       SUM(injured)  AS injured,
       SUM(deaths)   AS deaths
FROM complaints
GROUP BY make, model, year, system, month
"""


def monthly_counts(db_path):
    # The aggregation runs in SQL so pandas only ever sees the small monthly table
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(MONTHLY_SQL, con)


def read_recalls(db_path):
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query("SELECT campno, make, model, year, system, month FROM recalls", con)
