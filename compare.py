"""
Two-CSV regression comparison — pure logic, no I/O dependencies beyond pandas.

A regression CSV has, per row, one tx_id (a single submission) and per field a
triplet of columns: `GT <field>`, `<field>` (extracted value), `Accuracy <field>`.
Plus a `Confidence <field>` block at the end. Row 0 is the header, row 1 is a
Data Dictionary ID schema row (skip it), rows 2..N are real data.

Public API:
    load_csv(path) -> Batch
    compare(batch_a, batch_b) -> ComparisonResult
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd


# Filename patterns we recognise:
#   1. Full Bold Penguin: "<Tenant> Regression - 2026-05-07T01_34 05-07 job-1192BC7CAFEA15E19 chubb-uk-regression-testing-c0001.csv"
#   2. Anonymized:        "batch_a_2026-05-07.csv"
#   3. Fallback date:     anything containing YYYY-MM-DD
RUN_RE = re.compile(r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}_\d{2})\s+\d{2}-\d{2}\s+(?P<job>job-[\w-]+)")
DATE_ONLY_RE = re.compile(r"(?P<date>\d{4}-\d{2}-\d{2})")


@dataclass
class Batch:
    label: str                       # short display label, e.g. "2026-05-07"
    run_ts: datetime | None          # parsed timestamp
    job_id: str | None               # job identifier
    source_file: str                 # original filename
    per_field: pd.DataFrame          # cols: field, accuracy, n
    long_form: pd.DataFrame          # cols: tx_id, filename, field, gt, extracted, accuracy
    overall_accuracy: float          # mean accuracy across all (row, field) cells

    @property
    def n_rows(self) -> int:
        return self.long_form["tx_id"].nunique() if not self.long_form.empty else 0

    @property
    def n_fields(self) -> int:
        return len(self.per_field)


@dataclass
class ComparisonResult:
    batch_a: Batch
    batch_b: Batch
    side_by_side: pd.DataFrame       # cols: field, acc_a, acc_b, delta, n_a, n_b, severity
    overall_a: float
    overall_b: float
    overall_delta: float


# ------------------------------------------------------------------ loaders

def _parse_filename_metadata(filename: str) -> tuple[datetime | None, str | None]:
    """
    Extract (run_timestamp, job_id) from a CSV filename.

    Falls back to a YYYY-MM-DD pattern (anonymized filenames) and lastly None.
    """
    m = RUN_RE.search(filename)
    if m:
        ts = datetime.strptime(m.group("ts"), "%Y-%m-%dT%H_%M")
        return ts, m.group("job")

    m2 = DATE_ONLY_RE.search(filename)
    if m2:
        ts = datetime.strptime(m2.group("date"), "%Y-%m-%d")
        return ts, None

    return None, None


def load_csv(path: str | Path) -> Batch:
    """Parse one regression CSV into a Batch."""
    path = Path(path)
    # Read raw to get header + skip the dictionary id row (row 1)
    df = pd.read_csv(path, skiprows=[1], dtype=str, keep_default_na=False)

    # Identify the per-field column triplets
    field_triplets: list[tuple[str, str, str, str]] = []  # (field, gt_col, ext_col, acc_col)
    for col in df.columns:
        if col.startswith("GT "):
            fname = col[3:]
            ext_col = fname  # bare extracted value column
            acc_col = f"Accuracy {fname}"
            if ext_col in df.columns and acc_col in df.columns:
                field_triplets.append((fname, col, ext_col, acc_col))

    # Long-form
    rows = []
    for _, r in df.iterrows():
        tx_id = r.get("tx_id", "")
        filename = r.get("Filename", "")
        if not tx_id:
            continue
        for fname, gt_c, ext_c, acc_c in field_triplets:
            acc_raw = r[acc_c]
            try:
                acc = float(acc_raw) if acc_raw not in ("", "ENRICHED KEY NOT FOUND") else None
            except ValueError:
                acc = None
            rows.append({
                "tx_id": tx_id,
                "filename": filename,
                "field": fname,
                "gt": r[gt_c],
                "extracted": r[ext_c],
                "accuracy": acc,
            })
    long_form = pd.DataFrame(rows)

    # Per-field aggregate
    if long_form.empty:
        per_field = pd.DataFrame(columns=["field", "accuracy", "n"])
    else:
        per_field = (long_form.dropna(subset=["accuracy"])
                              .groupby("field", as_index=False)
                              .agg(accuracy=("accuracy", "mean"),
                                   n=("accuracy", "count")))

    overall = (
        long_form["accuracy"].dropna().mean()
        if not long_form.empty and long_form["accuracy"].notna().any()
        else 0.0
    )

    run_ts, job_id = _parse_filename_metadata(path.name)
    label = run_ts.strftime("%Y-%m-%d") if run_ts else path.stem[:20]

    return Batch(
        label=label,
        run_ts=run_ts,
        job_id=job_id,
        source_file=path.name,
        per_field=per_field,
        long_form=long_form,
        overall_accuracy=float(overall) if pd.notna(overall) else 0.0,
    )


# ------------------------------------------------------------------ comparison

def _severity_for_delta(delta: float | None, acc_a: float, acc_b: float) -> str:
    if delta is None:
        return "n/a"
    if delta <= -0.10:
        return "red"
    if delta <= -0.03:
        return "yellow"
    if delta >= 0.03:
        return "improved"
    return "stable"


def compare(batch_a: Batch, batch_b: Batch) -> ComparisonResult:
    """Side-by-side per-field comparison of two batches."""
    a = batch_a.per_field.rename(columns={"accuracy": "acc_a", "n": "n_a"})
    b = batch_b.per_field.rename(columns={"accuracy": "acc_b", "n": "n_b"})
    side = a.merge(b, on="field", how="outer")
    side["acc_a"] = side["acc_a"].fillna(0.0)
    side["acc_b"] = side["acc_b"].fillna(0.0)
    side["n_a"] = side["n_a"].fillna(0).astype(int)
    side["n_b"] = side["n_b"].fillna(0).astype(int)
    side["delta"] = side["acc_b"] - side["acc_a"]
    side["severity"] = side.apply(
        lambda r: _severity_for_delta(r["delta"], r["acc_a"], r["acc_b"]), axis=1
    )
    # Order: red > yellow > stable > improved
    sev_order = {"red": 0, "yellow": 1, "stable": 2, "improved": 3, "n/a": 4}
    side = side.sort_values(
        by=["severity", "delta"],
        key=lambda s: s.map(sev_order) if s.name == "severity" else s,
    ).reset_index(drop=True)

    return ComparisonResult(
        batch_a=batch_a,
        batch_b=batch_b,
        side_by_side=side,
        overall_a=batch_a.overall_accuracy,
        overall_b=batch_b.overall_accuracy,
        overall_delta=batch_b.overall_accuracy - batch_a.overall_accuracy,
    )


# ------------------------------------------------------------------ culprit files

def find_culprit_files(batch_a: Batch, batch_b: Batch, field: str,
                       *, min_drop: float = 0.5) -> pd.DataFrame:
    """
    For a regressing field, return the (tx_id, filename) pairs whose accuracy
    fell from `>= 1 - min_drop` in batch A to `<= min_drop` in batch B.

    Joins on filename so the comparison is meaningful even if tx_ids are
    randomized between runs (anonymizer changes them).
    """
    a = (batch_a.long_form
         .query("field == @field").dropna(subset=["accuracy"])
         [["tx_id", "filename", "gt", "extracted", "accuracy"]])
    b = (batch_b.long_form
         .query("field == @field").dropna(subset=["accuracy"])
         [["tx_id", "filename", "gt", "extracted", "accuracy"]])

    if a.empty or b.empty:
        return pd.DataFrame()

    merged = a.merge(b, on="filename", how="inner", suffixes=("_a", "_b"))
    merged["delta"] = merged["accuracy_b"] - merged["accuracy_a"]
    drops = merged[merged["delta"] <= -min_drop].copy()
    drops = drops.sort_values("delta")
    return drops[[
        "filename", "tx_id_a", "tx_id_b",
        "gt_a", "extracted_a", "accuracy_a",
        "gt_b", "extracted_b", "accuracy_b",
        "delta",
    ]]


def find_all_drops_for_field(batch_a: Batch, batch_b: Batch, field: str,
                             *, threshold: float = -0.01) -> pd.DataFrame:
    """Looser variant — any file whose accuracy worsened on this field."""
    a = (batch_a.long_form.query("field == @field").dropna(subset=["accuracy"])
         [["tx_id", "filename", "gt", "extracted", "accuracy"]])
    b = (batch_b.long_form.query("field == @field").dropna(subset=["accuracy"])
         [["tx_id", "filename", "gt", "extracted", "accuracy"]])
    if a.empty or b.empty:
        return pd.DataFrame()
    merged = a.merge(b, on="filename", how="inner", suffixes=("_a", "_b"))
    merged["delta"] = merged["accuracy_b"] - merged["accuracy_a"]
    return merged[merged["delta"] <= threshold].sort_values("delta")[[
        "filename", "tx_id_a", "tx_id_b",
        "gt_a", "extracted_a", "accuracy_a",
        "gt_b", "extracted_b", "accuracy_b",
        "delta",
    ]]


if __name__ == "__main__":
    import sys, argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_a")
    ap.add_argument("csv_b")
    args = ap.parse_args()
    a = load_csv(args.csv_a)
    b = load_csv(args.csv_b)
    print(f"A: {a.label}  overall={a.overall_accuracy:.2%}  fields={a.n_fields}  rows={a.n_rows}")
    print(f"B: {b.label}  overall={b.overall_accuracy:.2%}  fields={b.n_fields}  rows={b.n_rows}")
    cmp = compare(a, b)
    print(f"\nOverall delta: {cmp.overall_delta:+.2%}\n")
    print("Per-field (sorted by severity):")
    print(cmp.side_by_side.to_string(index=False))

    # show culprit files for the worst regression
    worst = cmp.side_by_side.query("severity in ['red','yellow']").head(3)
    for _, w in worst.iterrows():
        print(f"\n--- culprit files for {w['field']} (Δ {w['delta']:+.2%}) ---")
        cf = find_all_drops_for_field(a, b, w["field"])
        if cf.empty:
            print("  (no per-file drops detected — field-level drop only)")
        else:
            print(cf.head(8).to_string(index=False))
