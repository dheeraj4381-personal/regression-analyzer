"""
Anonymize a Bold Penguin regression CSV for demo / public sharing.

Keeps the schema and accuracy values intact. Replaces:
  - tx_id              -> tx_001, tx_002, ...
  - Filename           -> submission_001.eml, submission_002.eml, ...
  - SubLink URL        -> https://example.com/source/<id>
  - GT / extracted     -> "[REDACTED]" if value is non-empty and looks like content
  - Header / sheet date in filename remains (it's a date label, not PII)

Stable hashing: values are mapped via SHA1 -> short id, so the SAME input
always produces the SAME anonymized output. Run two batches through the
anonymizer and a value that differs in the originals will differ in the
output too — letting the drill-down view show meaningful diffs.

Usage:
    python anonymize.py input.csv output.csv [--client "Client A"]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path


# Values that are not PII and should pass through:
PASSTHROUGH = {
    "", "GT KEY NOT FOUND", "ENRICHED KEY NOT FOUND", "NO DATA",
    "GTPARENT", "BETA", "PROD", "Y", "N",
    "Submission", "Primary", "Excess", "English", "GBP", "USD",
}
PASSTHROUGH_LOWER = {v.lower() for v in PASSTHROUGH}

# Numeric-ish values (premiums, percentages, codes) and dates pass through
NUMERIC_RE = re.compile(r"^[\$\£\€]?[\d,\.\s\-:]+%?$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
SHORT_CODE_RE = re.compile(r"^[A-Z0-9]{1,5}$")  # GB, US, GBP, etc.


def _is_safe_value(v: str) -> bool:
    """Return True if value is safe to keep (non-PII)."""
    if v is None:
        return True
    s = str(v).strip()
    if not s:
        return True
    if s in PASSTHROUGH or s.lower() in PASSTHROUGH_LOWER:
        return True
    if NUMERIC_RE.match(s):
        return True
    if DATE_RE.match(s):
        return True
    if SHORT_CODE_RE.match(s):
        return True
    # Lists like "['Cyber', 'Liability']" — keep structure, redact items
    return False


_WS_RE = re.compile(r"\s+")
_LIST_ITEM_RE = re.compile(r"['\"]([^'\"]+)['\"]")


def _normalize_for_hash(value: str) -> str:
    """Match Bold Penguin's accuracy scorer: case-insensitive, whitespace-collapsed,
    and ORDER-INVARIANT for lists.

    Why order-invariance matters: the scorer treats `['A', 'B']` and `['B', 'A']`
    as equivalent (same items, different order = same content for accuracy).
    Without sorting items pre-hash, the anonymizer assigns them different fakes,
    so a 100%-accurate row in the demo shows mismatched-looking placeholders.

    Also handles plain string fields: `"5 HERTFORD STREET LIMITED"` and
    `"5 Hertford Street Limited"` collapse to the same hash via casefold + ws.
    """
    if value is None:
        return ""
    s = str(value).strip()

    # List-shaped values: parse out quoted items, sort them, rejoin.
    if s.startswith("[") and s.endswith("]"):
        items = _LIST_ITEM_RE.findall(s)
        if items:
            normed_items = sorted(_WS_RE.sub(" ", i.strip().casefold()) for i in items)
            return "[" + ",".join(normed_items) + "]"

    s = s.casefold()
    s = _WS_RE.sub(" ", s)
    return s


def _stable_id(value: str, length: int = 4) -> str:
    """Short stable hash of a value — same input always returns the same id.

    Normalizes (casefold + whitespace) before hashing so values that the BP
    scorer treats as equal collapse to the same anonymized token. Cross-batch
    drill-downs then look right: if accuracy is 1.0, GT and extracted match.
    """
    norm = _normalize_for_hash(value)
    h = hashlib.sha1(norm.encode("utf-8")).hexdigest()
    n = int(h[: length * 2], 16)
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    out = ""
    for _ in range(length):
        n, rem = divmod(n, len(chars))
        out = chars[rem] + out
    return out


def _redact(value: str, field_name: str) -> str:
    """Redact a value while keeping its general shape recognizable.

    The output is stable per-input AND realistic-looking — values come from
    curated pools (companies, brokers, cities, etc.) indexed by hash so the
    judges see plausible content rather than '[VAL #ABC]' tokens.
    """
    if _is_safe_value(value):
        return value
    s = str(value).strip()

    # Lazy-import the fake-data pools so the anonymizer stays self-contained
    # if someone strips this dependency.
    from fake_data import (
        fake_company, fake_broker, fake_address, fake_city, fake_postal_code,
        fake_country, fake_currency, fake_email, fake_quote_number,
        fake_naics_code, fake_product_list, fake_company_list, fake_description,
    )

    field_lower = field_name.lower()

    # Field-aware mapping — matters because each field has its own value space.
    if "company_name" in field_lower:
        if "declared_company_name" in field_lower:
            return fake_company_list(s) if s.startswith("[") else fake_company(s)
        return fake_company(s)
    if "broker_name" in field_lower:
        return fake_broker(s)
    if "underwriter" in field_lower:
        return fake_email(s)
    if "broker_registration_number" in field_lower:
        return fake_quote_number(s)
    if "duns" in field_lower:
        # DUNS-like 9-digit identifier
        return fake_naics_code(s)[:9].zfill(9)
    if "naics" in field_lower:
        if s.startswith("["):
            return "[]"
        return fake_naics_code(s)
    if "address" in field_lower:
        return fake_address(s)
    if "city" in field_lower:
        return fake_city(s)
    if "postal_code" in field_lower:
        return fake_postal_code(s)
    if "country" in field_lower:
        return fake_country(s)
    if "currency" in field_lower:
        return fake_currency(s)
    if "field_office" in field_lower:
        return fake_city(s)  # office locations look like cities
    if "description" in field_lower:
        return fake_description(s)
    if "product" in field_lower or "programme_type" in field_lower:
        if s.startswith("[") or s.startswith("'") or "," in s:
            return fake_product_list(s)
        # bare value — pick from product pool too
        return fake_product_list(s).strip("[]'")

    # Email-like fallback
    if "@" in s and "." in s and len(s) < 100:
        return fake_email(s)

    # Lists / dicts — fall back to a generic but realistic-looking list
    if s.startswith("["):
        if s == "[]":
            return s
        return fake_product_list(s)
    if s.startswith("{"):
        return "{}"

    # Last resort: realistic-looking placeholder. Prefer company name since
    # most named-entity fields land here.
    return fake_company(s)


def anonymize_csv(input_path: Path, output_path: Path, client: str = "Client A") -> None:
    with open(input_path, newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        raise ValueError("Empty CSV")

    header = rows[0]

    # Find columns we touch specially
    try:
        tx_col = header.index("tx_id")
    except ValueError:
        tx_col = -1
    try:
        file_col = header.index("Filename")
    except ValueError:
        file_col = -1
    try:
        sublink_col = header.index("SubLink URL")
    except ValueError:
        sublink_col = -1

    # Identify "value" cols: those that are NOT 'GT ...', 'Accuracy ...', 'Confidence ...'
    # but are also not the meta cols. These are the "extracted value" cols whose header
    # is bare like 'facts.company_name'. GT carries the actual ground truth content.
    value_col_indices = []
    for i, h in enumerate(header):
        if h.startswith("GT "):
            value_col_indices.append((i, h[3:]))
        elif h.startswith("Accuracy "):
            continue
        elif h.startswith("Confidence "):
            continue
        elif h in ("tx_id", "Filename", "Environment", "SubLink URL", "Errors", "Data Index"):
            continue
        else:
            # bare extracted value col
            value_col_indices.append((i, h))

    # Build per-field triplets so we can mirror GT into extracted when accuracy=1.0.
    # The scorer treats partial-overlap lists as 100% match, but our hasher would
    # produce different fakes — so for 1.0-accurate rows we copy the redacted GT
    # into the extracted column to keep the demo coherent.
    field_triplets: list[tuple[str, int, int, int]] = []  # (field, gt_col, ext_col, acc_col)
    for i, h in enumerate(header):
        if h.startswith("GT "):
            fname = h[3:]
            try:
                ext_idx = header.index(fname)
                acc_idx = header.index(f"Accuracy {fname}")
                field_triplets.append((fname, i, ext_idx, acc_idx))
            except ValueError:
                continue

    out_rows = [header[:]]  # keep header
    if len(rows) > 1:
        # Row 1 in original is the Data Dictionary ID schema row — keep as-is, no PII
        out_rows.append(rows[1])

    # Build a tx_id mapping so the same tx_id maps to the same redacted id across runs
    tx_map: dict[str, str] = {}

    counter = 0
    for r in rows[2:]:
        counter += 1
        new_row = list(r)

        # tx_id
        if tx_col >= 0 and tx_col < len(new_row):
            orig_tx = new_row[tx_col]
            if orig_tx not in tx_map:
                tx_map[orig_tx] = f"tx_{counter:03d}"
            new_row[tx_col] = tx_map[orig_tx]

        # Filename: keep extension, anonymize body. Same filename across runs -> same id.
        if file_col >= 0 and file_col < len(new_row):
            orig = new_row[file_col]
            ext = ".eml" if ".eml" in orig else ".msg" if ".msg" in orig else ".pdf" if ".pdf" in orig else ""
            new_row[file_col] = f"submission_{counter:03d}{ext}"

        # SubLink URL
        if sublink_col >= 0 and sublink_col < len(new_row):
            new_row[sublink_col] = f"https://example.com/source/tx_{counter:03d}"

        # Each (GT / extracted-value) cell — redact PII while preserving accuracy data
        for ci, field_name in value_col_indices:
            if ci >= len(new_row):
                continue
            new_row[ci] = _redact(new_row[ci], field_name)

        # For 1.0-accurate rows, force GT and extracted to share the same fake.
        # This handles list fields where the scorer's overlap rule rates two
        # different-looking lists as a perfect match.
        for fname, gt_idx, ext_idx, acc_idx in field_triplets:
            if max(gt_idx, ext_idx, acc_idx) >= len(new_row):
                continue
            try:
                acc = float(new_row[acc_idx])
            except (ValueError, TypeError):
                continue
            if acc >= 0.999:
                gt_v = new_row[gt_idx]
                if gt_v and not _is_safe_value(gt_v):
                    new_row[ext_idx] = gt_v

        out_rows.append(new_row)

    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerows(out_rows)

    print(f"  wrote {output_path.name}: {len(out_rows)-2} data rows ({client})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--client", default="Client A")
    args = ap.parse_args()
    anonymize_csv(Path(args.input), Path(args.output), client=args.client)


if __name__ == "__main__":
    main()
