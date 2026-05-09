"""
Gemini API wrapper — produces a short plain-English summary of the comparison.

Usage:
    export GEMINI_API_KEY=...
    summary = summarize_comparison(comparison_result)

Falls back to a deterministic rule-based summary if no API key is set, so the
demo still works offline.
"""
from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compare import ComparisonResult


# If GEMINI_MODEL env var is set, use it. Otherwise we try this list in order
# until one works — Google rotates which models are open to new keys, and old
# names (gemini-2.0-flash) get deprecated.
_DEFAULT_MODEL_FALLBACKS = [
    "gemini-2.5-flash",
    "gemini-flash-latest",
    "gemini-2.5-pro",
    "gemini-1.5-flash",
]
GEMINI_MODEL = os.getenv("GEMINI_MODEL")  # explicit override; None = use fallbacks


SYSTEM_INSTRUCTION = """You are a data quality analyst summarizing a regression
comparison between two LLM-extraction batches for an InsureTech pipeline.

You receive:
  1. overall accuracy for each batch
  2. per-field accuracy side-by-side
  3. the specific files that drove each field-level drop
  4. (optional) suspect tickets that transitioned to "In Beta" between the two
     batch dates, ranked by relevance to the regressed field

Write 4-6 sentences total. Cover, in order:
- Headline: did overall accuracy hold, drop, or improve?
- The worst 1-2 field regressions (by name) and how many files drove each.
- For each regressed field where suspect tickets exist, name the highest-scored
  ticket key (e.g. "DA-26192") and why it's a likely cause. Be honest about
  uncertainty; if no tickets match, say the cause may be infra/model rather
  than code.
- End with a single concrete next step (which ticket or PR to look at first).

Be brief. No bullet points. No emojis. No preamble.
"""


def _build_payload(
    result: "ComparisonResult",
    culprits_by_field: dict,
    suspect_tickets_by_field: dict | None = None,
) -> str:
    suspect_tickets_by_field = suspect_tickets_by_field or {}
    side = result.side_by_side
    regressed = side[side["severity"].isin(["red", "yellow"])]
    payload = {
        "batch_a_label": result.batch_a.label,
        "batch_b_label": result.batch_b.label,
        "overall_accuracy_a": round(result.overall_a, 4),
        "overall_accuracy_b": round(result.overall_b, 4),
        "overall_delta": round(result.overall_delta, 4),
        "n_files_a": result.batch_a.n_rows,
        "n_files_b": result.batch_b.n_rows,
        "regressions": [
            {
                "field": r["field"],
                "acc_a": round(float(r["acc_a"]), 4),
                "acc_b": round(float(r["acc_b"]), 4),
                "delta": round(float(r["delta"]), 4),
                "severity": r["severity"],
                "n_culprit_files": len(culprits_by_field.get(r["field"], [])),
                "culprit_files_sample": [
                    f for f in culprits_by_field.get(r["field"], [])[:3]
                ],
                "suspect_tickets": [
                    {
                        "key": s["key"],
                        "title": s["title"],
                        "score": s["score"],
                        "priority": s.get("priority"),
                        "status": s.get("status"),
                        "in_beta_at": s.get("in_beta_at"),
                        "pr_url": s.get("pr_url"),
                        "reasons": s.get("reasons", []),
                    }
                    for s in suspect_tickets_by_field.get(r["field"], [])[:3]
                ],
            }
            for _, r in regressed.iterrows()
        ],
    }
    return json.dumps(payload, indent=2, default=str)


def _fallback_summary(
    result: "ComparisonResult",
    culprits_by_field: dict,
    suspect_tickets_by_field: dict | None = None,
) -> str:
    suspect_tickets_by_field = suspect_tickets_by_field or {}
    side = result.side_by_side
    regressed = side[side["severity"].isin(["red", "yellow"])]
    lines = []
    direction = ("dropped" if result.overall_delta < -0.005
                 else "improved" if result.overall_delta > 0.005
                 else "held steady")
    lines.append(
        f"Overall accuracy {direction} from {result.overall_a:.1%} on "
        f"{result.batch_a.label} to {result.overall_b:.1%} on "
        f"{result.batch_b.label} ({result.overall_delta:+.2%})."
    )
    if not regressed.empty:
        worst = regressed.iloc[0]
        n_files = len(culprits_by_field.get(worst["field"], []))
        lines.append(
            f"The worst regression is {worst['field']} "
            f"({worst['acc_a']:.0%} → {worst['acc_b']:.0%}, "
            f"{worst['delta']:+.0%}), driven by {n_files} specific file(s)."
        )
        # Name the top suspect ticket if there is one
        worst_suspects = suspect_tickets_by_field.get(worst["field"], [])
        if worst_suspects:
            top = worst_suspects[0]
            lines.append(
                f"Most likely cause: ticket {top['key']} "
                f"(\"{top['title']}\") — {top['score']:.0%} match. "
                f"Open it first."
            )
        else:
            lines.append(
                "No code tickets in this beta window touch that field — "
                "may be infra/model-driven."
            )
        if len(regressed) > 1:
            second = regressed.iloc[1]
            lines.append(
                f"{second['field']} also slipped ({second['delta']:+.0%})."
            )
    else:
        lines.append("No field-level regressions detected — accuracy is stable.")
    lines.append("(Set GEMINI_API_KEY for an AI-written summary.)")
    return " ".join(lines)


def summarize_comparison(
    result: "ComparisonResult",
    culprits_by_field: dict | None = None,
    suspect_tickets_by_field: dict | None = None,
) -> str:
    """Return a short narrative summary of the comparison.

    `culprits_by_field` maps field -> list of filenames that regressed.
    `suspect_tickets_by_field` maps field -> ranked list of ticket dicts.
    """
    culprits_by_field = culprits_by_field or {}
    suspect_tickets_by_field = suspect_tickets_by_field or {}
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return _fallback_summary(result, culprits_by_field, suspect_tickets_by_field)

    try:
        import google.generativeai as genai
    except ImportError:
        return (_fallback_summary(result, culprits_by_field, suspect_tickets_by_field)
                + "\n\n[install google-generativeai to enable Gemini]")

    genai.configure(api_key=api_key)
    payload = _build_payload(result, culprits_by_field, suspect_tickets_by_field)

    # Try the explicit override first, otherwise walk the fallback list. We
    # keep going on 404 / NotFound so deprecated model names just slide off.
    model_candidates = [GEMINI_MODEL] if GEMINI_MODEL else _DEFAULT_MODEL_FALLBACKS

    last_error: Exception | None = None
    for name in model_candidates:
        if not name:
            continue
        try:
            model = genai.GenerativeModel(
                model_name=name,
                system_instruction=SYSTEM_INSTRUCTION,
            )
            resp = model.generate_content(payload)
            text = (resp.text or "").strip()
            if text:
                return text
            last_error = RuntimeError(f"empty response from {name}")
        except Exception as e:
            msg = str(e)
            last_error = e
            # 404 / not-available errors → try next model in the list
            if "404" in msg or "not found" in msg.lower() or "no longer available" in msg.lower():
                continue
            # any other error → bail out and surface it
            break

    return (_fallback_summary(result, culprits_by_field, suspect_tickets_by_field)
            + (f"\n\n[Gemini call failed: {last_error}]" if last_error else ""))
