"""
PR Diff Investigator — agentic flow that reads a candidate PR's diff and
decides whether the code changes plausibly explain a regression in a given
field.

Steps the agent runs (visible in the UI as a streaming status):
    1. Look up the PR's diff (mock JSON for demo, GitHub API in production).
    2. List the changed files and inspect each patch.
    3. Cross-reference changed paths against the regressing field's known
       extractor code paths.
    4. Ask Gemini for a structured verdict — confidence, plain-English
       explanation, key lines, recommendation.
    5. Return an InvestigationResult that the UI renders.

Falls back to a deterministic path-overlap heuristic if no GEMINI_API_KEY is
set, so the demo runs offline.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Iterable

_HERE = Path(__file__).resolve().parent
DEFAULT_DIFFS_PATH = _HERE / "mock_data" / "pr_diffs.json"


# ------------------------------------------------------------------ data classes

@dataclass
class FileDiff:
    filename: str
    status: str                # 'modified' | 'added' | 'deleted'
    additions: int
    deletions: int
    patch: str                 # unified-diff-style hunk text


@dataclass
class PRDiff:
    url: str
    number: int
    title: str
    author: str
    merged_at: str
    branch: str
    additions: int
    deletions: int
    ticket_key: str | None
    fields_likely_affected: list[str]
    files: list[FileDiff]


@dataclass
class InvestigationStep:
    label: str
    detail: str
    status: str  # 'ok' | 'warn' | 'info'


@dataclass
class InvestigationResult:
    pr_url: str
    pr: PRDiff | None
    field: str
    confidence: float          # 0..1
    verdict: str               # 'likely_cause' | 'partial' | 'unrelated' | 'unknown'
    headline: str              # one-sentence summary
    explanation: str           # 1-2 paragraph reasoning
    key_lines: list[str]       # specific file:line refs the agent flagged
    recommendation: str        # what to do next
    steps: list[InvestigationStep] = dc_field(default_factory=list)
    used_gemini: bool = False
    raw_model_output: str | None = None


# ------------------------------------------------------------------ loaders

def load_diffs(path: str | Path = DEFAULT_DIFFS_PATH) -> dict[str, PRDiff]:
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for url, d in raw.items():
        files = [
            FileDiff(
                filename=fd["filename"],
                status=fd.get("status", "modified"),
                additions=fd.get("additions", 0),
                deletions=fd.get("deletions", 0),
                patch=fd.get("patch", ""),
            )
            for fd in d.get("files", [])
        ]
        out[url] = PRDiff(
            url=url,
            number=d["number"],
            title=d["title"],
            author=d.get("author", ""),
            merged_at=d.get("merged_at", ""),
            branch=d.get("branch", ""),
            additions=d.get("additions", 0),
            deletions=d.get("deletions", 0),
            ticket_key=d.get("ticket_key"),
            fields_likely_affected=list(d.get("fields_likely_affected", [])),
            files=files,
        )
    return out


def get_pr_diff(url: str, source: str = "mock") -> PRDiff | None:
    """Look up a PR diff by URL.

    `source='mock'` reads from the bundled JSON.
    `source='github'` would call the GitHub REST API — TODO for production.
    """
    if source == "mock":
        diffs = load_diffs()
        return diffs.get(url)
    raise NotImplementedError("Wire up real GitHub API here")


# ------------------------------------------------------------------ heuristic checks

_FIELD_KEYWORDS = {
    # field name -> tokens that, if seen in changed paths or patch bodies,
    # raise our confidence the PR touches this field
    "facts.company_name": ["company_name", "company", "entity_resolver", "insured"],
    "options.broker_name": ["broker", "broker_name", "signature"],
    "options.broker_registration_number": ["broker", "registration", "reg_number"],
    "options.product": ["product", "products.md", "products.py", "coverage"],
    "options.underwriter_email": ["underwriter", "X-Original-To", "X-Forwarded-For"],
    "options.policy_inception_date": ["policy", "inception", "date", "tz", "timezone"],
    "options.declared_company_description": ["declared_company", "description", "truncate"],
    "options.declared_company_name": ["declared_company", "entity_resolver"],
    "options.document_date_time": ["document_date", "datetime"],
}


def _path_score(pr: PRDiff, field: str) -> tuple[float, list[str]]:
    """How much do the changed paths overlap with this field?"""
    keywords = _FIELD_KEYWORDS.get(field, [field.split(".")[-1]])
    keywords = [k.lower() for k in keywords]
    hits = []
    for f in pr.files:
        path_lower = f.filename.lower()
        for k in keywords:
            if k in path_lower:
                hits.append(f"{f.filename} (matches `{k}`)")
                break
    score = min(0.5 + 0.1 * len(hits), 0.9) if hits else 0.0
    return score, hits


def _patch_score(pr: PRDiff, field: str) -> tuple[float, list[str]]:
    """How much do the diff bodies mention this field's keywords?"""
    keywords = [k.lower() for k in _FIELD_KEYWORDS.get(field, [field.split(".")[-1]])]
    hits = []
    for f in pr.files:
        for k in keywords:
            if k in f.patch.lower():
                hits.append(f"`{k}` appears in {f.filename}")
                break
    score = min(0.1 * len(hits), 0.3) if hits else 0.0
    return score, hits


def _heuristic_verdict(pr: PRDiff, field: str) -> tuple[float, str, list[str]]:
    """
    Fallback when no Gemini available. Combine path overlap + patch keyword
    overlap + the PR's declared 'fields_likely_affected'.
    """
    score = 0.0
    reasons: list[str] = []

    if field in pr.fields_likely_affected:
        score += 0.4
        reasons.append(f"PR explicitly lists `{field}` as likely affected")

    p_score, p_hits = _path_score(pr, field)
    score += p_score
    reasons.extend(p_hits)

    pt_score, pt_hits = _patch_score(pr, field)
    score += pt_score
    reasons.extend(pt_hits)

    score = min(score, 1.0)
    if score >= 0.7:
        verdict = "likely_cause"
    elif score >= 0.4:
        verdict = "partial"
    elif score > 0:
        verdict = "unrelated"
    else:
        verdict = "unknown"
    return score, verdict, reasons


# ------------------------------------------------------------------ Gemini call

_SYSTEM = """You are a senior code reviewer investigating whether a specific
pull request caused a regression in a specific extracted field. You receive
the PR's diff (file list + unified-diff hunks) and the regression's context
(field name, observed accuracy drop, sample failing files).

Reply with ONLY valid JSON in this exact shape:
{
  "confidence": 0.0,
  "verdict": "likely_cause" | "partial" | "unrelated" | "unknown",
  "headline": "<one-sentence summary>",
  "explanation": "<1-2 paragraphs of reasoning, citing specific lines/files>",
  "key_lines": ["filename:line description", ...],
  "recommendation": "<concrete next step — revert / fix / verify>"
}

Be direct. If the diff plausibly causes the regression, say so with high
confidence (>= 0.75). If the diff touches the same area but isn't obviously
causal, say "partial" with 0.4–0.7. If the diff is unrelated, say so honestly.
Cite specific file:line refs in `key_lines` so the reviewer can jump straight
to the suspicious code.
"""


def _build_user_prompt(pr: PRDiff, field: str, regression_context: dict) -> str:
    files_block = []
    for f in pr.files:
        files_block.append(
            f"### {f.filename}  ({f.status}, +{f.additions}/-{f.deletions})\n"
            f"```diff\n{f.patch}\n```"
        )
    files_md = "\n\n".join(files_block)

    return (
        f"# Regression context\n"
        f"```json\n{json.dumps(regression_context, indent=2, default=str)}\n```\n\n"
        f"# Field that regressed\n"
        f"`{field}`\n\n"
        f"# PR under investigation\n"
        f"#{pr.number} — {pr.title}  (author: {pr.author})\n"
        f"merged_at: {pr.merged_at}\n"
        f"branch: {pr.branch}\n"
        f"ticket: {pr.ticket_key or '(none)'}\n\n"
        f"# Files changed\n{files_md}\n\n"
        f"Return ONLY the JSON described in the system instructions."
    )


def _call_gemini(prompt_user: str) -> tuple[str | None, str | None]:
    """Returns (text, error)."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None, "no GEMINI_API_KEY"
    try:
        import google.generativeai as genai
    except ImportError:
        return None, "google-generativeai not installed"
    genai.configure(api_key=api_key)
    model_candidates = [
        os.getenv("GEMINI_MODEL"),
        "gemini-2.5-flash",
        "gemini-flash-latest",
        "gemini-2.5-pro",
        "gemini-1.5-flash",
    ]
    last_err: Exception | None = None
    for name in model_candidates:
        if not name:
            continue
        try:
            m = genai.GenerativeModel(model_name=name, system_instruction=_SYSTEM)
            resp = m.generate_content(prompt_user)
            text = (resp.text or "").strip()
            if text.startswith("```"):
                # strip code fences
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
            if text:
                return text, None
        except Exception as e:
            last_err = e
            if "404" in str(e) or "not found" in str(e).lower():
                continue
            break
    return None, str(last_err) if last_err else "unknown"


# ------------------------------------------------------------------ orchestration

def investigate(
    pr_url: str,
    field: str,
    regression_context: dict | None = None,
    *,
    on_step=None,                 # optional callback(InvestigationStep) for live UI
) -> InvestigationResult:
    """
    Run the agent loop and return a result. `on_step` lets the caller stream
    progress to the UI — Streamlit's st.status() is a perfect target.
    """
    regression_context = regression_context or {}
    steps: list[InvestigationStep] = []

    def _step(label: str, detail: str, status: str = "ok") -> None:
        s = InvestigationStep(label=label, detail=detail, status=status)
        steps.append(s)
        if on_step:
            on_step(s)

    # Step 1 — fetch the diff
    _step("Fetching PR diff", f"Looking up {pr_url}…")
    pr = get_pr_diff(pr_url, source="mock")
    if pr is None:
        _step("Diff lookup failed", "PR not found in mock dataset.", "warn")
        return InvestigationResult(
            pr_url=pr_url, pr=None, field=field, confidence=0.0,
            verdict="unknown",
            headline="No diff available for this PR",
            explanation=(
                "This PR isn't in the local mock diff dataset, and the live "
                "GitHub fetcher hasn't been configured yet."
            ),
            key_lines=[],
            recommendation="Wire `pr_investigator.get_pr_diff(source='github')` "
                          "to a real GitHub token to investigate live PRs.",
            steps=steps,
        )

    _step(
        "Diff loaded",
        f"PR #{pr.number} by {pr.author} — {len(pr.files)} files changed "
        f"(+{pr.additions}/-{pr.deletions}).",
    )

    # Step 2 — list changed files + path overlap
    p_score, p_hits = _path_score(pr, field)
    if p_hits:
        _step(
            "Path overlap detected",
            f"{len(p_hits)} of {len(pr.files)} changed files match `{field}` keywords:\n  - "
            + "\n  - ".join(p_hits),
        )
    else:
        _step(
            "No path overlap",
            f"None of the {len(pr.files)} changed files reference `{field}` keywords.",
            status="warn",
        )

    # Step 3 — Gemini verdict (or heuristic fallback)
    _step("Asking Gemini for a verdict", "Sending diff + regression context…", status="info")
    raw, err = _call_gemini(_build_user_prompt(pr, field, regression_context))

    if raw:
        try:
            parsed = json.loads(raw)
            confidence = float(parsed.get("confidence", 0))
            verdict = parsed.get("verdict", "unknown")
            headline = parsed.get("headline", "").strip()
            explanation = parsed.get("explanation", "").strip()
            key_lines = list(parsed.get("key_lines", []))
            recommendation = parsed.get("recommendation", "").strip()
            _step("Gemini verdict received",
                  f"{verdict} · confidence {confidence:.0%}")
            return InvestigationResult(
                pr_url=pr_url, pr=pr, field=field,
                confidence=confidence,
                verdict=verdict, headline=headline,
                explanation=explanation, key_lines=key_lines,
                recommendation=recommendation,
                steps=steps, used_gemini=True, raw_model_output=raw,
            )
        except (ValueError, KeyError) as e:
            _step("Gemini reply unparseable",
                  f"falling back to heuristic ({e})", status="warn")
    else:
        _step("Gemini unavailable",
              f"falling back to heuristic ({err})", status="warn")

    # Step 4 — heuristic fallback
    score, verdict, reasons = _heuristic_verdict(pr, field)
    headline = (
        f"Heuristic match: {verdict.replace('_', ' ')} ({score:.0%}). "
        f"PR touches {len(pr.files)} files."
    )
    explanation = (
        f"Without Gemini, ranking is from path/keyword overlap. "
        f"Signals found: {'; '.join(reasons) if reasons else 'none'}."
    )
    recommendation = (
        f"Open PR #{pr.number} and review the diff against `{field}`. "
        "Set GEMINI_API_KEY for an AI-written code review next time."
    )
    key_lines = [r for r in reasons if ":" in r or "/" in r][:5]

    _step("Heuristic verdict", f"{verdict} · {score:.0%}")
    return InvestigationResult(
        pr_url=pr_url, pr=pr, field=field,
        confidence=score, verdict=verdict, headline=headline,
        explanation=explanation, key_lines=key_lines,
        recommendation=recommendation,
        steps=steps, used_gemini=False, raw_model_output=None,
    )


# ------------------------------------------------------------------ smoke test

if __name__ == "__main__":
    res = investigate(
        "https://github.com/example-co/extractors/pull/4538",
        "options.product",
        regression_context={
            "field": "options.product",
            "batch_a_accuracy": 0.40,
            "batch_b_accuracy": 0.25,
            "delta_pp": -15.0,
            "n_culprit_files": 4,
            "culprit_files": ["submission_001.eml", "submission_010.eml"],
        },
    )
    print(f"verdict: {res.verdict}  conf: {res.confidence:.0%}")
    print(f"headline: {res.headline}")
    print(f"explanation: {res.explanation[:200]}")
    print(f"key_lines: {res.key_lines}")
    print(f"recommendation: {res.recommendation}")
    print("steps:")
    for s in res.steps:
        print(f"  [{s.status}] {s.label}: {s.detail[:100]}")
