"""
Jira ticket fetcher — designed for the demo to read mock JSON, with a clean
swap point for a real Jira REST API call later.

The key concept is the "In Beta window": tickets whose status transitioned to
"In Beta" between batch_a date and batch_b date are the candidates that could
have caused a regression visible in batch B.

Public API:
    load_tickets(path)              -> list[Ticket]
    tickets_in_beta_window(t, a, b) -> filtered list
    rank_for_field(t, tenant, fld)  -> ranked list with relevance scores
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field as dc_field
from datetime import datetime
from pathlib import Path
from typing import Iterable

_HERE = Path(__file__).resolve().parent
DEFAULT_TICKETS_PATH = _HERE / "mock_data" / "jira_tickets.json"


@dataclass
class Ticket:
    key: str
    title: str
    description: str
    priority: str
    status: str
    assignee: str
    tenants: list[str]
    fields: list[str]
    story_points: int | None
    sprint: str | None
    pr_url: str | None
    status_history: list[dict]   # [{status, transitioned_at:datetime}]

    def transition_to(self, status: str) -> datetime | None:
        for h in self.status_history:
            if h["status"] == status:
                return h["transitioned_at"]
        return None

    @property
    def in_beta_at(self) -> datetime | None:
        return self.transition_to("In Beta")


# ------------------------------------------------------------------ load

def load_tickets(path: str | Path = DEFAULT_TICKETS_PATH) -> list[Ticket]:
    with open(path) as f:
        raw = json.load(f)
    out = []
    for r in raw:
        history = []
        for h in r.get("status_history", []):
            history.append({
                "status": h["status"],
                "transitioned_at": datetime.fromisoformat(h["transitioned_at"]),
            })
        out.append(Ticket(
            key=r["key"],
            title=r["title"],
            description=r.get("description", ""),
            priority=r.get("priority", ""),
            status=r.get("status", ""),
            assignee=r.get("assignee", ""),
            tenants=list(r.get("tenants", [])),
            fields=list(r.get("fields", [])),
            story_points=r.get("story_points"),
            sprint=r.get("sprint"),
            pr_url=r.get("pr_url"),
            status_history=history,
        ))
    return out


# ------------------------------------------------------------------ filtering

def tickets_in_beta_window(
    tickets: Iterable[Ticket],
    window_start: datetime,
    window_end: datetime,
    *,
    tenant: str | None = None,
    pad_hours: int = 12,
) -> list[Ticket]:
    """
    Tickets that transitioned to 'In Beta' inside [start - pad, end + pad].

    pad_hours acknowledges that a ticket merged shortly before window_start can
    still be the cause of a regression observed in window_end (the deploy
    cadence isn't tied to batch_a's exact moment).
    """
    from datetime import timedelta
    pad = timedelta(hours=pad_hours)
    out = []
    for t in tickets:
        ts = t.in_beta_at
        if ts is None:
            continue
        if not (window_start - pad <= ts <= window_end + pad):
            continue
        if tenant and tenant not in t.tenants:
            continue
        out.append(t)
    out.sort(key=lambda t: t.in_beta_at or datetime.min)
    return out


def all_tickets_for_tenant(tickets: Iterable[Ticket], tenant: str) -> list[Ticket]:
    return [t for t in tickets if not tenant or tenant in t.tenants]


# ------------------------------------------------------------------ ranking

def _field_match_score(ticket: Ticket, target_field: str) -> tuple[float, list[str]]:
    """
    How likely is this ticket the cause of a regression on `target_field`?

    Heuristic:
      +0.60  the ticket explicitly lists target_field in its `fields`
      +0.25  the field name appears in the ticket title
      +0.15  the field name appears in the description
      +0.05  prefix match on a sibling field (e.g. options.broker_* / options.broker_name)
    """
    score = 0.0
    reasons: list[str] = []
    target_lower = target_field.lower()
    last_segment = target_field.split(".")[-1].lower()

    if any(target_field == f for f in ticket.fields):
        score += 0.60
        reasons.append(f"ticket lists `{target_field}` as an affected field")
    elif any(f.startswith(target_field.split(".")[0]) for f in ticket.fields):
        score += 0.05
        reasons.append("ticket touches a sibling field in same namespace")

    title_lower = ticket.title.lower()
    if target_lower in title_lower or last_segment in title_lower:
        score += 0.25
        reasons.append("field name appears in ticket title")

    desc_lower = ticket.description.lower()
    if target_lower in desc_lower or last_segment in desc_lower:
        score += 0.15
        reasons.append("field name appears in description")

    return min(score, 1.0), reasons


def rank_for_field(
    tickets: Iterable[Ticket],
    tenant: str | None,
    target_field: str,
    *,
    require_in_beta: bool = False,
    top_n: int = 5,
) -> list[dict]:
    """
    Rank tickets by likelihood of causing a regression on `target_field` for
    `tenant`. Returns dicts with the original ticket fields plus `score` and
    `reasons`.
    """
    out = []
    for t in tickets:
        if tenant and tenant not in t.tenants:
            continue
        if require_in_beta and t.in_beta_at is None:
            continue
        s, reasons = _field_match_score(t, target_field)
        if s == 0.0:
            continue
        out.append({
            "key": t.key,
            "title": t.title,
            "priority": t.priority,
            "status": t.status,
            "assignee": t.assignee,
            "pr_url": t.pr_url,
            "in_beta_at": t.in_beta_at.isoformat() if t.in_beta_at else None,
            "tenants": t.tenants,
            "fields": t.fields,
            "score": round(s, 3),
            "reasons": reasons,
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    return out[:top_n]


# ------------------------------------------------------------------ smoke test

if __name__ == "__main__":
    from datetime import datetime as dt
    tix = load_tickets()
    print(f"loaded {len(tix)} tickets")

    win = tickets_in_beta_window(
        tix, dt(2026, 5, 7), dt(2026, 5, 9), tenant="Client A",
    )
    print(f"\nIn Beta window 2026-05-07..09 for Client A: {len(win)} tickets")
    for t in win:
        print(f"  {t.key}  {t.priority:7s}  {t.in_beta_at}  {t.title[:80]}")

    print("\nSuspects for `options.broker_name`:")
    for r in rank_for_field(tix, "Client A", "options.broker_name"):
        print(f"  {r['key']}  score={r['score']:.2f}  {r['title'][:60]}")
        for x in r["reasons"]:
            print(f"     - {x}")
