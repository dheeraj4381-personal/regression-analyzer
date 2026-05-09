# Regression RCA — daily extraction-quality dashboard with an AI investigator

> Hackathon submission · *Give Yourself a Promotion* · May 2026
> Built by Dheeraj Srivathsav (Bold Penguin) — automating the regression triage I do every morning.

This dashboard reads two regression-batch CSVs (yesterday vs today, or last week vs this week), surfaces every field whose extraction accuracy regressed, traces each regression back to specific files, links those regressions to **Jira tickets that hit Beta in the same time window**, and runs an **AI agent over the suspect PR's actual diff** to write a code-review verdict.

It replaces the manual workflow:

> "Accuracy on `options.product` dropped this morning. Open Jira, filter by tenant + sprint + 'In Beta', read the 9 tickets that landed, open the most likely PR, read the diff, write a Slack message tagging the engineer." — *5–10 hours of my week*

Replaced by:

> Drop two CSVs. Read the headline card. Click 🤖 Investigate. Done. — *under a minute*

## What the demo shows

1. **Overall accuracy A vs B**, with a delta in percentage points.
2. **Per-field accuracy side-by-side**, sorted by severity (red ≤ −10pp, yellow ≤ −3pp, green ≥ +3pp, stable in between).
3. **Math reconciliation** — when the visible-regressions sum disagrees with overall, the dashboard explains why (small "stable" movements compounding).
4. **Tickets in the Beta window** — every Jira ticket that transitioned to *In Beta* between batch A and batch B, scoped to the selected client.
5. **Drill-down** — for a regressed field, the specific filenames whose accuracy dropped, with `Ground truth` vs `Extracted (previous)` vs `Extracted (current)` side-by-side.
6. **Suspect tickets per field**, ranked by relevance (path overlap, keyword match, explicit field listing).
7. **🤖 Agent investigator** — given a suspect ticket, the agent fetches the PR's diff, identifies changed files, asks Gemini whether the diff plausibly explains the regression, and renders a verdict + the inline diff in `+/-` syntax.
8. **Gemini executive summary** at the top — names the top suspect for each regression in 4–6 sentences.

## Architecture in one diagram

```
   CSV (batch A) ──┐
                   ├─► compare.py ─► side-by-side + drill-down
   CSV (batch B) ──┘                       │
                                            ▼
                   ┌───────────────► fake_data.py / anonymize.py
                   │                       (PII scrub for demos)
                   │
   Jira tickets ──►│  jira_fetcher.py ───► tickets-in-beta-window
                   │  + per-field ranker
                   │
                   ▼
              streamlit_app.py  ────►  pr_investigator.py (agent)
                                        │
                                        ▼
                                  Gemini API (with offline fallback)
```

Every external dependency has a **mock + production swap point** so the demo runs offline:

| Dependency | Mock source | Production swap |
|---|---|---|
| Jira tickets | `mock_data/jira_tickets.json` | `jira_fetcher.load_tickets` → Jira REST API |
| GitHub PR diffs | `mock_data/pr_diffs.json` | `pr_investigator.get_pr_diff(source="github")` |
| Gemini AI | falls back to deterministic heuristics | `GEMINI_API_KEY` env var |

## Setup

```bash
git clone <this repo>
cd <this repo>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Optional: set `GEMINI_API_KEY` for AI summaries and agent code reviews. Without it, every panel still renders using deterministic fallbacks.

## Files

| File | Purpose |
|---|---|
| `streamlit_app.py` | Dashboard UI — hero card, per-field comparison, drill-down, agent investigation panel |
| `compare.py` | CSV → long form, side-by-side comparison, culprit-file finder (pure logic, no UI) |
| `jira_fetcher.py` | Loads mock Jira tickets, filters by date window + tenant, ranks by relevance |
| `pr_investigator.py` | Agent loop: fetches PR diff, cross-references with regression context, asks Gemini for a verdict |
| `gemini_summary.py` | Wraps Google Gemini API with model-fallback chain + offline rule-based fallback |
| `anonymize.py` | Scrubs PII from raw CSVs while keeping accuracy values intact |
| `fake_data.py` | Curated pools of company names, brokers, addresses, products — indexed by hash for stable demos |
| `mock_data/jira_tickets.json` | 20 demo Jira tickets across 3 clients with full status histories |
| `mock_data/pr_diffs.json` | Realistic PR diffs that explain each ticket's regression |
| `sample_csvs/` | Two anonymized demo batches (2026-05-07 and 2026-05-09) |

## Demo walkthrough (90 seconds)

1. **Open the app, pick "Client A" + the two sample CSVs.**
   - Hero strip: "Batch A 43.59% → Batch B 42.81%, Δ −0.78pp, 0 critical / 3 yellow"
2. **Read the hero card** — *"Headline issue · options.product dropped 30% → 25%, top suspect DA-35395, 100% match"*.
3. **AI summary** below the hero — Gemini names DA-35395 as the cause and points to a specific file.
4. **Math reconciliation** explains why overall is barely down despite three visible regressions (29 stable fields shifted up by tiny amounts, sum compensates).
5. **Tickets-in-Beta panel** — 9 Client A tickets in the 05-07..05-09 window, each with priority, status, In-Beta timestamp, fields touched.
6. **Bar chart** of field movements, severity-coloured.
7. **Drill-down on `options.product`** — 4 specific files dropped from 100% to 0%; for each, GT shows the original list, Extracted-A matches GT, Extracted-B is a different list.
8. **Click 🤖 Investigate on DA-35395** — agent runs visibly:
   - "Fetching PR diff..."
   - "Path overlap detected — 2/2 changed files match `options.product` keywords"
   - "Asking Gemini for a verdict..."
   - "Verdict: likely cause · 92%"
9. **Inline diff renders** in red/green — judges read the actual prompt change from "extract ALL products" to "extract top 2".
10. **Recommendation**: *"Roll back PR #4538. The prompt change is too aggressive for this client's product breadth."*

## Privacy / data handling

The bundled sample CSVs are **anonymized synthetic data**. Real Bold Penguin regression CSVs are scrubbed by `anonymize.py` before any commit:

- `tx_id` → `tx_001`, `tx_002`, …
- `Filename` → `submission_001.eml`, `submission_002.eml`, …
- Field values → drawn from curated fake pools (real-sounding company / broker / address / product names) indexed by the original's hash, so two runs of the same anonymizer always produce the same fakes.
- For 100%-accurate rows, GT and extracted values are forced to share the same fake (matches Bold Penguin's overlap-based scoring).

`.gitignore` blocks any file matching `*Chubb*` / `*chubb*` / `raw_*` from being committed by accident.

## Why this scores well on the hackathon rubric

- **Real-world impact (50%)** — replaces 5–10 hours/week of manual regression triage. The headline card answers "what's broken" in 5 seconds; the agent answers "why" in 30. Both were previously hours of human work.
- **Automation depth (25%)** — the agent runs a multi-step loop (fetch → analyze → reason → render) with visible streaming progress. The pipeline is also fully unattended once wired to a CSV watcher and Slack webhook.
- **Demo believability (25%)** — input is a real daily artifact format, output is a Slack-ready RCA. Every external service has a mock + production swap point; nothing is fake-it-till-you-make-it.

## Roadmap

- **Real GitHub fetcher** (10 lines): swap `pr_investigator.get_pr_diff(source='mock')` for a thin wrapper around GitHub's REST API.
- **Real Jira fetcher** (~30 lines): same shape, against Atlassian Cloud's `/rest/api/3/search` with a JQL filter for status-history transitions.
- **Slack notifier**: when a red regression is detected, post the headline card to `#regression-alerts` tagging the suspect PR's author.
- **Log correlator agent**: when no PR matches, query production logs for new error patterns in the regression window.
- **Auto-test generator**: when a regression closes, generate a unit test pinning the GT/extracted behaviour for the failing tx_ids so the regression can't slip back silently.

## License

MIT — see [LICENSE](LICENSE).
