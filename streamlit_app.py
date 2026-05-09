"""
Two-CSV regression comparison dashboard with Jira ticket linkage.

Visual hierarchy:
  1. Sidebar — pick client + batches.
  2. Hero metric strip — overall A, overall B, delta, critical/warning count.
  3. Headline-issue card — the worst regression, top suspect ticket, action.
  4. AI summary (Gemini, optional).
  5. Math reconciliation (collapsible) — explains overall vs per-field math.
  6. Regression chart — horizontal bars, severity-coloured.
  7. Tickets in beta window — table.
  8. Drill-down — pick field → per-file diff + ranked suspect tickets.
  9. Full per-field table — collapsed by default.

Run:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import streamlit as st

# Plotly is optional — we use it for the prettier horizontal bar chart, but
# fall back to Streamlit's native bar chart if it isn't installed.
try:
    import plotly.graph_objects as go
    HAVE_PLOTLY = True
except ImportError:
    go = None
    HAVE_PLOTLY = False

from compare import (
    Batch,
    compare,
    find_all_drops_for_field,
    load_csv,
)
from gemini_summary import summarize_comparison
from jira_fetcher import (
    load_tickets,
    rank_for_field,
    tickets_in_beta_window,
)
from pr_investigator import (
    InvestigationStep,
    investigate as run_pr_investigation,
)


st.set_page_config(
    page_title="Regression Comparison",
    page_icon="📊",
    layout="wide",
)


# ------------------------------------------------------------------ visual constants

SAMPLES_DIR = Path(__file__).resolve().parent / "sample_csvs"

SEV_COLOR = {
    "red": "#dc2626",       # tailwind red-600
    "yellow": "#f59e0b",    # tailwind amber-500
    "improved": "#10b981",  # tailwind emerald-500
    "stable": "#94a3b8",    # tailwind slate-400
}
SEV_ICON = {"red": "🔴", "yellow": "🟡", "improved": "🟢", "stable": "⚪"}
SEV_LABEL = {
    "red": "Critical",
    "yellow": "Warning",
    "improved": "Improved",
    "stable": "Stable",
}
PRIORITY_COLOR = {
    "Highest": "#dc2626",
    "High": "#ea580c",
    "Medium": "#f59e0b",
    "Low": "#0284c7",
}
STATUS_COLOR = {
    "In Beta": "#10b981",
    "Ready for Prod": "#10b981",
    "Ready to Verify": "#f59e0b",
    "In Progress": "#f59e0b",
    "Selected for Development": "#94a3b8",
    "Backlog": "#94a3b8",
}


CUSTOM_CSS = """
<style>
  /* Make Streamlit metric labels easier to scan */
  div[data-testid="stMetricLabel"] {
      font-weight: 500;
      letter-spacing: 0.02em;
      color: rgba(0,0,0,0.62);
  }
  div[data-testid="stMetricValue"] {
      font-size: 2.0rem !important;
      font-weight: 700 !important;
  }
  div[data-testid="stMetricDelta"] {
      font-weight: 500;
  }

  /* Card-like containers with severity accents */
  .rs-card {
      border: 1px solid #e5e7eb;
      border-radius: 14px;
      padding: 18px 20px;
      background: linear-gradient(180deg, #fafbfc 0%, #ffffff 100%);
      margin-bottom: 14px;
  }
  .rs-card.red    { border-left: 6px solid #dc2626; background: linear-gradient(180deg, #fff5f5 0%, #fff 60%); }
  .rs-card.yellow { border-left: 6px solid #f59e0b; background: linear-gradient(180deg, #fffaeb 0%, #fff 60%); }
  .rs-card.green  { border-left: 6px solid #10b981; background: linear-gradient(180deg, #f0fdf4 0%, #fff 60%); }
  .rs-card .rs-eyebrow { color: #6b7280; font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 600; }
  .rs-card .rs-title   { color: #111827; font-size: 1.25rem; font-weight: 700; margin: 4px 0 10px 0; }
  .rs-card .rs-subline { color: #374151; font-size: 0.95rem; }

  /* Pill / badge */
  .rs-pill {
      display: inline-block;
      padding: 2px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.02em;
      vertical-align: middle;
  }

  /* Suspect ticket card */
  .rs-ticket {
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      padding: 10px 14px;
      margin-bottom: 8px;
      background: #ffffff;
  }
  .rs-ticket .rs-key { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }
  .rs-ticket .rs-score { float: right; font-weight: 700; }
  .rs-ticket .rs-reasons { color: #6b7280; font-size: 0.82rem; margin-top: 6px; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers

def _pill(text: str, color: str) -> str:
    return (
        f'<span class="rs-pill" style="background:{color}20;color:{color};">'
        f'{text}</span>'
    )


def _format_pct(v: float | None) -> str:
    return f"{v*100:.2f}%" if v is not None and pd.notna(v) else "—"


def _priority_color(p: str) -> str:
    return PRIORITY_COLOR.get(p, "#94a3b8")


def _status_color(s: str) -> str:
    return STATUS_COLOR.get(s, "#94a3b8")


@st.cache_data(show_spinner=False)
def _load_uploaded(file_bytes: bytes, filename: str) -> Batch:
    tmp = SAMPLES_DIR / f".upload_{filename}"
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        f.write(file_bytes)
    try:
        return load_csv(tmp)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


@st.cache_data(show_spinner=False)
def _all_tickets():
    return load_tickets()


def _render_investigation(result) -> None:
    """Render an InvestigationResult inline in the suspect ticket card."""
    verdict_color = {
        "likely_cause": SEV_COLOR["red"],
        "partial":      SEV_COLOR["yellow"],
        "unrelated":    SEV_COLOR["stable"],
        "unknown":      SEV_COLOR["stable"],
    }.get(result.verdict, SEV_COLOR["stable"])
    verdict_label = result.verdict.replace("_", " ")
    badge_text = f"{verdict_label} · {result.confidence:.0%}"
    engine = "Gemini" if result.used_gemini else "heuristic"

    # Verdict header row
    st.markdown(
        f"<div style='margin:8px 0;'>"
        f"<span class='rs-pill' style='background:{verdict_color}20;color:{verdict_color};'>"
        f"🤖 Agent verdict — {badge_text}"
        f"</span>"
        f"&nbsp;<span style='color:#9ca3af;font-size:0.78rem;'>via {engine}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if result.headline:
        st.markdown(f"**{result.headline}**")
    if result.explanation:
        st.markdown(result.explanation)

    if result.key_lines:
        with st.container(border=True):
            st.caption("🎯 Key code locations the agent flagged")
            for kl in result.key_lines:
                st.markdown(f"- `{kl}`")

    if result.recommendation:
        st.success(f"**Next action:** {result.recommendation}")

    # Diff preview — the core "judges can see what changed" payoff
    if result.pr and result.pr.files:
        with st.expander(
            f"📄 PR diff — {len(result.pr.files)} file"
            f"{'s' if len(result.pr.files) != 1 else ''} changed "
            f"(+{result.pr.additions} / -{result.pr.deletions})",
            expanded=True,
        ):
            for fd in result.pr.files:
                st.markdown(
                    f"**`{fd.filename}`**  &nbsp; "
                    f"<span style='color:#6b7280;font-size:0.82rem;'>"
                    f"{fd.status} · +{fd.additions} / -{fd.deletions}</span>",
                    unsafe_allow_html=True,
                )
                # Render unified-diff block as a code block — Streamlit
                # syntax-highlights `diff` cleanly.
                st.code(fd.patch, language="diff")


# ------------------------------------------------------------------ header

st.title("📊 Regression Comparison")
st.caption(
    "Compare two regression-batch CSVs from the daily extraction pipeline. "
    "Side-by-side accuracy, drill-down to the files driving each drop, and "
    "tickets that hit Beta in the same window — ranked by likely cause."
)


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.header("1. Client / Tenant")
    all_tickets = _all_tickets()
    client_options = sorted({t for tk in all_tickets for t in tk.tenants})
    if not client_options:
        client_options = ["Client A"]
    client = st.selectbox(
        "Pick the client whose batch you're analyzing",
        client_options,
        index=0,
    )

    st.markdown("---")
    st.header("2. Pick batches")
    mode = st.radio("Source", ["Use sample CSVs", "Upload my own"], index=0)

    batch_a: Batch | None = None
    batch_b: Batch | None = None

    if mode == "Use sample CSVs":
        sample_files = sorted(SAMPLES_DIR.glob("*.csv"))
        if len(sample_files) < 2:
            st.warning(f"Need at least 2 CSVs in {SAMPLES_DIR}.")
        else:
            options = {f.name: f for f in sample_files}
            sel_a = st.selectbox("Batch A (older)", list(options.keys()), index=0)
            sel_b = st.selectbox("Batch B (newer)", list(options.keys()),
                                 index=min(1, len(options) - 1))
            batch_a = load_csv(options[sel_a])
            batch_b = load_csv(options[sel_b])
    else:
        up_a = st.file_uploader("Batch A (older)", type="csv", key="up_a")
        up_b = st.file_uploader("Batch B (newer)", type="csv", key="up_b")
        if up_a is not None:
            batch_a = _load_uploaded(up_a.getvalue(), up_a.name)
        if up_b is not None:
            batch_b = _load_uploaded(up_b.getvalue(), up_b.name)

    st.markdown("---")
    st.header("3. Options")
    show_gemini = st.checkbox("Generate AI summary (Gemini)", value=True)
    show_all_window = st.checkbox(
        "Show all tickets in beta window (not just suspects)",
        value=True,
    )

if batch_a is None or batch_b is None:
    st.info("Pick or upload two CSVs in the sidebar to begin.")
    st.stop()


# ------------------------------------------------------------------ headline metrics

result = compare(batch_a, batch_b)

c1, c2, c3, c4 = st.columns(4)
delta_pp = result.overall_delta * 100
c1.metric(
    f"Batch A · {batch_a.label}",
    _format_pct(result.overall_a),
    f"{batch_a.n_rows} files · {batch_a.n_fields} fields",
)
c2.metric(
    f"Batch B · {batch_b.label}",
    _format_pct(result.overall_b),
    f"{batch_b.n_rows} files · {batch_b.n_fields} fields",
)
c3.metric(
    "Δ overall accuracy",
    f"{delta_pp:+.2f} pp",
    delta_color="inverse" if delta_pp < 0 else "normal",
)
red_n = int((result.side_by_side["severity"] == "red").sum())
yellow_n = int((result.side_by_side["severity"] == "yellow").sum())
imp_n = int((result.side_by_side["severity"] == "improved").sum())
c4.metric(
    "Field health",
    f"{red_n} 🔴  ·  {yellow_n} 🟡  ·  {imp_n} 🟢",
    f"{len(result.side_by_side)} fields total",
)


# ------------------------------------------------------------------ headline-issue hero card

side = result.side_by_side
regressed_df = side[side["severity"].isin(["red", "yellow"])]

window_start = batch_a.run_ts
window_end = batch_b.run_ts
in_beta_tix = (
    tickets_in_beta_window(all_tickets, window_start, window_end, tenant=client)
    if window_start and window_end else []
)

# Pre-compute per-field suspects so we can use them in the hero AND elsewhere
suspects_by_field: dict[str, list[dict]] = {}
for f in regressed_df["field"]:
    sl = rank_for_field(in_beta_tix, client, f, top_n=5)
    if sl:
        suspects_by_field[f] = sl

# Pick the worst regression as the "headline issue"
hero_html = ""
if not regressed_df.empty:
    worst = regressed_df.iloc[0]
    field = worst["field"]
    sev = worst["severity"]
    accent = "red" if sev == "red" else "yellow"
    delta_label = f"{worst['delta']*100:+.2f} pp"
    suspects = suspects_by_field.get(field, [])
    top = suspects[0] if suspects else None

    # Build the body
    headline = (
        f"<span class='rs-eyebrow'>Headline issue · {SEV_LABEL[sev]}</span>"
        f"<div class='rs-title'>{SEV_ICON[sev]} <code>{field}</code> "
        f"dropped {worst['acc_a']*100:.2f}% → {worst['acc_b']*100:.2f}% "
        f"<span class='rs-pill' style='background:{SEV_COLOR[sev]}20;color:{SEV_COLOR[sev]};'>{delta_label}</span></div>"
    )
    if top:
        top_key = top["key"]
        top_title = top["title"]
        top_score = top["score"]
        top_pr_label = (
            top.get("pr_url", "").rsplit("/", 1)[-1]
            if top.get("pr_url") else None
        )
        score_pill_color = SEV_COLOR["red"] if top_score >= 0.6 else SEV_COLOR["yellow"]
        score_pill = _pill(f"{top_score:.0%} match", score_pill_color)
        suspect_html = (
            f"<div class='rs-subline'>"
            f"Most likely cause: "
            f"<b>{top_key}</b> &mdash; {top_title}"
            f" &nbsp; {score_pill}"
        )
        if top_pr_label:
            suspect_html += f" · <code style='font-size:0.78rem;'>PR #{top_pr_label}</code>"
        suspect_html += (
            f"<br/><span style='color:#6b7280;font-size:0.85rem;'>"
            f"Action: scroll down to the drill-down for "
            f"<code>{field}</code>, then click "
            f"<b>🤖 Investigate</b> on {top_key} to see the diff and agent verdict."
            f"</span>"
        )
        suspect_html += "</div>"
    else:
        suspect_html = (
            "<div class='rs-subline' style='color:#6b7280;'>"
            "No matching tickets in the Beta window — this could be infra/model "
            "rather than code. Check Datadog & LLM provider status first."
            "</div>"
        )
    hero_html = f"<div class='rs-card {accent}'>{headline}{suspect_html}</div>"
else:
    hero_html = (
        "<div class='rs-card green'>"
        "<span class='rs-eyebrow'>All clear</span>"
        "<div class='rs-title'>🟢 No field-level regressions detected</div>"
        f"<div class='rs-subline'>Both batches scored {_format_pct(result.overall_a)} → {_format_pct(result.overall_b)}.</div>"
        "</div>"
    )

st.markdown(hero_html, unsafe_allow_html=True)


# ------------------------------------------------------------------ AI summary

if show_gemini:
    with st.spinner("Asking Gemini for an executive summary…"):
        culprits: dict[str, list[str]] = {}
        for f in regressed_df["field"]:
            df = find_all_drops_for_field(batch_a, batch_b, f)
            if not df.empty:
                culprits[f] = df["filename"].tolist()
        summary = summarize_comparison(
            result,
            culprits_by_field=culprits,
            suspect_tickets_by_field={k: v[:3] for k, v in suspects_by_field.items()},
        )
    with st.container(border=True):
        st.markdown("##### 🤖 AI summary")
        st.markdown(summary)


# ------------------------------------------------------------------ math reconciliation

visible_regress_sum = side[side["severity"].isin(["red", "yellow"])]["delta"].sum()
visible_improve_sum = side[side["severity"] == "improved"]["delta"].sum()
stable_sum = side[side["severity"] == "stable"]["delta"].sum()
n_fields = len(side)
mean_delta_pp = (side["delta"].mean() * 100) if n_fields else 0
n_silent_up = int(((side["severity"] == "stable") & (side["delta"] > 0)).sum())
n_silent_down = int(((side["severity"] == "stable") & (side["delta"] < 0)).sum())

mismatch = (
    (red_n + yellow_n > 0)
    and (abs(result.overall_delta) * 100 < abs(visible_regress_sum / max(red_n + yellow_n, 1) * 100))
)
with st.expander(
    f"🧮 Math reconciliation — overall is {delta_pp:+.2f}pp, "
    f"visible regressions sum to {visible_regress_sum*100:+.2f}pp"
    + (" — click to see why they don't match" if mismatch else ""),
    expanded=mismatch,
):
    rec_a, rec_b, rec_c = st.columns(3)
    rec_a.metric(
        "🔴🟡 Visible regressions",
        f"{visible_regress_sum*100:+.2f} pp total",
        f"{red_n + yellow_n} fields",
    )
    rec_b.metric(
        "⚪ Stable bucket",
        f"{stable_sum*100:+.2f} pp total",
        f"{n_silent_up} ↑ silent · {n_silent_down} ↓ silent",
    )
    rec_c.metric(
        "🟢 Visible improvements",
        f"{visible_improve_sum*100:+.2f} pp total",
        f"{imp_n} fields",
    )
    st.caption(
        f"Overall accuracy ≈ mean of every field's delta = "
        f"({visible_regress_sum*100:+.2f} regressions + "
        f"{stable_sum*100:+.2f} stable + "
        f"{visible_improve_sum*100:+.2f} improvements) ÷ {n_fields} fields = "
        f"**{mean_delta_pp:+.2f} pp**. "
        "'Stable' means each field moved by less than ±3pp — small enough not "
        "to flag, but the sum across many fields can flip the overall direction."
    )

    silent = side[(side["severity"] == "stable") & (side["delta"].abs() > 0.001)].copy()
    if not silent.empty:
        silent["Δ pp"] = (silent["delta"] * 100).round(2)
        st.markdown("**Top silent movers** — fields that shifted under the radar:")
        cols_sm = st.columns(2)
        cols_sm[0].markdown("_↓ small drops_")
        cols_sm[0].dataframe(
            silent.nsmallest(5, "Δ pp")[["field", "Δ pp"]]
                  .rename(columns={"field": "Field"}),
            hide_index=True,
            use_container_width=True,
            column_config={"Δ pp": st.column_config.NumberColumn(format="%+.2f")},
        )
        cols_sm[1].markdown("_↑ small lifts_")
        cols_sm[1].dataframe(
            silent.nlargest(5, "Δ pp")[["field", "Δ pp"]]
                  .rename(columns={"field": "Field"}),
            hide_index=True,
            use_container_width=True,
            column_config={"Δ pp": st.column_config.NumberColumn(format="%+.2f")},
        )


# ------------------------------------------------------------------ regression bar chart

st.markdown("---")
st.markdown("### Field movements")

interesting = side[side["severity"].isin(["red", "yellow", "improved"])].copy()
if interesting.empty:
    st.info("No field moved by more than 3pp in either direction.")
else:
    interesting["delta_pp"] = interesting["delta"] * 100
    interesting = interesting.sort_values("delta_pp")  # most negative first
    interesting["color"] = interesting["severity"].map(SEV_COLOR)

    if HAVE_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=interesting["delta_pp"],
            y=interesting["field"],
            orientation="h",
            marker_color=interesting["color"],
            text=[f"{v:+.2f} pp" for v in interesting["delta_pp"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Δ %{x:+.2f} pp<br>"
                "<extra></extra>"
            ),
        ))
        fig.update_layout(
            height=max(80 + 32 * len(interesting), 200),
            margin=dict(l=10, r=20, t=10, b=10),
            xaxis_title="Δ percentage points (Batch B − Batch A)",
            yaxis=dict(automargin=True),
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
        )
        fig.add_vline(x=0, line_width=1, line_color="#cbd5e1")
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Fallback: Streamlit's native bar chart (no per-bar coloring).
        st.caption(
            "Showing native bar chart — `pip install plotly` for the prettier "
            "color-coded version."
        )
        chart_df = interesting.set_index("field")[["delta_pp"]].rename(
            columns={"delta_pp": "Δ pp"}
        )
        st.bar_chart(chart_df, horizontal=True, height=max(200, 32 * len(chart_df)))


# ------------------------------------------------------------------ tickets in window

st.markdown("---")
hdr_col1, hdr_col2 = st.columns([3, 1])
hdr_col1.markdown(
    f"### 🎫 Tickets that hit Beta between {batch_a.label} and {batch_b.label}"
)
hdr_col2.metric(f"In window for {client}", len(in_beta_tix))

if not in_beta_tix:
    st.info(
        f"No {client} tickets transitioned to In Beta in this window. "
        "Possible non-deploy causes: rate limits, model outage, infra changes."
    )
elif show_all_window:
    PRIORITY_EMOJI = {"Highest": "🔥", "High": "🔴", "Medium": "🟡", "Low": "🔵"}
    STATUS_EMOJI = {
        "In Beta": "🟢",
        "Ready for Prod": "🟢",
        "Ready to Verify": "🟡",
        "In Progress": "🟡",
        "Selected for Development": "⚪",
        "Backlog": "⚪",
    }
    rows = [{
        "Priority": f"{PRIORITY_EMOJI.get(t.priority, '⚪')} {t.priority}",
        "Key": t.key,
        "Title": t.title,
        "Status": f"{STATUS_EMOJI.get(t.status, '⚪')} {t.status}",
        "In Beta at": t.in_beta_at.strftime("%Y-%m-%d %H:%M") if t.in_beta_at else "",
        "Assignee": t.assignee,
        "Fields touched": ", ".join(t.fields),
    } for t in in_beta_tix]
    df_tix = pd.DataFrame(rows)
    st.dataframe(
        df_tix,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Priority": st.column_config.TextColumn(width="small"),
            "Key": st.column_config.TextColumn(width="small"),
            "Title": st.column_config.TextColumn(width="large"),
            "Status": st.column_config.TextColumn(width="medium"),
            "Fields touched": st.column_config.TextColumn(width="medium"),
        },
    )


# ------------------------------------------------------------------ drill-down

st.markdown("---")
st.markdown("### 🔍 Drill-down — which files drove the drop, and which ticket likely caused it?")

if regressed_df.empty:
    st.success("No regressed fields. ✨")
else:
    field = st.selectbox(
        "Pick a regressed field",
        regressed_df["field"].tolist(),
        index=0,
    )
    drops = find_all_drops_for_field(batch_a, batch_b, field)
    field_row = side[side["field"] == field].iloc[0]

    cd1, cd2, cd3 = st.columns([2, 2, 2])
    cd1.metric(
        f"Field accuracy — {field}",
        f"{field_row['acc_a']*100:.2f}% → {field_row['acc_b']*100:.2f}%",
        f"{field_row['delta']*100:+.2f} pp",
        delta_color="inverse" if field_row['delta'] < 0 else "normal",
    )
    cd2.metric("Files compared (joined on filename)",
               f"{batch_a.n_rows} ∩ {batch_b.n_rows}")
    cd3.metric("Files that worsened on this field", f"{len(drops)}")

    # ---- per-file table ----
    if drops.empty:
        st.info(
            "No per-file drops detected — the field-level mean shifted but "
            "individual filenames don't show big swings."
        )
    else:
        view = drops.copy()
        view["A %"] = (view["accuracy_a"] * 100).round(0).astype(int)
        view["B %"] = (view["accuracy_b"] * 100).round(0).astype(int)
        view["Δ pp"] = (view["delta"] * 100).round(0).astype(int)
        view["Ground truth"] = view.apply(
            lambda r: r["gt_b"] if (r["gt_b"] and str(r["gt_b"]).strip()
                                    not in ("", "GT KEY NOT FOUND")) else r["gt_a"],
            axis=1,
        )
        rendered = view[[
            "filename", "A %", "B %", "Δ pp",
            "Ground truth", "extracted_a", "extracted_b",
        ]].rename(columns={
            "filename": "File",
            "extracted_a": f"Extracted — previous ({batch_a.label})",
            "extracted_b": f"Extracted — current ({batch_b.label})",
        })
        st.dataframe(
            rendered,
            use_container_width=True,
            hide_index=True,
            column_config={
                "File": st.column_config.TextColumn(width="medium"),
                "A %": st.column_config.NumberColumn(width="small", format="%d%%"),
                "B %": st.column_config.NumberColumn(width="small", format="%d%%"),
                "Δ pp": st.column_config.NumberColumn(width="small", format="%+d"),
                "Ground truth": st.column_config.TextColumn(width="large"),
                f"Extracted — previous ({batch_a.label})":
                    st.column_config.TextColumn(width="large"),
                f"Extracted — current ({batch_b.label})":
                    st.column_config.TextColumn(width="large"),
            },
        )

    # ---- suspect ticket cards with agent investigation ----
    st.markdown("##### 🎯 Suspect tickets (ranked)")
    suspects = suspects_by_field.get(field, [])
    if not suspects:
        st.info(
            f"No tickets in this beta window touched `{field}` for {client}. "
            "The drop may be from infra / model changes rather than code."
        )
    else:
        # Persist investigation results across reruns so clicking "investigate"
        # for one ticket doesn't blow away another's output.
        if "investigations" not in st.session_state:
            st.session_state["investigations"] = {}

        # Regression context passed to the agent (Gemini sees this)
        regression_ctx = {
            "field": field,
            "batch_a_label": batch_a.label,
            "batch_b_label": batch_b.label,
            "batch_a_accuracy": round(float(field_row["acc_a"]), 4),
            "batch_b_accuracy": round(float(field_row["acc_b"]), 4),
            "delta_pp": round(float(field_row["delta"] * 100), 2),
            "n_culprit_files": int(len(drops)) if not drops.empty else 0,
            "culprit_files_sample": (
                drops["filename"].head(5).tolist() if not drops.empty else []
            ),
            "client": client,
        }

        for s in suspects:
            score = s["score"]
            score_color = (
                SEV_COLOR["red"] if score >= 0.6
                else SEV_COLOR["yellow"] if score >= 0.3
                else SEV_COLOR["stable"]
            )
            pri_color = _priority_color(s["priority"])
            stat_color = _status_color(s["status"])
            reasons = ""
            if s.get("reasons"):
                reasons = (
                    "<div class='rs-reasons'>"
                    + "  ·  ".join(s["reasons"])
                    + "</div>"
                )
            in_beta = s.get("in_beta_at", "")[:16] if s.get("in_beta_at") else "—"
            pr_label = (
                s["pr_url"].rsplit("/", 1)[-1]
                if s.get("pr_url") else None
            )
            pr_html = (
                f"&nbsp;·&nbsp; PR <code>#{pr_label}</code>"
                if pr_label else "&nbsp;·&nbsp; <em>no PR</em>"
            )
            html = f"""
            <div class='rs-ticket'>
              <span class='rs-score' style='color:{score_color};'>{score:.0%} match</span>
              <span class='rs-key'>{s['key']}</span>
              &nbsp; {_pill(s['priority'], pri_color)}
              &nbsp; {_pill(s['status'], stat_color)}
              <div style='margin-top:4px;'>{s['title']}</div>
              <div style='margin-top:6px;color:#374151;font-size:0.86rem;'>
                Assignee: {s['assignee']} &nbsp;·&nbsp; In Beta: {in_beta}
                {pr_html}
              </div>
              {reasons}
            </div>
            """
            st.markdown(html, unsafe_allow_html=True)

            inv_key = f"{field}::{s['key']}"
            cols_btn = st.columns([1, 4])
            run_clicked = cols_btn[0].button(
                "🤖 Investigate",
                key=f"inv_btn_{inv_key}",
                help=("Agent fetches the PR diff, cross-references against the "
                      "regression context, and returns a code-review verdict."),
                disabled=not s.get("pr_url"),
            )
            if not s.get("pr_url"):
                cols_btn[1].caption("No PR linked to this ticket — can't run the agent on it.")

            if run_clicked:
                # Run the agent with a streaming status panel
                pr_short = (
                    s["pr_url"].rsplit("/", 1)[-1] if s.get("pr_url") else "?"
                )
                with st.status(
                    f"Agent investigating {s['key']} → PR #{pr_short}",
                    expanded=True,
                ) as status:
                    streamed_steps: list[InvestigationStep] = []

                    def _on_step(step: InvestigationStep):
                        streamed_steps.append(step)
                        emoji = {"ok": "✅", "warn": "⚠️", "info": "🔎"}.get(step.status, "•")
                        st.write(f"{emoji}  **{step.label}** — {step.detail}")
                        time.sleep(0.25)  # slight pacing so judges see steps land

                    result = run_pr_investigation(
                        s["pr_url"], field,
                        regression_context=regression_ctx,
                        on_step=_on_step,
                    )
                    status.update(
                        label=(
                            f"Agent verdict: {result.verdict.replace('_', ' ')} "
                            f"({result.confidence:.0%})"
                            + (" · via Gemini" if result.used_gemini else " · heuristic fallback")
                        ),
                        state=("complete" if result.verdict == "likely_cause"
                              else "error" if result.verdict == "unrelated"
                              else "running"),
                        expanded=False,
                    )
                st.session_state["investigations"][inv_key] = result

            # Render the latest investigation result for this ticket, if any
            result = st.session_state["investigations"].get(inv_key)
            if result:
                _render_investigation(result)


# ------------------------------------------------------------------ full per-field table

st.markdown("---")
with st.expander(
    f"📋 Full per-field table — all {len(side)} fields, sorted by severity",
    expanded=True,   # show by default; user can collapse if they want focus
):
    rows_df = side.copy()
    rows_df["sev"] = rows_df["severity"].map(lambda s: SEV_ICON.get(s, "⚪"))
    rows_df["acc_a_pct"] = rows_df["acc_a"] * 100
    rows_df["acc_b_pct"] = rows_df["acc_b"] * 100
    rows_df["delta_pp"] = rows_df["delta"] * 100

    st.dataframe(
        rows_df[["sev", "field", "acc_a_pct", "acc_b_pct", "delta_pp",
                 "n_a", "n_b", "severity"]]
            .rename(columns={
                "sev": " ",
                "field": "Field",
                "acc_a_pct": f"Batch A ({batch_a.label}) %",
                "acc_b_pct": f"Batch B ({batch_b.label}) %",
                "delta_pp": "Δ pp",
                "n_a": "n A",
                "n_b": "n B",
                "severity": "Severity",
            }),
        use_container_width=True,
        hide_index=True,
        # Tall enough to show all rows without internal scroll for a 30-50-field
        # CSV (set explicit height per-row; Streamlit sometimes truncates auto-height)
        height=60 + len(rows_df) * 36,
        column_config={
            f"Batch A ({batch_a.label}) %": st.column_config.NumberColumn(format="%.2f"),
            f"Batch B ({batch_b.label}) %": st.column_config.NumberColumn(format="%.2f"),
            "Δ pp": st.column_config.NumberColumn(format="%+.2f"),
        },
    )


st.markdown("---")
st.caption(
    "Tickets sourced from the mock dataset (`mock_data/jira_tickets.json`). "
    "Swap `jira_fetcher.load_tickets` for a real Jira REST client to go live."
)
