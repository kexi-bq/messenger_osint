from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from pytrends.request import TrendReq
from scipy.stats import pearsonr, spearmanr
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TABLE_DIR = ROOT / "tables"
GRAPH_DIR = ROOT / "graphs"
REPORT_DIR = ROOT / "report"
TIMELINE_PATH = ROOT / "timeline" / "events.csv"
MAX_TIMELINE_PATH = ROOT / "data" / "max_timeline.csv"
MAX_MENTIONS_PATH = ROOT / "data" / "max_block_mentions.csv"

TIMEFRAME = "2018-01-01 2026-06-30"
GEO = "RU"
QUERY = "WhatsApp"
BLOCK_QUERY = "блокировка WhatsApp"


_retry_init = Retry.__init__


def _patched_retry_init(self, *args, **kwargs):
    if "method_whitelist" in kwargs and "allowed_methods" not in kwargs:
        kwargs["allowed_methods"] = kwargs.pop("method_whitelist")
    return _retry_init(self, *args, **kwargs)


Retry.__init__ = _patched_retry_init


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_whatsapp_monthly() -> pd.DataFrame:
    pytrends = TrendReq(hl="ru-RU", tz=180, retries=3, backoff_factor=0.5)
    pytrends.build_payload([QUERY], timeframe=TIMEFRAME, geo=GEO)
    frame = pytrends.interest_over_time()
    if "isPartial" in frame.columns:
        frame = frame.drop(columns=["isPartial"])
    monthly = frame.resample("MS").mean().reset_index()
    monthly.columns = ["date", "whatsapp_interest"]
    monthly["query"] = QUERY
    monthly["source"] = "Google Trends via pytrends"
    return monthly


def normalize_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.replace("Р", "", regex=False)
        .str.replace("С", "", regex=False)
        .str.strip()
    )


def load_block_query_weekly() -> pd.DataFrame:
    mentions = pd.read_csv(MAX_MENTIONS_PATH, parse_dates=["date"])
    keyword_series = normalize_text(mentions["keyword"])
    subset = mentions[keyword_series.str.contains("WhatsApp", na=False)].copy()
    subset = subset[subset["period_type"] == "week"].copy()
    subset = subset.sort_values("date")
    subset["keyword"] = BLOCK_QUERY
    subset = subset.rename(columns={"mentions_count": "block_query_interest"})
    return subset[["date", "keyword", "block_query_interest", "source", "source_url", "collection_method", "notes"]]


def build_event_comparison(monthly: pd.DataFrame) -> pd.DataFrame:
    timeline = pd.read_csv(TIMELINE_PATH, parse_dates=["event_date"])
    reference_services = {"Instagram", "YouTube", "Discord", "VPN services", "Mobile internet", "Telegram"}
    timeline = timeline[timeline["service"].isin(reference_services)].copy()
    timeline = timeline.sort_values("event_date")

    series = monthly.set_index("date")["whatsapp_interest"].dropna()
    rows = []
    for row in timeline.itertuples(index=False):
        event_month = row.event_date.to_period("M").to_timestamp()
        before = series[(series.index >= event_month - pd.DateOffset(months=6)) & (series.index < event_month)]
        after = series[(series.index >= event_month) & (series.index < event_month + pd.DateOffset(months=6))]
        if before.empty or after.empty:
            continue

        before_mean = before.mean()
        after_mean = after.mean()
        pct_change = ((after_mean - before_mean) / before_mean * 100) if before_mean else None

        event_dummy = pd.Series(0, index=series.index, dtype=float)
        event_dummy.loc[event_month:] = 1.0
        joined = pd.concat([series.rename("value"), event_dummy.rename("event_dummy")], axis=1).dropna()

        lag_values: dict[str, float | None] = {}
        for lag in (1, 3, 6):
            lagged = event_dummy.shift(lag)
            lag_joined = pd.concat([series.rename("value"), lagged.rename("event_dummy")], axis=1).dropna()
            lag_values[f"pearson_lag_{lag}m"] = pearsonr(lag_joined["value"], lag_joined["event_dummy"]).statistic if len(lag_joined) >= 3 else None
            lag_values[f"spearman_lag_{lag}m"] = spearmanr(lag_joined["value"], lag_joined["event_dummy"]).statistic if len(lag_joined) >= 3 else None

        rows.append(
            {
                "reference_service": row.service,
                "reference_event_date": row.event_date.date().isoformat(),
                "reference_event_type": row.event_type,
                "query": QUERY,
                "before_mean_6m": before_mean,
                "after_mean_6m": after_mean,
                "pct_change_6m": pct_change,
                "pearson_event_dummy": pearsonr(joined["value"], joined["event_dummy"]).statistic if len(joined) >= 3 else None,
                "spearman_event_dummy": spearmanr(joined["value"], joined["event_dummy"]).statistic if len(joined) >= 3 else None,
                **lag_values,
                "source": "Google Trends via pytrends; WhatsApp monthly index around reference event month",
                "notes": "Reference dates come from the main restriction timeline. This is a WhatsApp search-interest layer, not a confirmed WhatsApp restriction timeline.",
            }
        )
    return pd.DataFrame(rows)


def peak_summary(monthly: pd.DataFrame, block_weekly: pd.DataFrame) -> dict[str, object]:
    month_peak = monthly.sort_values(["whatsapp_interest", "date"], ascending=[False, True]).iloc[0]
    week_peak = block_weekly.sort_values(["block_query_interest", "date"], ascending=[False, True]).iloc[0]
    return {
        "service_peak_month": month_peak["date"].date().isoformat(),
        "service_peak_value": float(month_peak["whatsapp_interest"]),
        "block_peak_week": week_peak["date"].date().isoformat(),
        "block_peak_value": float(week_peak["block_query_interest"]),
    }


def build_graphs(monthly: pd.DataFrame, block_weekly: pd.DataFrame) -> None:
    timeline = pd.read_csv(TIMELINE_PATH, parse_dates=["event_date"])
    max_timeline = pd.read_csv(MAX_TIMELINE_PATH, parse_dates=["date"])

    plt.figure(figsize=(11, 5))
    plt.plot(monthly["date"], monthly["whatsapp_interest"], color="#0f766e", linewidth=2)
    for event in timeline[timeline["service"].isin(["Instagram", "YouTube", "Discord", "VPN services", "Mobile internet"])].itertuples(index=False):
        plt.axvline(event.event_date, linestyle="--", linewidth=0.8, color="#94a3b8")
    plt.title("Google Trends: WhatsApp (RU)")
    plt.ylabel("Monthly interest index")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "google_trends_whatsapp.png", dpi=160)
    plt.close()

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(monthly["date"], monthly["whatsapp_interest"], color="#0f766e", linewidth=2, label="WhatsApp")
    ax1.set_ylabel("WhatsApp monthly index", color="#0f766e")
    ax1.tick_params(axis="y", labelcolor="#0f766e")

    ax2 = ax1.twinx()
    ax2.plot(block_weekly["date"], block_weekly["block_query_interest"], color="#b91c1c", linewidth=1.8, label="блокировка WhatsApp")
    ax2.set_ylabel("Block-query weekly index", color="#b91c1c")
    ax2.tick_params(axis="y", labelcolor="#b91c1c")

    for row in max_timeline.itertuples(index=False):
        if pd.Timestamp("2025-06-01") <= row.date <= pd.Timestamp("2025-08-31"):
            ax1.axvline(row.date, linestyle=":", linewidth=0.9, color="#64748b", alpha=0.75)

    ax1.set_title("WhatsApp search interest and the query 'блокировка WhatsApp'")
    fig.tight_layout()
    plt.savefig(GRAPH_DIR / "whatsapp_vs_block_query.png", dpi=160)
    plt.close()


def html_wrapper(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <script src="plotly.min.js"></script>
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #ffffff;
    }}
    .wrap {{
      width: 100vw;
      height: 100vh;
    }}
    .plotly-graph-div {{
      width: 100vw !important;
      height: 100vh !important;
    }}
  </style>
</head>
<body>
  <div class="wrap">{body}</div>
</body>
</html>
"""


def build_dashboards(monthly: pd.DataFrame, block_weekly: pd.DataFrame) -> None:
    plotly_path = GRAPH_DIR / "plotly.min.js"
    if not plotly_path.exists():
        plotly_path.write_text(get_plotlyjs(), encoding="utf-8")

    timeline = pd.read_csv(TIMELINE_PATH, parse_dates=["event_date"])
    max_timeline = pd.read_csv(MAX_TIMELINE_PATH, parse_dates=["date"])

    fig_single = go.Figure()
    fig_single.add_trace(
        go.Scatter(
            x=monthly["date"],
            y=monthly["whatsapp_interest"],
            mode="lines+markers",
            name="WhatsApp",
            line={"width": 3, "color": "#0f766e"},
            marker={"size": 6},
        )
    )
    for event in timeline[timeline["service"].isin(["Instagram", "YouTube", "Discord", "VPN services", "Mobile internet"])].itertuples(index=False):
        fig_single.add_vline(x=event.event_date, line_width=1, line_dash="dash", line_color="rgba(100,116,139,0.5)")
    fig_single.update_layout(
        template="plotly_white",
        title="Google Trends: WhatsApp (RU)",
        legend={"orientation": "h", "y": 1.02, "x": 0, "itemclick": "toggle", "itemdoubleclick": "toggleothers"},
        hovermode="x unified",
        margin={"l": 60, "r": 30, "t": 60, "b": 50},
    )
    fig_single.update_yaxes(title_text="Monthly interest index")
    html = fig_single.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True, "scrollZoom": True})
    (GRAPH_DIR / "google_trends_whatsapp_dashboard.html").write_text(html_wrapper("Google Trends WhatsApp", html), encoding="utf-8")

    fig_dual = go.Figure()
    fig_dual.add_trace(
        go.Scatter(
            x=monthly["date"],
            y=monthly["whatsapp_interest"],
            mode="lines+markers",
            name="WhatsApp",
            line={"width": 3, "color": "#0f766e"},
            marker={"size": 6},
            yaxis="y1",
        )
    )
    fig_dual.add_trace(
        go.Scatter(
            x=block_weekly["date"],
            y=block_weekly["block_query_interest"],
            mode="lines+markers",
            name="блокировка WhatsApp",
            line={"width": 2.5, "color": "#b91c1c"},
            marker={"size": 5},
            yaxis="y2",
        )
    )
    for row in max_timeline.itertuples(index=False):
        if pd.Timestamp("2025-06-01") <= row.date <= pd.Timestamp("2025-08-31"):
            fig_dual.add_vline(x=row.date, line_width=1, line_dash="dot", line_color="rgba(100,116,139,0.45)")
    fig_dual.update_layout(
        template="plotly_white",
        title="WhatsApp and the query 'блокировка WhatsApp'",
        legend={"orientation": "h", "y": 1.02, "x": 0, "itemclick": "toggle", "itemdoubleclick": "toggleothers"},
        hovermode="x unified",
        margin={"l": 60, "r": 60, "t": 60, "b": 50},
        yaxis={"title": "WhatsApp monthly index"},
        yaxis2={"title": "Block-query weekly index", "overlaying": "y", "side": "right"},
    )
    html_dual = fig_dual.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True, "scrollZoom": True})
    (GRAPH_DIR / "whatsapp_vs_block_query_dashboard.html").write_text(html_wrapper("WhatsApp vs block query", html_dual), encoding="utf-8")


def build_report(monthly: pd.DataFrame, block_weekly: pd.DataFrame, events: pd.DataFrame) -> str:
    peaks = peak_summary(monthly, block_weekly)
    interesting = events.loc[events["pct_change_6m"].abs().sort_values(ascending=False).index].head(3)
    bullet_lines = []
    for row in interesting.itertuples(index=False):
        bullet_lines.append(
            f"- Around `{row.reference_event_date}` (`{row.reference_service}` / `{row.reference_event_type}`), the 6-month mean Google Trends index for `WhatsApp` changes from `{row.before_mean_6m:.3f}` to `{row.after_mean_6m:.3f}` (`{row.pct_change_6m:.1f}%`)."
        )

    return "\n".join(
        [
            "# WhatsApp analysis",
            "",
            "## What this layer checks",
            "",
            "- Monthly Google Trends search-interest for `WhatsApp` in Russia.",
            "- Weekly Google Trends index for the query `блокировка WhatsApp` already collected in the MAX information-background layer.",
            "- Reference-window comparisons around major restriction dates from the main timeline.",
            "",
            "## Important limitation",
            "",
            "- The project does **not** have a confirmed WhatsApp block event in the main timeline comparable to Instagram or Discord.",
            "- Because of that, this layer is an analysis of search-interest and information background, not a direct before/after block analysis for WhatsApp itself.",
            "- The standalone `WhatsApp` series was fetched separately from the main grouped Google Trends file, so its absolute index level should not be directly compared to grouped series by level.",
            "",
            "## Main facts",
            "",
            f"- Peak month for the `WhatsApp` query in this layer: `{peaks['service_peak_month']}` with monthly index `{peaks['service_peak_value']:.1f}`.",
            f"- Peak week for the `блокировка WhatsApp` query in this layer: `{peaks['block_peak_week']}` with weekly index `{peaks['block_peak_value']:.1f}`.",
            *bullet_lines,
            "",
            "## How to read this",
            "",
            "- If the `блокировка WhatsApp` line spikes, that means search interest in that phrase increased, not that a block is proven by this dataset.",
            "- If the `WhatsApp` service query moves around restriction dates, that shows temporal coincidence in search-interest, not causality.",
            "- This layer is best used as a supplementary comparison next to the existing MAX/Telegram/service-restriction blocks.",
            "",
            "## Files",
            "",
            "- `data/whatsapp_google_trends_monthly.csv`",
            "- `tables/whatsapp_event_comparison.csv`",
            "- `graphs/google_trends_whatsapp.png`",
            "- `graphs/whatsapp_vs_block_query.png`",
            "- `graphs/google_trends_whatsapp_dashboard.html`",
            "- `graphs/whatsapp_vs_block_query_dashboard.html`",
        ]
    )


def main() -> None:
    ensure_dirs()
    monthly = fetch_whatsapp_monthly()
    monthly.to_csv(DATA_DIR / "whatsapp_google_trends_monthly.csv", index=False, encoding="utf-8-sig")

    block_weekly = load_block_query_weekly()
    block_weekly.to_csv(DATA_DIR / "whatsapp_block_query_weekly.csv", index=False, encoding="utf-8-sig")

    events = build_event_comparison(monthly)
    events.to_csv(TABLE_DIR / "whatsapp_event_comparison.csv", index=False, encoding="utf-8-sig")

    build_graphs(monthly, block_weekly)
    build_dashboards(monthly, block_weekly)

    report_text = build_report(monthly, block_weekly, events)
    (REPORT_DIR / "whatsapp_analysis.md").write_text(report_text, encoding="utf-8")


if __name__ == "__main__":
    main()
