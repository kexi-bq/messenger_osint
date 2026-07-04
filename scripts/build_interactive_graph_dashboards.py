from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "tables"
TIMELINE_DIR = ROOT / "timeline"
GRAPHS_DIR = ROOT / "graphs"


@dataclass
class ChartPage:
    slug: str
    title: str
    category: str
    path: Path


PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": True,
}

PALETTE = [
    "#0f766e",
    "#1d4ed8",
    "#dc2626",
    "#ea580c",
    "#7c3aed",
    "#0891b2",
    "#16a34a",
    "#be123c",
    "#6d28d9",
    "#475569",
]


def slugify(value: str) -> str:
    value = str(value)
    custom = {
        "VK Видео": "vk_video",
        "VK Р’РёРґРµРѕ": "vk_video",
        "MAX": "max",
    }
    if value in custom:
        return custom[value]
    value = value.strip().lower()
    value = value.replace("ё", "e")
    value = re.sub(r"[^a-zA-Z0-9а-яА-Я]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "chart"


def ensure_dirs() -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)


def figure_template() -> dict:
    return {
        "template": "plotly_white",
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#ffffff",
        "font": {"family": "Arial, sans-serif", "size": 14, "color": "#0f172a"},
        "margin": {"l": 56, "r": 24, "t": 28, "b": 48},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(255,255,255,0.88)",
            "bordercolor": "rgba(148,163,184,0.35)",
            "borderwidth": 1,
        },
        "hovermode": "x unified",
    }


def format_fig(fig: go.Figure, y_title: str | None = None, x_title: str | None = None) -> go.Figure:
    fig.update_layout(**figure_template())
    if y_title:
        fig.update_yaxes(title_text=y_title, gridcolor="rgba(148,163,184,0.2)")
    else:
        fig.update_yaxes(gridcolor="rgba(148,163,184,0.2)")
    if x_title:
        fig.update_xaxes(title_text=x_title)
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.15)")
    return fig


def html_shell(title: str, inner_html: str) -> str:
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
      background: #ffffff;
      height: 100%;
      overflow: hidden;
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
  <div class="wrap">{inner_html}</div>
</body>
</html>
"""


def save_page(fig: go.Figure, slug: str, title: str, category: str, pages: list[ChartPage]) -> None:
    path = GRAPHS_DIR / f"{slug}.html"
    inner = fig.to_html(full_html=False, include_plotlyjs=False, config=PLOT_CONFIG)
    path.write_text(html_shell(title, inner), encoding="utf-8")
    pages.append(ChartPage(slug=slug, title=title, category=category, path=path))


def add_event_traces(fig: go.Figure, events: pd.DataFrame, y_max: float, name: str = "Events") -> None:
    if events.empty or not np.isfinite(y_max) or y_max <= 0:
        return
    x_values: list[object] = []
    y_values: list[float | None] = []
    hover_text: list[str | None] = []
    for row in events.itertuples(index=False):
        x_values.extend([row.event_date, row.event_date, None])
        y_values.extend([0, y_max, None])
        label = f"{row.service}: {row.event_type}"
        hover_text.extend([label, label, None])
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            name=name,
            line={"color": "rgba(100,116,139,0.6)", "width": 1, "dash": "dash"},
            hovertemplate="%{text}<extra></extra>",
            text=hover_text,
        )
    )


def add_line_animation(
    fig: go.Figure,
    frame_table: pd.DataFrame,
    x_col: str,
    series_col: str,
    y_col: str,
    color_map: dict[str, str],
    line_trace_count: int,
) -> None:
    frame_source = frame_table.dropna(subset=[x_col, y_col]).copy()
    if frame_source.empty:
        return
    frame_points = list(pd.Index(sorted(frame_source[x_col].drop_duplicates())))
    if len(frame_points) < 2:
        return

    series_names = list(frame_source[series_col].drop_duplicates())
    frames: list[go.Frame] = []
    for point in frame_points:
        frame_data = []
        for series_name in series_names:
            subset = frame_source[
                (frame_source[series_col] == series_name) & (frame_source[x_col] <= point)
            ].sort_values(x_col)
            frame_data.append(
                go.Scatter(
                    x=subset[x_col],
                    y=subset[y_col],
                    mode="lines+markers",
                    name=str(series_name),
                    line={"width": 3, "color": color_map.get(str(series_name), "#1d4ed8")},
                    marker={"size": 6},
                )
            )
        frames.append(
            go.Frame(
                name=str(point),
                data=frame_data,
                traces=list(range(line_trace_count)),
            )
        )

    slider_steps = [
        {
            "args": [
                [frame.name],
                {
                    "frame": {"duration": 220, "redraw": False},
                    "mode": "immediate",
                    "transition": {"duration": 0},
                },
            ],
            "label": frame.name[:10],
            "method": "animate",
        }
        for frame in frames
    ]
    fig.frames = frames
    fig.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 1,
                "xanchor": "right",
                "y": 1.12,
                "yanchor": "top",
                "showactive": False,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 220, "redraw": False},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.06,
                "len": 0.72,
                "y": -0.12,
                "pad": {"t": 16},
                "currentvalue": {"visible": False},
                "steps": slider_steps,
            }
        ],
    )


def build_single_series_timeseries(
    pages: list[ChartPage],
    frame: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    slug: str,
    category: str,
    y_title: str,
    events: pd.DataFrame | None = None,
) -> None:
    data = frame[[x_col, y_col]].dropna().sort_values(x_col).copy()
    if data.empty:
        return
    series_name = title
    color_map = {series_name: PALETTE[0]}
    long_df = data.rename(columns={y_col: "value"}).assign(series=series_name)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data[x_col],
            y=data[y_col],
            mode="lines+markers",
            name=series_name,
            line={"width": 3, "color": PALETTE[0]},
            marker={"size": 6},
        )
    )
    if events is not None:
        add_event_traces(fig, events, float(data[y_col].max()) * 1.06)
    format_fig(fig, y_title=y_title)
    add_line_animation(fig, long_df, x_col, "series", "value", color_map, line_trace_count=1)
    save_page(fig, slug, title, category, pages)


def build_multi_series_timeseries(
    pages: list[ChartPage],
    frame: pd.DataFrame,
    x_col: str,
    series_map: dict[str, str],
    title: str,
    slug: str,
    category: str,
    y_title: str,
    events: pd.DataFrame | None = None,
) -> None:
    keep = [x_col] + [col for col in series_map if col in frame.columns]
    data = frame[keep].copy()
    long_df = data.melt(id_vars=[x_col], var_name="series", value_name="value").dropna()
    if long_df.empty:
        return
    long_df["series_label"] = long_df["series"].map(series_map)

    fig = go.Figure()
    series_labels = list(dict.fromkeys(long_df["series_label"]))
    color_map = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(series_labels)}
    for label in series_labels:
        subset = long_df[long_df["series_label"] == label].sort_values(x_col)
        fig.add_trace(
            go.Scatter(
                x=subset[x_col],
                y=subset["value"],
                mode="lines+markers",
                name=label,
                line={"width": 3, "color": color_map[label]},
                marker={"size": 6},
            )
        )
    if events is not None:
        add_event_traces(fig, events, float(long_df["value"].max()) * 1.06)
    format_fig(fig, y_title=y_title)
    animated = long_df[[x_col, "series_label", "value"]].rename(columns={"series_label": "series"})
    add_line_animation(
        fig,
        animated,
        x_col=x_col,
        series_col="series",
        y_col="value",
        color_map=color_map,
        line_trace_count=len(series_labels),
    )
    save_page(fig, slug, title, category, pages)


def build_bar_chart(
    pages: list[ChartPage],
    frame: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    slug: str,
    category: str,
    y_title: str,
    horizontal: bool = False,
    color_col: str | None = None,
    error_y_col: str | None = None,
) -> None:
    columns = [x_col, y_col]
    if color_col and color_col not in columns:
        columns.append(color_col)
    if error_y_col and error_y_col not in columns:
        columns.append(error_y_col)
    data = frame[columns].dropna(subset=[x_col, y_col])
    if data.empty:
        return
    fig = go.Figure()
    marker_colors = None
    if color_col:
        marker_colors = [PALETTE[i % len(PALETTE)] for i in range(len(data))]
    if horizontal:
        fig.add_trace(
            go.Bar(
                x=data[y_col],
                y=data[x_col],
                orientation="h",
                marker={"color": marker_colors or PALETTE[0]},
                name=title,
            )
        )
    else:
        error_y = None
        if error_y_col and error_y_col in data.columns:
            error_y = {"array": data[error_y_col], "visible": True}
        fig.add_trace(
            go.Bar(
                x=data[x_col],
                y=data[y_col],
                marker={"color": marker_colors or PALETTE[0]},
                error_y=error_y,
                name=title,
            )
        )
    format_fig(fig, y_title=y_title)
    save_page(fig, slug, title, category, pages)


def build_google_trends_pages(pages: list[ChartPage], events: pd.DataFrame) -> None:
    trends = pd.read_csv(DATA_DIR / "google_trends_monthly.csv", parse_dates=["date"])
    keyword_columns = [col for col in trends.columns if col not in {"date", "group_id"}]

    for column in keyword_columns:
        subset_events = events[events["service"].str.contains(str(column), case=False, na=False)].copy()
        build_single_series_timeseries(
            pages=pages,
            frame=trends,
            x_col="date",
            y_col=column,
            title=f"Google Trends: {column}",
            slug=f"google_trends_{slugify(column)}_dashboard",
            category="Google Trends",
            y_title="Index",
            events=subset_events,
        )


def build_mvd_pages(pages: list[ChartPage]) -> None:
    mvd = pd.read_csv(DATA_DIR / "mvd_statistics.csv")
    yearly = mvd[mvd["period_type"] == "year"].sort_values("year").copy()
    if yearly.empty:
        return

    build_single_series_timeseries(
        pages,
        yearly,
        "year",
        "it_crimes_total",
        "MVD: IT crimes",
        "mvd_it_crimes_yearly_dashboard",
        "MVD",
        "Thousand cases",
    )
    build_single_series_timeseries(
        pages,
        yearly,
        "year",
        "material_damage_it_or_remote",
        "MVD: material damage",
        "mvd_damage_yearly_dashboard",
        "MVD",
        "Billion RUB",
    )


def build_court_pages(pages: list[ChartPage]) -> None:
    court = pd.read_csv(DATA_DIR / "court_statistics.csv")
    yearly = court[court["period_type"] == "year"].sort_values("year").copy()
    if yearly.empty:
        return

    build_multi_series_timeseries(
        pages,
        yearly,
        "year",
        {
            "criminal_cases_fraud_total": "Fraud cases",
            "criminal_cases_fraud_persons_convicted": "Persons convicted",
        },
        "Court: fraud cases and convicted",
        "court_fraud_cases_and_convicted_dashboard",
        "Court",
        "Count",
    )
    build_multi_series_timeseries(
        pages,
        yearly,
        "year",
        {
            "convicted_fraud_articles_total": "Fraud articles total",
            "convicted_article_159_3_total": "Article 159.3",
            "convicted_article_159_6_total": "Article 159.6",
        },
        "Court: fraud article breakdown",
        "court_fraud_articles_breakdown_dashboard",
        "Court",
        "Count",
    )


def build_datareportal_pages(pages: list[ChartPage]) -> None:
    datareportal = pd.read_csv(DATA_DIR / "datareportal.csv")
    base = datareportal[
        datareportal["metric"].isin(
            ["internet_users", "social_media_users", "mobile_connections"]
        )
    ][["year", "metric", "value"]].dropna()
    if not base.empty:
        pivot = base.pivot_table(index="year", columns="metric", values="value", aggfunc="first").reset_index()
        build_multi_series_timeseries(
            pages,
            pivot,
            "year",
            {
                "internet_users": "Internet users",
                "social_media_users": "Social media users",
                "mobile_connections": "Mobile connections",
            },
            "DataReportal: audience overview",
            "datareportal_social_media_dashboard",
            "DataReportal",
            "Users",
        )


def build_similarweb_pages(pages: list[ChartPage]) -> None:
    sw = pd.read_csv(DATA_DIR / "similarweb.csv")
    snap = sw[sw["collection_method"] == "supplementary_semrush_meta_snapshot"].copy()
    snap = snap.dropna(subset=["visits"])
    if snap.empty:
        return
    snap = snap.groupby("service", as_index=False)["visits"].sum().sort_values("visits", ascending=False)
    snap["visits_millions"] = snap["visits"] / 1_000_000
    build_bar_chart(
        pages,
        snap,
        "service",
        "visits_millions",
        "Traffic snapshots by service",
        "similarweb_services_visits_dashboard",
        "Similarweb",
        "Visits, millions",
        color_col="service",
    )


def build_tgstat_pages(pages: list[ChartPage]) -> None:
    tg = pd.read_csv(DATA_DIR / "tgstat.csv")
    available = tg.dropna(subset=["value"]).copy()
    if available.empty:
        return
    available["label"] = available["metric"].fillna("") + available["keyword"].fillna("").map(lambda x: f" {x}" if x else "")
    available = available.sort_values("value", ascending=False)
    build_bar_chart(
        pages,
        available.head(20),
        "label",
        "value",
        "TGStat available metrics",
        "tgstat_keywords_dashboard",
        "TGStat",
        "Value",
        horizontal=True,
        color_col="label",
    )


def build_platform_pages(pages: list[ChartPage], events: pd.DataFrame) -> None:
    trends = pd.read_csv(DATA_DIR / "google_trends_monthly.csv", parse_dates=["date"])
    columns = {col: col for col in ["YouTube", "Rutube", "Instagram", "Telegram", "Discord", "VPN"] if col in trends.columns}
    vk_col = next((col for col in trends.columns if "VK" in col), None)
    if vk_col:
        columns[vk_col] = "VK Video"
    if columns:
        build_multi_series_timeseries(
            pages,
            trends,
            "date",
            columns,
            "Platform migration view",
            "platform_migration_dashboard",
            "Platforms",
            "Index",
            events=events[events["service"].isin(["Instagram", "YouTube", "Discord", "VPN services", "Mobile internet", "Telegram"])],
        )

    if "VPN" in trends.columns:
        build_single_series_timeseries(
            pages,
            trends,
            "date",
            "VPN",
            "VPN interest vs events",
            "vpn_interest_vs_block_events_dashboard",
            "Platforms",
            "Index",
            events=events[events["service"].isin(["Instagram", "YouTube", "Discord", "VPN services", "Mobile internet", "Twitter"])],
        )


def build_mobile_uav_pages(pages: list[ChartPage]) -> None:
    national = pd.read_csv(TABLES_DIR / "mobile_shutdown_uav_national_daily.csv", parse_dates=["date"])
    if not national.empty:
        daily = national.copy()
        build_multi_series_timeseries(
            pages,
            daily,
            "date",
            {
                "regions_with_shutdown": "Regions with shutdown",
                "uav_reports_total": "UAV reports",
                "attack_reports": "Attack reports",
            },
            "Mobile shutdowns vs UAV reports: daily",
            "mobile_shutdowns_vs_uav_daily_dashboard",
            "Shutdowns and UAV",
            "Count",
        )

        weekly = (
            daily.set_index("date")[["regions_with_shutdown", "uav_reports_total", "attack_reports"]]
            .resample("W")
            .mean()
            .reset_index()
        )
        build_multi_series_timeseries(
            pages,
            weekly,
            "date",
            {
                "regions_with_shutdown": "Regions with shutdown",
                "uav_reports_total": "UAV reports",
                "attack_reports": "Attack reports",
            },
            "Mobile shutdowns vs UAV reports: weekly",
            "mobile_shutdowns_vs_uav_weekly_dashboard",
            "Shutdowns and UAV",
            "Average count",
        )

    corr = pd.read_csv(TABLES_DIR / "mobile_shutdown_uav_correlations.csv")
    if not corr.empty:
        lag_table = corr[["lag_days", "pearson_r", "spearman_r"]].dropna(how="all").sort_values("lag_days")
        build_multi_series_timeseries(
            pages,
            lag_table,
            "lag_days",
            {"pearson_r": "Pearson", "spearman_r": "Spearman"},
            "Shutdown/UAV lag correlations",
            "mobile_shutdown_uav_lag_correlations_dashboard",
            "Shutdowns and UAV",
            "Correlation",
        )

    scale = pd.read_csv(TABLES_DIR / "uav_by_shutdown_scale.csv")
    if not scale.empty:
        scale = scale.copy()
        scale["ci_half_width"] = (scale["ci95_high"] - scale["ci95_low"]) / 2
        build_bar_chart(
            pages,
            scale,
            "shutdown_scale_group",
            "mean_uav_reports",
            "UAV reports by shutdown scale",
            "uav_by_shutdown_scale_dashboard",
            "Shutdowns and UAV",
            "Mean UAV reports",
            color_col="shutdown_scale_group",
            error_y_col="ci_half_width",
        )

    regional = pd.read_csv(TABLES_DIR / "regional_uav_ranking.csv")
    if not regional.empty:
        ranking = regional.sort_values("mean_pearson_r", ascending=False).head(25).copy()
        build_bar_chart(
            pages,
            ranking,
            "region",
            "mean_pearson_r",
            "Regional correlation ranking",
            "regional_correlation_ranking_dashboard",
            "Shutdowns and UAV",
            "Mean Pearson r",
            horizontal=True,
            color_col="region",
        )
        map_path = GRAPHS_DIR / "regional_correlation_map.html"
        if map_path.exists():
            pages.append(
                ChartPage(
                    slug="regional_correlation_map",
                    title="Regional correlation map",
                    category="Shutdowns and UAV",
                    path=map_path,
                )
            )


def build_max_pages(pages: list[ChartPage]) -> None:
    mentions = pd.read_csv(DATA_DIR / "max_block_mentions.csv", parse_dates=["date"])
    timeline = pd.read_csv(DATA_DIR / "max_timeline.csv", parse_dates=["date"])
    if mentions.empty:
        return
    pivot = (
        mentions.pivot_table(index="date", columns="keyword", values="mentions_count", aggfunc="mean")
        .reset_index()
        .sort_values("date")
    )
    keyword_cols = [col for col in pivot.columns if col != "date"]
    if not keyword_cols:
        return
    series_map = {col: col for col in keyword_cols}
    events = timeline.rename(columns={"date": "event_date"})
    events["service"] = "MAX"
    events["event_type"] = events["event_type"].fillna("event")
    build_multi_series_timeseries(
        pages,
        pivot,
        "date",
        series_map,
        "MAX and mention dynamics",
        "max_mentions_timeline_dashboard",
        "MAX",
        "Index / mentions",
        events=events[["event_date", "service", "event_type"]],
    )


def append_external_pages(pages: list[ChartPage]) -> None:
    external = [
        ("google_trends_whatsapp_dashboard", "Google Trends: WhatsApp", "Platforms"),
        ("whatsapp_vs_block_query_dashboard", "WhatsApp vs block-query", "Platforms"),
    ]
    for slug, title, category in external:
        path = GRAPHS_DIR / f"{slug}.html"
        if path.exists():
            pages.append(ChartPage(slug=slug, title=title, category=category, path=path))


def build_gallery(pages: list[ChartPage]) -> None:
    pages_sorted = sorted(pages, key=lambda item: (item.category, item.title))
    if not pages_sorted:
        return
    groups: dict[str, list[dict[str, str]]] = {}
    for page in pages_sorted:
        groups.setdefault(page.category, []).append(
            {"title": page.title, "file": page.path.name}
        )

    default_file = pages_sorted[0].path.name
    gallery_html = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Graph Demo Gallery</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --panel: #ffffff;
      --line: rgba(148,163,184,0.28);
      --text: #0f172a;
      --muted: #64748b;
      --accent: #0f766e;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      height: 100%;
      font-family: Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    .layout {{
      display: grid;
      grid-template-columns: 300px 1fr;
      height: 100vh;
    }}
    .sidebar {{
      border-right: 1px solid var(--line);
      background: var(--panel);
      overflow-y: auto;
      padding: 18px 14px 20px;
    }}
    .title {{
      font-size: 18px;
      font-weight: 700;
      margin: 0 0 12px;
    }}
    .hint {{
      font-size: 12px;
      color: var(--muted);
      margin: 0 0 14px;
    }}
    .group {{
      margin: 0 0 16px;
    }}
    .group h2 {{
      font-size: 12px;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--muted);
      margin: 0 0 8px;
    }}
    .nav-btn {{
      display: block;
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #fff;
      color: var(--text);
      text-align: left;
      padding: 10px 12px;
      font-size: 13px;
      cursor: pointer;
      margin: 0 0 8px;
      transition: 0.15s ease;
    }}
    .nav-btn:hover,
    .nav-btn.active {{
      border-color: rgba(15,118,110,0.45);
      background: rgba(15,118,110,0.08);
    }}
    .viewer {{
      position: relative;
      background: #fff;
    }}
    iframe {{
      width: 100%;
      height: 100%;
      border: 0;
      background: #fff;
    }}
  </style>
</head>
<body>
  <div class="layout">
    <aside class="sidebar">
      <h1 class="title">Interactive Graphs</h1>
      <div id="nav"></div>
    </aside>
    <main class="viewer">
      <iframe id="frame" src="{default_file}"></iframe>
    </main>
  </div>
  <script>
    const groups = {json.dumps(groups, ensure_ascii=False)};
    const nav = document.getElementById('nav');
    const frame = document.getElementById('frame');

    function activate(button) {{
      document.querySelectorAll('.nav-btn').forEach((node) => node.classList.remove('active'));
      button.classList.add('active');
    }}

    function buildNav() {{
      let firstButton = null;
      Object.entries(groups).forEach(([groupName, items]) => {{
        const group = document.createElement('section');
        group.className = 'group';
        const title = document.createElement('h2');
        title.textContent = groupName;
        group.appendChild(title);

        items.forEach((item) => {{
          const button = document.createElement('button');
          button.className = 'nav-btn';
          button.textContent = item.title;
          button.addEventListener('click', () => {{
            frame.src = item.file;
            activate(button);
          }});
          if (!firstButton) {{
            firstButton = button;
          }}
          group.appendChild(button);
        }});
        nav.appendChild(group);
      }});
      if (firstButton) {{
        activate(firstButton);
      }}
    }}

    buildNav();
  </script>
</body>
</html>
"""
    (GRAPHS_DIR / "interactive_gallery.html").write_text(gallery_html, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    (GRAPHS_DIR / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    pages: list[ChartPage] = []
    timeline_events = pd.read_csv(TIMELINE_DIR / "events.csv", parse_dates=["event_date"])

    build_mvd_pages(pages)
    build_court_pages(pages)
    build_datareportal_pages(pages)
    build_google_trends_pages(pages, timeline_events)
    build_platform_pages(pages, timeline_events)
    build_similarweb_pages(pages)
    build_tgstat_pages(pages)
    build_mobile_uav_pages(pages)
    build_max_pages(pages)
    append_external_pages(pages)
    build_gallery(pages)


if __name__ == "__main__":
    main()
