from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GRAPH_DIR = ROOT / "graphs"
TABLE_DIR = ROOT / "tables"
TIMELINE_PATH = ROOT / "timeline" / "events.csv"


def load_trends() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "google_trends_monthly.csv", parse_dates=["date"])
    value_columns = [c for c in frame.columns if c not in {"date", "group_id"}]
    long_frame = frame.melt(id_vars=["date", "group_id"], value_vars=value_columns, var_name="query", value_name="value")
    return long_frame.dropna(subset=["value"])


def save_plots(frame: pd.DataFrame) -> None:
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    registry_rows = []
    for query, subset in frame.groupby("query"):
        plt.figure(figsize=(10, 4))
        plt.plot(subset["date"], subset["value"], linewidth=1.6)
        plt.title(f"Google Trends: {query} (RU)")
        plt.xlabel("Date")
        plt.ylabel("Interest")
        plt.tight_layout()
        safe_name = query.lower().replace(" ", "_")
        graph_path = GRAPH_DIR / f"google_trends_{safe_name}.png"
        plt.savefig(graph_path, dpi=150)
        plt.close()
        registry_rows.append(
            {
                "graph_file": graph_path.name,
                "dataset": "Google Trends",
                "query": query,
                "geo": "RU",
                "source_url": "https://trends.google.com/trends/",
                "source_note": "Выгрузка через pytrends interest_over_time(), агрегирование по месяцам",
            }
        )
    pd.DataFrame(registry_rows).to_csv(TABLE_DIR / "graph_registry.csv", index=False, encoding="utf-8-sig")


def correlation_table(frame: pd.DataFrame) -> pd.DataFrame:
    pivot = frame.pivot_table(index="date", columns="query", values="value", aggfunc="mean").sort_index()
    queries = list(pivot.columns)
    rows = []

    for i, left in enumerate(queries):
        for right in queries[i + 1 :]:
            pair = pivot[[left, right]].dropna()
            if len(pair) < 3:
                continue
            pearson_value = pearsonr(pair[left], pair[right]).statistic
            spearman_value = spearmanr(pair[left], pair[right]).statistic
            rows.append(
                {
                    "left_query": left,
                    "right_query": right,
                    "n_obs": len(pair),
                    "pearson_r": pearson_value,
                    "spearman_rho": spearman_value,
                    "source": "Google Trends via pytrends; monthly mean from interest_over_time()",
                }
            )

    return pd.DataFrame(rows).sort_values(["left_query", "right_query"])


def event_comparison_table(frame: pd.DataFrame, timeline: pd.DataFrame) -> pd.DataFrame:
    pivot = frame.pivot_table(index="date", columns="query", values="value", aggfunc="mean").sort_index()
    service_map = {
        "Facebook": None,
        "Instagram": "Instagram",
        "Twitter": None,
        "Telegram": "Telegram",
        "YouTube": "YouTube",
        "Discord": "Discord",
        "VPN services": "VPN",
        "Mobile internet": "VPN",
    }
    rows = []

    for item in timeline.itertuples(index=False):
        query = service_map.get(item.service)
        if not query or query not in pivot.columns:
            continue

        event_month = pd.to_datetime(item.event_date).to_period("M").to_timestamp()
        series = pivot[query].dropna()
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
        pearson_now = pearsonr(joined["value"], joined["event_dummy"]).statistic if len(joined) >= 3 else None
        spearman_now = spearmanr(joined["value"], joined["event_dummy"]).statistic if len(joined) >= 3 else None

        lag_values: dict[str, float | None] = {}
        for lag in (1, 3, 6):
            lagged = event_dummy.shift(lag)
            lag_joined = pd.concat([series.rename("value"), lagged.rename("event_dummy")], axis=1).dropna()
            lag_values[f"pearson_lag_{lag}m"] = pearsonr(lag_joined["value"], lag_joined["event_dummy"]).statistic if len(lag_joined) >= 3 else None
            lag_values[f"spearman_lag_{lag}m"] = spearmanr(lag_joined["value"], lag_joined["event_dummy"]).statistic if len(lag_joined) >= 3 else None

        rows.append(
            {
                "service": item.service,
                "event_date": item.event_date,
                "event_type": item.event_type,
                "query": query,
                "before_mean_6m": before_mean,
                "after_mean_6m": after_mean,
                "pct_change_6m": pct_change,
                "pearson_event_dummy": pearson_now,
                "spearman_event_dummy": spearman_now,
                **lag_values,
                "source": "Google Trends via pytrends; 6-month windows around event month",
            }
        )

    return pd.DataFrame(rows)


def peaks_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for query, subset in frame.groupby("query"):
        peak = subset.sort_values(["value", "date"], ascending=[False, True]).iloc[0]
        rows.append(
            {
                "query": query,
                "peak_month": peak["date"].date().isoformat(),
                "peak_value": peak["value"],
                "source": "Google Trends via pytrends; monthly mean from interest_over_time()",
            }
        )
    return pd.DataFrame(rows).sort_values("query")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_trends()
    save_plots(frame)
    correlations = correlation_table(frame)
    correlations.to_csv(TABLE_DIR / "google_trends_correlations.csv", index=False, encoding="utf-8-sig")
    peaks = peaks_table(frame)
    peaks.to_csv(TABLE_DIR / "google_trends_peaks.csv", index=False, encoding="utf-8-sig")

    timeline = pd.read_csv(TIMELINE_PATH)
    timeline.to_csv(TABLE_DIR / "timeline_export.csv", index=False, encoding="utf-8-sig")
    event_stats = event_comparison_table(frame, timeline)
    event_stats.to_csv(TABLE_DIR / "google_trends_event_comparison.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
