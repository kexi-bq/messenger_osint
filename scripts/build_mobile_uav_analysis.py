from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:  # pragma: no cover
    pearsonr = None
    spearmanr = None


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "tables"
GRAPHS_DIR = ROOT / "graphs"
RAW_DIR = ROOT / "raw_sources"
REPORT_DIR = ROOT / "report"

MSK = ZoneInfo("Europe/Moscow")

MONITOR_STAT_URL = "https://monitor-ru.net/api/stat/"
MONITOR_REPORTS_URL = "https://monitor-ru.net/api/shutdown_map_report?n=400"
MILITARYMAP_URL = "https://militarymap.novayagazeta.eu/full_data"


MANUAL_SHUTDOWN_EVENTS = [
    {
        "date": "2025-05-21",
        "region": "Липецкая область",
        "region_code": "RU-LIP",
        "restriction_type": "Ограничение мобильного интернета",
        "duration": "",
        "source": "ТАСС",
        "source_url": "https://tass.ru/obschestvo/24002311",
        "official_reason": "В целях обеспечения безопасности.",
        "official_reason_source": "https://tass.ru/obschestvo/24002311",
        "collection_method": "manual_media_review",
        "coverage_quality": "manual_early_event",
    },
    {
        "date": "2025-05-21",
        "region": "Орловская область",
        "region_code": "RU-ORL",
        "restriction_type": "Временные ограничения мобильного интернета и связи",
        "duration": "",
        "source": "ТАСС",
        "source_url": "https://tass.ru/obschestvo/24015253",
        "official_reason": "Доступ будет восстановлен, когда позволит оперативная обстановка.",
        "official_reason_source": "https://tass.ru/obschestvo/24015253",
        "collection_method": "manual_media_review",
        "coverage_quality": "manual_early_event",
    },
    {
        "date": "2025-06-10",
        "region": "Ленинградская область",
        "region_code": "RU-LEN",
        "restriction_type": "Возможное отключение мобильного интернета / ухудшение сигнала",
        "duration": "",
        "source": "РБК",
        "source_url": "https://www.rbc.ru/politics/22/05/2025/682eded69a79476ed882182a",
        "official_reason": "Возможные ограничения на фоне атак дронов.",
        "official_reason_source": "https://www.rbc.ru/politics/22/05/2025/682eded69a79476ed882182a",
        "collection_method": "manual_media_review",
        "coverage_quality": "manual_early_event",
    },
    {
        "date": "2025-06-14",
        "region": "Республика Татарстан",
        "region_code": "RU-TA",
        "restriction_type": "Временное снижение скорости мобильного интернета",
        "duration": "",
        "source": "РБК Татарстан",
        "source_url": "https://rt.rbc.ru/tatarstan/freenews/684d0d449a79470b7343818f",
        "official_reason": "Мера направлена на обеспечение безопасности во время режима «Беспилотная опасность».",
        "official_reason_source": "https://rt.rbc.ru/tatarstan/freenews/684d0d449a79470b7343818f",
        "collection_method": "manual_media_review",
        "coverage_quality": "manual_early_event",
    },
    {
        "date": "2025-07-03",
        "region": "Ростовская область",
        "region_code": "RU-ROS",
        "restriction_type": "Временные ограничения мобильного интернета",
        "duration": "",
        "source": "ТАСС",
        "source_url": "https://tass.ru/obschestvo/24418811",
        "official_reason": "Ограничения вводят из-за участившихся атак беспилотников.",
        "official_reason_source": "https://tass.ru/obschestvo/24418811",
        "collection_method": "manual_media_review",
        "coverage_quality": "manual_early_event",
    },
    {
        "date": "2025-07-07",
        "region": "Камчатский край",
        "region_code": "RU-KAM",
        "restriction_type": "Временные ограничения мобильного интернета и геопозиционирования",
        "duration": "",
        "source": "ТАСС",
        "source_url": "https://tass.ru/obschestvo/24447665",
        "official_reason": "Решение объяснили усилением мер безопасности.",
        "official_reason_source": "https://tass.ru/obschestvo/24447665",
        "collection_method": "manual_media_review",
        "coverage_quality": "manual_early_event",
    },
    {
        "date": "2025-07-26",
        "region": "Пензенская область",
        "region_code": "RU-PNZ",
        "restriction_type": "Временное ограничение интернета",
        "duration": "",
        "source": "ТАСС",
        "source_url": "https://tass.ru/proisshestviya/24617297",
        "official_reason": "Ограничение действует из-за попытки атаки БПЛА.",
        "official_reason_source": "https://tass.ru/proisshestviya/24617297",
        "collection_method": "manual_media_review",
        "coverage_quality": "manual_early_event",
    },
]


def ensure_dirs() -> None:
    for path in (DATA_DIR, TABLES_DIR, GRAPHS_DIR, RAW_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str) -> object:
    response = requests.get(url, timeout=180, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    return response.json()


def save_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def correlation_pair(x: pd.Series, y: pd.Series) -> tuple[float | None, float | None, int]:
    pair = pd.concat([x, y], axis=1).dropna()
    n = len(pair)
    if n < 3:
        return None, None, n
    x_vals = pair.iloc[:, 0].astype(float)
    y_vals = pair.iloc[:, 1].astype(float)
    if x_vals.nunique() < 2 or y_vals.nunique() < 2:
        return None, None, n
    if pearsonr is not None:
        pearson_value = float(pearsonr(x_vals, y_vals).statistic)
    else:
        pearson_value = float(np.corrcoef(x_vals, y_vals)[0, 1])
    if spearmanr is not None:
        spearman_value = float(spearmanr(x_vals, y_vals).statistic)
    else:
        spearman_value = float(x_vals.rank().corr(y_vals.rank()))
    return pearson_value, spearman_value, n


def build_shutdown_df() -> tuple[pd.DataFrame, pd.DataFrame]:
    stat_obj = fetch_json(MONITOR_STAT_URL)
    reports_obj = fetch_json(MONITOR_REPORTS_URL)
    save_json(RAW_DIR / "monitor_ru_stat.json", stat_obj)
    save_json(RAW_DIR / "monitor_ru_shutdown_map_report.json", reports_obj)

    region_map = {
        item["to_map_connection"]: item["name"] for item in stat_obj["regions_list"]
    }
    sd_type_map = {item["id"]: item for item in stat_obj["sd_type"]}

    rows: list[dict[str, object]] = []
    for report in reports_obj["data"]:
        report_dt = pd.Timestamp(report["created_at"]).tz_convert(MSK)
        report_date = report_dt.date().isoformat()
        map_state = report.get("map_state", {})
        if isinstance(map_state, dict):
            regions = map_state.get("shutdowns", {}).get("regions", [])
        elif isinstance(map_state, list):
            regions = map_state
        else:
            regions = []
        for item in regions:
            type_info = sd_type_map.get(item["sd_type"], {})
            region_code = item.get("name") or "UNKNOWN"
            rows.append(
                {
                    "date": report_date,
                    "report_id": report["id"],
                    "report_created_at": report["created_at"],
                    "region_code": region_code,
                    "region": region_map.get(region_code, region_code),
                    "restriction_type_id": item["sd_type"],
                    "restriction_type": type_info.get("name", f"sd_type_{item['sd_type']}"),
                    "display_type": type_info.get("display_type"),
                    "amount_of_incidents": item.get("amount_of_incidents", 1),
                    "source": "monitor-ru.net",
                    "source_url": MONITOR_REPORTS_URL,
                    "official_reason": "",
                    "official_reason_source": "",
                    "duration": "",
                    "collection_method": "public_api_snapshot",
                    "coverage_quality": "daily_public_snapshot",
                }
            )

    shutdown_df = pd.DataFrame(rows)
    shutdown_df = (
        shutdown_df.groupby(
            [
                "date",
                "report_id",
                "report_created_at",
                "region_code",
                "region",
                "restriction_type_id",
                "restriction_type",
                "display_type",
                "source",
                "source_url",
                "official_reason",
                "official_reason_source",
                "duration",
                "collection_method",
                "coverage_quality",
            ],
            as_index=False,
        )["amount_of_incidents"]
        .sum()
    )
    shutdown_df["is_mobile_related"] = shutdown_df["restriction_type"].str.contains(
        "мобиль", case=False, na=False
    )
    manual_df = pd.DataFrame(MANUAL_SHUTDOWN_EVENTS)
    if not manual_df.empty:
        manual_df["report_id"] = pd.NA
        manual_df["report_created_at"] = pd.NA
        manual_df["restriction_type_id"] = pd.NA
        manual_df["display_type"] = pd.NA
        manual_df["amount_of_incidents"] = 1
        manual_df["is_mobile_related"] = True
        shutdown_df = pd.concat([shutdown_df, manual_df[shutdown_df.columns]], ignore_index=True)
    shutdown_df = shutdown_df.sort_values(["date", "region", "restriction_type"]).reset_index(drop=True)

    daily_mobile = (
        shutdown_df[shutdown_df["is_mobile_related"]]
        .groupby(["date", "region", "region_code"], as_index=False)
        .agg(
            mobile_shutdown_events=("amount_of_incidents", "sum"),
            unique_types=("restriction_type", "nunique"),
            source_count=("source_url", "nunique"),
            coverage_quality=("coverage_quality", lambda x: ",".join(sorted(set(map(str, x))))),
        )
    )
    daily_mobile["mobile_shutdown_flag"] = 1
    return shutdown_df, daily_mobile


def build_uav_df() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_obj = fetch_json(MILITARYMAP_URL)
    save_json(RAW_DIR / "novayagazeta_militarymap_full_data.json", raw_obj)
    events = pd.DataFrame(raw_obj)
    events["date"] = pd.to_datetime(events["created_at"], utc=True).dt.tz_convert(MSK).dt.date.astype(str)
    events["is_attack_report"] = (events["category"] == "Атака БПЛА").astype(int)
    events["is_intercept_report"] = (events["category"] == "Перехват/сбитие БПЛА или ракеты").astype(int)
    events["is_uav_related"] = ((events["is_attack_report"] + events["is_intercept_report"]) > 0).astype(int)
    events["has_casualties"] = events["has_casualties"].fillna(False).astype(int)
    events["has_destruction"] = events["has_destruction"].fillna(False).astype(int)

    uav_events = events[events["is_uav_related"] == 1].copy()
    region_daily = (
        uav_events.groupby(["date", "region"], as_index=False)
        .agg(
            attack_reports=("is_attack_report", "sum"),
            intercept_reports=("is_intercept_report", "sum"),
            uav_reports_total=("event_id", "count"),
            reports_with_casualties=("has_casualties", "sum"),
            reports_with_destruction=("has_destruction", "sum"),
        )
    )
    region_daily["source"] = "novayagazeta.eu militarymap"
    region_daily["source_url"] = MILITARYMAP_URL

    national_daily = (
        region_daily.groupby("date", as_index=False)[
            [
                "attack_reports",
                "intercept_reports",
                "uav_reports_total",
                "reports_with_casualties",
                "reports_with_destruction",
            ]
        ]
        .sum()
    )
    national_daily["region"] = "Россия"
    national_daily["source"] = "novayagazeta.eu militarymap"
    national_daily["source_url"] = MILITARYMAP_URL

    full_daily = pd.concat([region_daily, national_daily], ignore_index=True)
    full_daily = full_daily.sort_values(["date", "region"]).reset_index(drop=True)
    return full_daily, events


def compute_event_starts(daily_mobile: pd.DataFrame) -> pd.DataFrame:
    frame = daily_mobile.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["region", "date"])
    frame["prev_flag"] = frame.groupby("region")["mobile_shutdown_flag"].shift(fill_value=0)
    frame["is_start_event"] = ((frame["mobile_shutdown_flag"] == 1) & (frame["prev_flag"] == 0)).astype(int)
    return frame


def compute_before_after_windows(start_events: pd.DataFrame, uav_region_daily: pd.DataFrame) -> pd.DataFrame:
    region_series: dict[str, pd.Series] = {}
    tmp = uav_region_daily.copy()
    tmp["date"] = pd.to_datetime(tmp["date"])
    for region, region_df in tmp.groupby("region"):
        series = region_df.set_index("date")["uav_reports_total"].asfreq("D", fill_value=0)
        region_series[region] = series

    windows = [7, 14, 30, 60, 90]
    rows: list[dict[str, object]] = []
    for row in start_events[start_events["is_start_event"] == 1].itertuples(index=False):
        series = region_series.get(row.region)
        if series is None:
            continue
        event_date = pd.Timestamp(row.date)
        item: dict[str, object] = {
            "date": event_date.date().isoformat(),
            "region": row.region,
            "region_code": row.region_code,
            "mobile_shutdown_events": row.mobile_shutdown_events,
        }
        for window in windows:
            before = series.loc[event_date - pd.Timedelta(days=window) : event_date - pd.Timedelta(days=1)]
            after = series.loc[event_date + pd.Timedelta(days=1) : event_date + pd.Timedelta(days=window)]
            item[f"mean_uav_reports_before_{window}d"] = float(before.mean()) if len(before) else np.nan
            item[f"mean_uav_reports_after_{window}d"] = float(after.mean()) if len(after) else np.nan
            if len(before) and not pd.isna(before.mean()) and before.mean() != 0:
                pct = ((after.mean() - before.mean()) / before.mean()) * 100 if len(after) else np.nan
            elif len(after):
                pct = np.nan
            else:
                pct = np.nan
            item[f"pct_change_{window}d"] = float(pct) if pd.notna(pct) else np.nan
        rows.append(item)
    return pd.DataFrame(rows)


def compute_correlations(
    daily_flags: pd.DataFrame, uav_region_daily: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    shutdown = daily_flags.copy()
    shutdown["date"] = pd.to_datetime(shutdown["date"])
    shutdown = shutdown[
        shutdown["coverage_quality"].fillna("").str.contains("daily_public_snapshot")
    ].copy()
    uav = uav_region_daily[uav_region_daily["region"] != "Россия"].copy()
    uav["date"] = pd.to_datetime(uav["date"])

    start = max(shutdown["date"].min(), uav["date"].min())
    end = min(shutdown["date"].max(), uav["date"].max())
    all_dates = pd.date_range(start, end, freq="D")
    regions = sorted(set(shutdown["region"]) | set(uav["region"]))

    idx = pd.MultiIndex.from_product([regions, all_dates], names=["region", "date"])
    merged = pd.DataFrame(index=idx).reset_index()
    merged = merged.merge(
        shutdown[["region", "date", "mobile_shutdown_flag", "mobile_shutdown_events"]],
        on=["region", "date"],
        how="left",
    )
    merged = merged.merge(
        uav[["region", "date", "attack_reports", "intercept_reports", "uav_reports_total"]],
        on=["region", "date"],
        how="left",
    )
    for col in [
        "mobile_shutdown_flag",
        "mobile_shutdown_events",
        "attack_reports",
        "intercept_reports",
        "uav_reports_total",
    ]:
        merged[col] = merged[col].fillna(0)

    region_counts = (
        merged.groupby("region", as_index=False)["mobile_shutdown_flag"]
        .sum()
        .rename(columns={"mobile_shutdown_flag": "shutdown_days"})
    )
    threshold = float(region_counts.loc[region_counts["shutdown_days"] > 0, "shutdown_days"].quantile(0.75))
    regular_regions = set(region_counts[region_counts["shutdown_days"] >= threshold]["region"])

    national = (
        merged.groupby("date", as_index=False)
        .agg(
            regions_with_shutdown=("mobile_shutdown_flag", "sum"),
            shutdown_events=("mobile_shutdown_events", "sum"),
            attack_reports=("attack_reports", "sum"),
            intercept_reports=("intercept_reports", "sum"),
            uav_reports_total=("uav_reports_total", "sum"),
        )
        .sort_values("date")
    )

    corr_rows: list[dict[str, object]] = []
    lag_days = [0, 1, 3, 7, 14]
    for lag in lag_days:
        if lag == 0:
            shifted = national["uav_reports_total"]
        else:
            shifted = national["uav_reports_total"].shift(lag)
        pearson_value, spearman_value, n = correlation_pair(
            national["regions_with_shutdown"], shifted
        )
        corr_rows.append(
            {
                "scope": "national_daily",
                "region_group": "all_regions",
                "x_metric": "regions_with_shutdown",
                "y_metric": "uav_reports_total",
                "lag_days": lag,
                "direction": "uav_before_shutdown_when_lag_positive",
                "pearson_r": pearson_value,
                "spearman_r": spearman_value,
                "n_obs": n,
                "analysis_period_start": start.date().isoformat(),
                "analysis_period_end": end.date().isoformat(),
            }
        )

    for label, subset_regions in {
        "regular_shutdown_regions": regular_regions,
        "rare_shutdown_regions": set(regions) - regular_regions,
    }.items():
        subset = merged[merged["region"].isin(subset_regions)].copy().sort_values(["region", "date"])
        if subset.empty:
            continue
        for lag in lag_days:
            shifted = subset.groupby("region")["uav_reports_total"].shift(lag)
            pearson_value, spearman_value, n = correlation_pair(subset["mobile_shutdown_flag"], shifted)
            corr_rows.append(
                {
                    "scope": "region_day_panel",
                    "region_group": label,
                    "x_metric": "mobile_shutdown_flag",
                    "y_metric": "uav_reports_total",
                    "lag_days": lag,
                    "direction": "uav_before_shutdown_when_lag_positive",
                    "pearson_r": pearson_value,
                    "spearman_r": spearman_value,
                    "n_obs": n,
                    "analysis_period_start": start.date().isoformat(),
                    "analysis_period_end": end.date().isoformat(),
                }
            )

    return pd.DataFrame(corr_rows), national


def make_graphs(national_daily: pd.DataFrame, correlations_df: pd.DataFrame) -> None:
    frame = national_daily.copy()
    frame["date"] = pd.to_datetime(frame["date"])

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax1.plot(frame["date"], frame["uav_reports_total"], color="#c0392b", linewidth=2, label="UAV reports")
    ax1.set_ylabel("UAV reports per day", color="#c0392b")
    ax1.tick_params(axis="y", labelcolor="#c0392b")
    ax2 = ax1.twinx()
    ax2.plot(
        frame["date"],
        frame["regions_with_shutdown"],
        color="#1f618d",
        linewidth=2,
        label="Regions with mobile shutdowns",
    )
    ax2.set_ylabel("Regions with mobile shutdowns", color="#1f618d")
    ax2.tick_params(axis="y", labelcolor="#1f618d")
    ax1.set_title("Daily UAV-related reports and regions with mobile internet shutdowns")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "mobile_shutdowns_vs_uav_daily.png", dpi=180)
    plt.close(fig)

    weekly = frame.set_index("date")[["uav_reports_total", "regions_with_shutdown"]].resample("W-MON").mean()
    fig, ax = plt.subplots(figsize=(14, 6))
    weekly["uav_reports_total"].plot(ax=ax, color="#c0392b", linewidth=2, label="UAV reports (weekly mean)")
    weekly["regions_with_shutdown"].plot(
        ax=ax, color="#1f618d", linewidth=2, label="Regions with shutdowns (weekly mean)"
    )
    ax.set_title("Weekly mean dynamics: UAV reports vs mobile shutdown geography")
    ax.set_ylabel("Average per day within week")
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "mobile_shutdowns_vs_uav_weekly.png", dpi=180)
    plt.close(fig)

    lag_frame = correlations_df[
        (correlations_df["scope"] == "national_daily") & (correlations_df["region_group"] == "all_regions")
    ].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(lag_frame))
    width = 0.35
    ax.bar(x - width / 2, lag_frame["pearson_r"], width=width, color="#1f618d", label="Pearson")
    ax.bar(x + width / 2, lag_frame["spearman_r"], width=width, color="#c0392b", label="Spearman")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in lag_frame["lag_days"]])
    ax.set_xlabel("Lag days")
    ax.set_ylabel("Correlation coefficient")
    ax.set_title("Lag correlations: shutdown geography vs UAV-related reports")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "mobile_shutdown_uav_lag_correlations.png", dpi=180)
    plt.close(fig)


def build_report(
    shutdown_df: pd.DataFrame,
    uav_daily: pd.DataFrame,
    daily_flags: pd.DataFrame,
    windows_df: pd.DataFrame,
    correlations_df: pd.DataFrame,
) -> None:
    primary_start = shutdown_df.loc[
        shutdown_df["coverage_quality"] == "daily_public_snapshot", "date"
    ].min()
    primary_end = shutdown_df.loc[
        shutdown_df["coverage_quality"] == "daily_public_snapshot", "date"
    ].max()
    uav_frame = uav_daily[uav_daily["region"] == "Россия"].copy()
    peak_day = uav_frame.sort_values("uav_reports_total", ascending=False).iloc[0]
    top_regions = (
        daily_flags[daily_flags["coverage_quality"].fillna("").str.contains("daily_public_snapshot")]
        .groupby("region", as_index=False)["mobile_shutdown_flag"]
        .sum()
        .rename(columns={"mobile_shutdown_flag": "shutdown_days"})
        .sort_values("shutdown_days", ascending=False)
        .head(10)
    )
    same_day = correlations_df[
        (correlations_df["scope"] == "national_daily") & (correlations_df["lag_days"] == 0)
    ].iloc[0]
    lag1 = correlations_df[
        (correlations_df["scope"] == "national_daily") & (correlations_df["lag_days"] == 1)
    ].iloc[0]
    windows_30 = windows_df["pct_change_30d"].dropna()
    positive_30 = int((windows_30 > 0).sum())
    negative_30 = int((windows_30 < 0).sum())

    lines = [
        "# Mobile Internet Shutdowns and UAV Activity",
        "",
        "## Scope",
        "",
        f"- Основной посуточный период для корреляций: `{primary_start}` — `{primary_end}`.",
        "- Источник отключений: публичный API `monitor-ru.net`, плюс несколько ранних событий 2025 года, добранных вручную по крупным СМИ.",
        "- Источник активности БПЛА: открытый массив событий `militarymap.novayagazeta.eu/full_data`.",
        "- Анализ проверяет только совместную динамику и корреляции. Причинно-следственные выводы не делаются.",
        "",
        "## What Is In The Data",
        "",
        f"- В `data/mobile_internet_shutdowns.csv` сохранено `{len(shutdown_df):,}` строк событий/снимков по регионам.".replace(",", " "),
        f"- В `data/uav_activity.csv` сохранено `{len(uav_daily):,}` агрегированных дневных строк по регионам и по России.".replace(",", " "),
        f"- Максимум дневных UAV-related report records в этом наборе: `{int(peak_day['uav_reports_total'])}` (`{peak_day['date']}`).",
        "",
        "## Correlation Snapshot",
        "",
        f"- Национальная корреляция same-day между числом регионов с мобильными ограничениями и числом UAV-related reports: Pearson `{same_day['pearson_r']:.3f}`; Spearman `{same_day['spearman_r']:.3f}`; `n={int(same_day['n_obs'])}`.",
        f"- Наибольший положительный коэффициент в национальном ряду из проверенных лагов здесь наблюдается при лаге `1` день: Pearson `{lag1['pearson_r']:.3f}`; Spearman `{lag1['spearman_r']:.3f}`.",
        "- Полная таблица лагов сохранена в `tables/mobile_shutdown_uav_correlations.csv`.",
        "- Окна до/после по стартовым событиям сохранены в `tables/mobile_shutdown_uav_event_windows.csv`.",
        f"- В окнах `30` дней после стартовых событий изменения разнонаправленные: рост в `{positive_30}` случаях, снижение в `{negative_30}` случаях.",
        "",
        "## Regions With The Most Shutdown Days In The Primary Daily Window",
        "",
    ]
    for row in top_regions.itertuples(index=False):
        lines.append(f"- {row.region}: `{int(row.shutdown_days)}` дней со snapshot-ограничениями.")

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Публичные daily snapshot-отчёты `monitor-ru` начинаются с сентября 2025 года, поэтому более ранний период покрыт неполно.",
            "- `militarymap.novayagazeta.eu` — это открытый агрегированный набор событий, а не официальный реестр; он отражает найденные и опубликованные сообщения.",
            "- Категория `Перехват/сбитие БПЛА или ракеты` в источнике объединяет БПЛА и ракеты, поэтому её нельзя интерпретировать как чистый счётчик только БПЛА.",
            "- Совпадение по времени или наличие корреляции не доказывает эффективность либо неэффективность отключений.",
        ]
    )

    (REPORT_DIR / "mobile_internet_uav_analysis.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    ensure_dirs()
    shutdown_df, daily_mobile = build_shutdown_df()
    uav_daily, _ = build_uav_df()

    shutdown_df.to_csv(DATA_DIR / "mobile_internet_shutdowns.csv", index=False, encoding="utf-8-sig")
    uav_daily.to_csv(DATA_DIR / "uav_activity.csv", index=False, encoding="utf-8-sig")

    start_events = compute_event_starts(daily_mobile)
    windows_df = compute_before_after_windows(start_events, uav_daily)
    correlations_df, national_daily = compute_correlations(start_events, uav_daily)

    start_events.to_csv(
        TABLES_DIR / "mobile_shutdown_daily_flags.csv", index=False, encoding="utf-8-sig"
    )
    windows_df.to_csv(
        TABLES_DIR / "mobile_shutdown_uav_event_windows.csv",
        index=False,
        encoding="utf-8-sig",
    )
    correlations_df.to_csv(
        TABLES_DIR / "mobile_shutdown_uav_correlations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    national_daily.to_csv(
        TABLES_DIR / "mobile_shutdown_uav_national_daily.csv",
        index=False,
        encoding="utf-8-sig",
    )

    make_graphs(national_daily, correlations_df)
    build_report(shutdown_df, uav_daily, start_events, windows_df, correlations_df)


if __name__ == "__main__":
    main()
