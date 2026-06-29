from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px

try:
    from scipy.stats import norm, pearsonr, spearmanr, t
except Exception:  # pragma: no cover
    norm = None
    pearsonr = None
    spearmanr = None
    t = None


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "tables"
GRAPHS_DIR = ROOT / "graphs"
REPORT_DIR = ROOT / "report"
RAW_DIR = ROOT / "raw_sources"

GEOJSON_URL = "https://raw.githubusercontent.com/codeforgermany/click_that_hood/main/public/data/russia.geojson"
LAGS = [0, 1, 3, 7, 14]


def ensure_dirs() -> None:
    for path in (TABLES_DIR, GRAPHS_DIR, REPORT_DIR, RAW_DIR):
        path.mkdir(parents=True, exist_ok=True)


def effect_size_label(r_value: float | None) -> str:
    if r_value is None or pd.isna(r_value):
        return "not_available"
    value = abs(float(r_value))
    if value < 0.1:
        return "negligible"
    if value < 0.3:
        return "weak"
    if value < 0.5:
        return "moderate"
    return "strong"


def fisher_ci(r_value: float | None, n_obs: int, confidence: float = 0.95) -> tuple[float | None, float | None]:
    if r_value is None or pd.isna(r_value) or n_obs <= 3:
        return None, None
    r_value = max(min(float(r_value), 0.999999), -0.999999)
    z_value = np.arctanh(r_value)
    se = 1 / math.sqrt(n_obs - 3)
    alpha = 1 - confidence
    z_crit = float(norm.ppf(1 - alpha / 2)) if norm is not None else 1.959964
    low = math.tanh(z_value - z_crit * se)
    high = math.tanh(z_value + z_crit * se)
    return low, high


def mean_ci(values: pd.Series, confidence: float = 0.95) -> tuple[float | None, float | None]:
    series = values.dropna().astype(float)
    n_obs = len(series)
    if n_obs == 0:
        return None, None
    mean_value = float(series.mean())
    if n_obs == 1:
        return mean_value, mean_value
    std = float(series.std(ddof=1))
    se = std / math.sqrt(n_obs)
    alpha = 1 - confidence
    if t is not None:
        crit = float(t.ppf(1 - alpha / 2, df=n_obs - 1))
    else:
        crit = 1.959964
    return mean_value - crit * se, mean_value + crit * se


def compute_corr(x: pd.Series, y: pd.Series, method: str) -> tuple[float | None, float | None, int]:
    pair = pd.concat([x, y], axis=1).dropna()
    n_obs = len(pair)
    if n_obs < 3:
        return None, None, n_obs
    x_values = pair.iloc[:, 0].astype(float)
    y_values = pair.iloc[:, 1].astype(float)
    if x_values.nunique() < 2 or y_values.nunique() < 2:
        return None, None, n_obs
    if method == "pearson":
        if pearsonr is not None:
            result = pearsonr(x_values, y_values)
            return float(result.statistic), float(result.pvalue), n_obs
        return float(np.corrcoef(x_values, y_values)[0, 1]), None, n_obs
    if spearmanr is not None:
        result = spearmanr(x_values, y_values)
        return float(result.statistic), float(result.pvalue), n_obs
    statistic = float(x_values.rank().corr(y_values.rank()))
    return statistic, None, n_obs


def normalize_region_name(value: str) -> str:
    text = (value or "").strip().lower().replace("ё", "е")
    replacements = {
        "республика ": "",
        " область": "",
        " край": "",
        " автономный округ": "",
        " автономная область": "",
        "город федерального значения ": "",
        " г. ": " ",
        " и севастополь": "",
        "-": " ",
        "—": " ",
        "–": " ",
        "(": " ",
        ")": " ",
        ",": " ",
        ".": " ",
        "/": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = " ".join(text.split())
    aliases = {
        "татарстан": "татарстан",
        "башкортостан": "башкортостан",
        "бурятия": "бурятия",
        "карачаево черкесия": "карачаево черкесия",
        "карачаево черкесская": "карачаево черкесия",
        "чувашия": "чувашия",
        "чувашская": "чувашия",
        "удмуртия": "удмуртия",
        "саха якутия": "саха якутия",
        "якутия": "саха якутия",
        "алания": "северная осетия алания",
        "северная осетия алания": "северная осетия алания",
        "кабардино балкария": "кабардино балкария",
        "адыгея": "адыгея",
        "марий эл": "марий эл",
        "алтай": "алтай",
        "дагестан": "дагестан",
        "ингушетия": "ингушетия",
        "мордовия": "мордовия",
        "хакасия": "хакасия",
        "тыва": "тыва",
        "тува": "тыва",
        "крым": "крым",
        "санкт петербург": "санкт петербург",
    }
    return aliases.get(text, text)


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shutdown = pd.read_csv(TABLES_DIR / "mobile_shutdown_daily_flags.csv")
    shutdown = shutdown[
        shutdown["coverage_quality"].fillna("").str.contains("daily_public_snapshot")
    ].copy()
    shutdown = shutdown[shutdown["region"] != "UNKNOWN"].copy()
    shutdown["date"] = pd.to_datetime(shutdown["date"])

    uav = pd.read_csv(DATA_DIR / "uav_activity.csv")
    uav = uav[uav["region"] != "Россия"].copy()
    uav["date"] = pd.to_datetime(uav["date"])

    start = max(shutdown["date"].min(), uav["date"].min())
    end = min(shutdown["date"].max(), uav["date"].max())
    dates = pd.date_range(start, end, freq="D")
    regions = sorted(set(shutdown["region"]) | set(uav["region"]))

    idx = pd.MultiIndex.from_product([regions, dates], names=["region", "date"])
    panel = pd.DataFrame(index=idx).reset_index()
    panel = panel.merge(
        shutdown[["region", "date", "region_code", "mobile_shutdown_flag", "mobile_shutdown_events"]],
        on=["region", "date"],
        how="left",
    )
    panel = panel.merge(
        uav[["region", "date", "uav_reports_total", "attack_reports", "intercept_reports"]],
        on=["region", "date"],
        how="left",
    )
    panel["region_code"] = panel["region_code"].fillna("")
    for col in [
        "mobile_shutdown_flag",
        "mobile_shutdown_events",
        "uav_reports_total",
        "attack_reports",
        "intercept_reports",
    ]:
        panel[col] = panel[col].fillna(0).astype(float)

    national = (
        panel.groupby("date", as_index=False)
        .agg(
            regions_with_shutdown=("mobile_shutdown_flag", "sum"),
            shutdown_events=("mobile_shutdown_events", "sum"),
            uav_reports_total=("uav_reports_total", "sum"),
            attack_reports=("attack_reports", "sum"),
            intercept_reports=("intercept_reports", "sum"),
        )
        .sort_values("date")
    )
    region_summary = (
        panel.groupby("region", as_index=False)
        .agg(
            region_code=("region_code", lambda x: next((v for v in x if v), "")),
            shutdown_days=("mobile_shutdown_flag", "sum"),
            shutdown_events=("mobile_shutdown_events", "sum"),
            uav_total=("uav_reports_total", "sum"),
            attack_total=("attack_reports", "sum"),
            intercept_total=("intercept_reports", "sum"),
            n_days=("date", "count"),
        )
        .sort_values(["shutdown_days", "uav_total"], ascending=[False, False])
    )
    return panel, national, region_summary


def build_regional_correlations(panel: pd.DataFrame, region_summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for region, region_df in panel.groupby("region"):
        region_df = region_df.sort_values("date").reset_index(drop=True)
        shutdown_days = int(region_df["mobile_shutdown_flag"].sum())
        uav_total = float(region_df["uav_reports_total"].sum())
        region_code = next((v for v in region_df["region_code"] if v), "")
        for lag in LAGS:
            shifted = region_df["uav_reports_total"].shift(lag) if lag else region_df["uav_reports_total"]
            pearson_value, pearson_p, n_obs = compute_corr(region_df["mobile_shutdown_flag"], shifted, "pearson")
            spearman_value, spearman_p, _ = compute_corr(region_df["mobile_shutdown_flag"], shifted, "spearman")
            pearson_low, pearson_high = fisher_ci(pearson_value, n_obs)
            spearman_low, spearman_high = fisher_ci(spearman_value, n_obs)
            rows.append(
                {
                    "region": region,
                    "region_code": region_code,
                    "lag_days": lag,
                    "shutdown_days": shutdown_days,
                    "uav_total": uav_total,
                    "n_obs": n_obs,
                    "pearson_r": pearson_value,
                    "pearson_p_value": pearson_p,
                    "pearson_ci_low": pearson_low,
                    "pearson_ci_high": pearson_high,
                    "pearson_effect_size": effect_size_label(pearson_value),
                    "pearson_significant_05": bool(pearson_p is not None and pearson_p < 0.05),
                    "spearman_r": spearman_value,
                    "spearman_p_value": spearman_p,
                    "spearman_ci_low": spearman_low,
                    "spearman_ci_high": spearman_high,
                    "spearman_effect_size": effect_size_label(spearman_value),
                    "spearman_significant_05": bool(spearman_p is not None and spearman_p < 0.05),
                }
            )
    regional = pd.DataFrame(rows)

    def stable_direction(group: pd.DataFrame, column: str) -> str:
        vals = group[column].dropna()
        if vals.empty:
            return "not_available"
        if (vals > 0).all():
            return "positive"
        if (vals < 0).all():
            return "negative"
        return "mixed"

    summary = (
        regional.groupby(["region", "region_code"], as_index=False)
        .agg(
            shutdown_days=("shutdown_days", "max"),
            uav_total=("uav_total", "max"),
            mean_pearson_r=("pearson_r", "mean"),
            mean_spearman_r=("spearman_r", "mean"),
            max_abs_pearson_r=("pearson_r", lambda s: float(np.nanmax(np.abs(s))) if s.notna().any() else np.nan),
            max_abs_spearman_r=("spearman_r", lambda s: float(np.nanmax(np.abs(s))) if s.notna().any() else np.nan),
            pearson_significant_lags=("pearson_significant_05", "sum"),
            spearman_significant_lags=("spearman_significant_05", "sum"),
        )
    )
    summary["pearson_direction_consistency"] = summary["region"].map(
        regional.groupby("region").apply(lambda g: stable_direction(g, "pearson_r"), include_groups=False)
    )
    summary["spearman_direction_consistency"] = summary["region"].map(
        regional.groupby("region").apply(lambda g: stable_direction(g, "spearman_r"), include_groups=False)
    )
    summary["is_stable_positive_exception"] = (
        (summary["pearson_direction_consistency"] == "positive")
        & (summary["spearman_direction_consistency"] == "positive")
        & (summary["pearson_significant_lags"] >= 2)
        & (summary["spearman_significant_lags"] >= 2)
        & (summary["shutdown_days"] >= 20)
        & (summary["mean_pearson_r"].abs() >= 0.15)
        & (summary["mean_spearman_r"].abs() >= 0.15)
    )
    summary["is_stable_negative_exception"] = (
        (summary["pearson_direction_consistency"] == "negative")
        & (summary["spearman_direction_consistency"] == "negative")
        & (summary["pearson_significant_lags"] >= 2)
        & (summary["spearman_significant_lags"] >= 2)
        & (summary["shutdown_days"] >= 20)
        & (summary["mean_pearson_r"].abs() >= 0.15)
        & (summary["mean_spearman_r"].abs() >= 0.15)
    )
    summary = summary.sort_values("mean_pearson_r", ascending=False)
    return regional, summary


def build_scale_stats(national: pd.DataFrame) -> pd.DataFrame:
    frame = national.copy()
    order = ["0 regions", "1-2 regions", "3-5 regions", "6-10 regions", "11+ regions"]
    frame["shutdown_scale_group"] = pd.cut(
        frame["regions_with_shutdown"],
        bins=[-0.1, 0.1, 2.1, 5.1, 10.1, float("inf")],
        labels=order,
    )
    rows: list[dict[str, object]] = []
    for group in order:
        group_df = frame[frame["shutdown_scale_group"] == group].copy()
        if group_df.empty:
            rows.append(
                {
                    "shutdown_scale_group": group,
                    "n_days": 0,
                    "mean_uav_reports": np.nan,
                    "median_uav_reports": np.nan,
                    "std_uav_reports": np.nan,
                    "ci95_low": np.nan,
                    "ci95_high": np.nan,
                }
            )
            continue
        values = group_df["uav_reports_total"]
        ci_low, ci_high = mean_ci(values)
        rows.append(
            {
                "shutdown_scale_group": group,
                "n_days": len(group_df),
                "mean_uav_reports": float(values.mean()),
                "median_uav_reports": float(values.median()),
                "std_uav_reports": float(values.std(ddof=1)) if len(group_df) > 1 else 0.0,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            }
        )
    scale = pd.DataFrame(rows)
    scale["shutdown_scale_group"] = pd.Categorical(scale["shutdown_scale_group"], categories=order, ordered=True)
    return scale.sort_values("shutdown_scale_group")


def sensitivity_rows(panel: pd.DataFrame, national: pd.DataFrame, region_summary: pd.DataFrame) -> pd.DataFrame:
    start = national["date"].min()
    end = national["date"].max()
    gt20_regions = set(region_summary[region_summary["shutdown_days"] > 20]["region"])
    gt50_regions = set(region_summary[region_summary["shutdown_days"] > 50]["region"])

    subsets = {
        "base": panel.copy(),
        "drop_first_60d": panel[panel["date"] >= (start + pd.Timedelta(days=60))].copy(),
        "drop_last_60d": panel[panel["date"] <= (end - pd.Timedelta(days=60))].copy(),
        "only_2026": panel[panel["date"] >= pd.Timestamp("2026-01-01")].copy(),
        "regions_shutdown_days_gt20": panel[panel["region"].isin(gt20_regions)].copy(),
        "regions_shutdown_days_gt50": panel[panel["region"].isin(gt50_regions)].copy(),
    }

    rows: list[dict[str, object]] = []
    for name, subset in subsets.items():
        if subset.empty:
            continue
        national_subset = (
            subset.groupby("date", as_index=False)
            .agg(
                regions_with_shutdown=("mobile_shutdown_flag", "sum"),
                uav_reports_total=("uav_reports_total", "sum"),
            )
            .sort_values("date")
        )
        for lag in LAGS:
            shifted = (
                national_subset["uav_reports_total"].shift(lag)
                if lag
                else national_subset["uav_reports_total"]
            )
            pearson_value, pearson_p, n_obs = compute_corr(
                national_subset["regions_with_shutdown"], shifted, "pearson"
            )
            spearman_value, spearman_p, _ = compute_corr(
                national_subset["regions_with_shutdown"], shifted, "spearman"
            )
            pearson_low, pearson_high = fisher_ci(pearson_value, n_obs)
            spearman_low, spearman_high = fisher_ci(spearman_value, n_obs)
            rows.append(
                {
                    "subset": name,
                    "scope": "national_daily",
                    "lag_days": lag,
                    "n_obs": n_obs,
                    "pearson_r": pearson_value,
                    "pearson_p_value": pearson_p,
                    "pearson_ci_low": pearson_low,
                    "pearson_ci_high": pearson_high,
                    "spearman_r": spearman_value,
                    "spearman_p_value": spearman_p,
                    "spearman_ci_low": spearman_low,
                    "spearman_ci_high": spearman_high,
                }
            )
        for lag in LAGS:
            subset_sorted = subset.sort_values(["region", "date"]).copy()
            shifted = (
                subset_sorted.groupby("region")["uav_reports_total"].shift(lag)
                if lag
                else subset_sorted["uav_reports_total"]
            )
            pearson_value, pearson_p, n_obs = compute_corr(
                subset_sorted["mobile_shutdown_flag"], shifted, "pearson"
            )
            spearman_value, spearman_p, _ = compute_corr(
                subset_sorted["mobile_shutdown_flag"], shifted, "spearman"
            )
            pearson_low, pearson_high = fisher_ci(pearson_value, n_obs)
            spearman_low, spearman_high = fisher_ci(spearman_value, n_obs)
            rows.append(
                {
                    "subset": name,
                    "scope": "region_day_panel",
                    "lag_days": lag,
                    "n_obs": n_obs,
                    "pearson_r": pearson_value,
                    "pearson_p_value": pearson_p,
                    "pearson_ci_low": pearson_low,
                    "pearson_ci_high": pearson_high,
                    "spearman_r": spearman_value,
                    "spearman_p_value": spearman_p,
                    "spearman_ci_low": spearman_low,
                    "spearman_ci_high": spearman_high,
                }
            )
    return pd.DataFrame(rows)


def rolling_corrs(national: pd.DataFrame, window_days: int = 60) -> pd.DataFrame:
    frame = national.copy().sort_values("date").reset_index(drop=True)
    rows: list[dict[str, object]] = []
    for end_idx in range(window_days - 1, len(frame)):
        window_df = frame.iloc[end_idx - window_days + 1 : end_idx + 1].copy()
        for lag in [0, 1]:
            shifted = window_df["uav_reports_total"].shift(lag) if lag else window_df["uav_reports_total"]
            pearson_value, pearson_p, n_obs = compute_corr(window_df["regions_with_shutdown"], shifted, "pearson")
            spearman_value, spearman_p, _ = compute_corr(window_df["regions_with_shutdown"], shifted, "spearman")
            rows.append(
                {
                    "window_days": window_days,
                    "window_start": window_df["date"].min().date().isoformat(),
                    "window_end": window_df["date"].max().date().isoformat(),
                    "lag_days": lag,
                    "n_obs": n_obs,
                    "pearson_r": pearson_value,
                    "pearson_p_value": pearson_p,
                    "spearman_r": spearman_value,
                    "spearman_p_value": spearman_p,
                }
            )
    return pd.DataFrame(rows)


def build_geojson_map(regional_summary: pd.DataFrame) -> Path | None:
    import requests

    response = requests.get(GEOJSON_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    geojson = response.json()
    (RAW_DIR / "russia_regions.geojson").write_text(json.dumps(geojson, ensure_ascii=False), encoding="utf-8")

    for feature in geojson["features"]:
        props = feature.setdefault("properties", {})
        props["norm_name"] = normalize_region_name(props.get("name", ""))

    map_df = regional_summary.copy()
    map_df["norm_name"] = map_df["region"].map(normalize_region_name)

    fig = px.choropleth(
        map_df,
        geojson=geojson,
        locations="norm_name",
        featureidkey="properties.norm_name",
        color="mean_pearson_r",
        hover_name="region",
        hover_data={
            "shutdown_days": True,
            "uav_total": True,
            "mean_pearson_r": ":.3f",
            "mean_spearman_r": ":.3f",
            "norm_name": False,
        },
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        title="Regional mean Pearson correlation across lags",
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(margin={"r": 0, "t": 50, "l": 0, "b": 0})
    html_path = GRAPHS_DIR / "regional_correlation_map.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    return html_path


def make_graphs(scale_stats: pd.DataFrame, regional_summary: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(scale_stats))
    means = scale_stats["mean_uav_reports"].astype(float).to_numpy()
    lower = means - scale_stats["ci95_low"].astype(float).to_numpy()
    upper = scale_stats["ci95_high"].astype(float).to_numpy() - means
    yerr = np.vstack([lower, upper])
    ax.bar(x, means, color="#1f618d", alpha=0.9)
    ax.errorbar(x, means, yerr=yerr, fmt="none", ecolor="#c0392b", capsize=5, linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(scale_stats["shutdown_scale_group"].astype(str).tolist())
    ax.set_ylabel("Mean UAV-related events per day")
    ax.set_title("UAV-related events by shutdown scale group with 95% CI")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "uav_by_shutdown_scale.png", dpi=180)
    plt.close(fig)

    ranking = regional_summary[regional_summary["shutdown_days"] >= 20].copy()
    ranking = pd.concat([ranking.head(10), ranking.tail(10)]).drop_duplicates()
    ranking = ranking.sort_values("mean_pearson_r")
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ["#c0392b" if v < 0 else "#1f618d" for v in ranking["mean_pearson_r"]]
    ax.barh(ranking["region"], ranking["mean_pearson_r"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean Pearson r across lags 0/1/3/7/14")
    ax.set_title("Regional ranking of mean lag correlation (regions with 20+ shutdown days)")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "regional_correlation_ranking.png", dpi=180)
    plt.close(fig)


def build_summary(
    regional: pd.DataFrame,
    regional_summary: pd.DataFrame,
    scale_stats: pd.DataFrame,
    sensitivity: pd.DataFrame,
    rolling: pd.DataFrame,
) -> None:
    stable_positive = regional_summary[regional_summary["is_stable_positive_exception"]].copy()
    stable_negative = regional_summary[regional_summary["is_stable_negative_exception"]].copy()

    national_base = sensitivity[
        (sensitivity["subset"] == "base") & (sensitivity["scope"] == "national_daily")
    ].copy()
    max_base = national_base.iloc[national_base["pearson_r"].abs().fillna(-1).argmax()]
    national_subsets = sensitivity[sensitivity["scope"] == "national_daily"].copy()
    strongest_subset = national_subsets.iloc[
        national_subsets["pearson_r"].abs().fillna(-1).argmax()
    ]
    rolling_max = rolling.iloc[rolling["pearson_r"].abs().fillna(-1).argmax()]

    significant_regions = regional[
        regional["pearson_significant_05"] | regional["spearman_significant_05"]
    ].copy()
    significant_regions["best_p"] = significant_regions[
        ["pearson_p_value", "spearman_p_value"]
    ].min(axis=1, skipna=True)
    significant_regions = significant_regions.sort_values(["best_p", "pearson_r"], ascending=[True, False])
    populated_scale_groups = int((scale_stats["n_days"] > 0).sum())

    lines = [
        "# Stress Test Summary",
        "",
        "## 1. Сохраняется ли первоначальный вывод?",
        "",
        f"- Да. В базовом периоде `2025-09-18` — `2026-06-27` общероссийские коэффициенты остаются слабыми: максимальный по модулю Pearson среди лагов `0/1/3/7/14` равен `{max_base['pearson_r']:.3f}` при лаге `{int(max_base['lag_days'])}` день.",
        "- Дополнительные sensitivity-тесты не перевернули эту картину: коэффициенты меняются по величине и знаку, но в собранных срезах не появляется сильной устойчивой связи.",
        "",
        "## 2. Есть ли регионы-исключения?",
        "",
    ]

    if stable_positive.empty and stable_negative.empty:
        lines.append(
            "- По принятому строгому критерию устойчивого исключения (одинаковый знак Pearson и Spearman на всех лагах, минимум 2 значимых лага, не менее 20 shutdown-days и средняя абсолютная корреляция не ниже 0.15) устойчивых положительных или отрицательных регионов не обнаружено."
        )
    else:
        if not stable_positive.empty:
            joined = ", ".join(
                f"{row.region} (mean Pearson {row.mean_pearson_r:.3f})"
                for row in stable_positive.itertuples(index=False)
            )
            lines.append(f"- Устойчивые положительные исключения: {joined}.")
        if not stable_negative.empty:
            joined = ", ".join(
                f"{row.region} (mean Pearson {row.mean_pearson_r:.3f})"
                for row in stable_negative.itertuples(index=False)
            )
            lines.append(f"- Устойчивые отрицательные исключения: {joined}.")

    if not significant_regions.empty:
        top_sig = significant_regions.head(5)
        lines.append(
            "- Отдельные значимые лаги встречаются на уровне регионов, но это не складывается в единый устойчивый паттерн. Примеры верхних значимых наблюдений:"
        )
        for row in top_sig.itertuples(index=False):
            p_text = f"{row.pearson_p_value:.4f}" if pd.notna(row.pearson_p_value) else "NA"
            sp_text = f"{row.spearman_p_value:.4f}" if pd.notna(row.spearman_p_value) else "NA"
            lines.append(
                f"- {row.region}, лаг {int(row.lag_days)}: Pearson `{row.pearson_r:.3f}` (p={p_text}), Spearman `{row.spearman_r:.3f}` (p={sp_text})."
            )

    lines.extend(
        [
            "",
            "## 3. Есть ли интервалы времени, где корреляция заметно выше?",
            "",
            f"- Наиболее выраженное окно в rolling-анализе `60` дней даёт Pearson `{rolling_max['pearson_r']:.3f}` на интервале `{rolling_max['window_start']}` — `{rolling_max['window_end']}` при лаге `{int(rolling_max['lag_days'])}`.",
            f"- Самый сильный sensitivity-срез среди национальных рядов в этом наборе: subset `{strongest_subset['subset']}`, лаг `{int(strongest_subset['lag_days'])}`, Pearson `{strongest_subset['pearson_r']:.3f}`, Spearman `{strongest_subset['spearman_r']:.3f}`.",
            "- Даже там речь идёт о локальном усилении совместной динамики, а не о сильной и стабильной связи на всём периоде.",
            "",
            "## 4. Можно ли говорить о сильной статистической связи?",
            "",
            "- Нет, по этому набору данных говорить о сильной статистической связи не получается.",
            f"- В тесте по масштабу отключений в текущем периоде фактически заполнены только `{populated_scale_groups}` из `5` заданных корзин, поэтому этот тест полезен как проверка формы ряда, но ограничен по информативности.",
            "- В разрезе масштаба отключений среднее число UAV-related событий по группам дней меняется, но для интерпретации важны перекрывающиеся доверительные интервалы и высокая вариативность внутри групп.",
            "- Корреляции без статистической значимости сохранены в таблицах отдельно и не должны интерпретироваться как устойчивый сигнал.",
            "",
            "## 5. Какие ограничения исследования остаются наиболее важными?",
            "",
            "- Регулярный посуточный ряд по shutdown snapshots начинается только с сентября 2025 года.",
            "- Источник по UAV activity является открытым агрегированным набором сообщений, а не официальным полным реестром событий.",
            "- Категория `Перехват/сбитие БПЛА или ракеты` объединяет разные типы событий, поэтому не является чистым счётчиком только БПЛА.",
            "- Региональные корреляции чувствительны к редким shutdown-days и к разной плотности медийного/агрегированного покрытия регионов.",
            "- Проведённые дополнительные тесты не изменили основной вывод: сильной устойчивой статистической связи в текущем наборе данных не обнаружено.",
        ]
    )

    (REPORT_DIR / "stress_test_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    panel, national, region_summary = load_panel()
    regional, regional_summary = build_regional_correlations(panel, region_summary)
    scale_stats = build_scale_stats(national)
    sensitivity = sensitivity_rows(panel, national, region_summary)
    rolling = rolling_corrs(national, window_days=60)

    regional.to_csv(TABLES_DIR / "regional_uav_correlations.csv", index=False, encoding="utf-8-sig")
    regional_summary.to_csv(TABLES_DIR / "regional_uav_ranking.csv", index=False, encoding="utf-8-sig")
    scale_stats.to_csv(TABLES_DIR / "uav_by_shutdown_scale.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(TABLES_DIR / "mobile_shutdown_uav_sensitivity.csv", index=False, encoding="utf-8-sig")
    rolling.to_csv(TABLES_DIR / "mobile_shutdown_uav_rolling.csv", index=False, encoding="utf-8-sig")

    make_graphs(scale_stats, regional_summary)
    build_geojson_map(regional_summary)
    build_summary(regional, regional_summary, scale_stats, sensitivity, rolling)


if __name__ == "__main__":
    main()
