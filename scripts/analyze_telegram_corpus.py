from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:  # pragma: no cover
    pearsonr = None
    spearmanr = None


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "tables"
REPORT_DIR = ROOT / "report"

DEFAULT_START = "2025-09-18"
DEFAULT_END = "2026-06-27"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--permutation-samples", type=int, default=1000)
    parser.add_argument("--rolling-windows", default="30,60,90")
    parser.add_argument("--weight-views", type=float, default=1.0)
    parser.add_argument("--weight-reactions", type=float, default=1.0)
    parser.add_argument("--weight-comments", type=float, default=1.0)
    parser.add_argument("--weight-reposts", type=float, default=1.0)
    parser.add_argument("--norm-method", choices=["zscore", "minmax"], default="zscore")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def correlation(x: pd.Series, y: pd.Series, method: str) -> tuple[float | None, float | None, int]:
    pair = pd.concat([x, y], axis=1).dropna()
    n_obs = len(pair)
    if n_obs < 3:
        return None, None, n_obs
    x_val = pair.iloc[:, 0].astype(float)
    y_val = pair.iloc[:, 1].astype(float)
    if x_val.nunique() < 2 or y_val.nunique() < 2:
        return None, None, n_obs
    if method == "pearson":
        if pearsonr is not None:
            result = pearsonr(x_val, y_val)
            return float(result.statistic), float(result.pvalue), n_obs
        return float(np.corrcoef(x_val, y_val)[0, 1]), None, n_obs
    if spearmanr is not None:
        result = spearmanr(x_val, y_val)
        return float(result.statistic), float(result.pvalue), n_obs
    return float(x_val.rank().corr(y_val.rank())), None, n_obs


def bootstrap_ci(
    x: pd.Series,
    y: pd.Series,
    method: str,
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    pair = pd.concat([x, y], axis=1).dropna().astype(float)
    n_obs = len(pair)
    if n_obs < 5:
        return None, None
    rng = np.random.default_rng(seed)
    values = []
    x_val = pair.iloc[:, 0].to_numpy()
    y_val = pair.iloc[:, 1].to_numpy()
    for _ in range(samples):
        idx = rng.integers(0, n_obs, n_obs)
        xs = x_val[idx]
        ys = y_val[idx]
        if np.unique(xs).size < 2 or np.unique(ys).size < 2:
            continue
        if method == "pearson":
            values.append(float(np.corrcoef(xs, ys)[0, 1]))
        else:
            values.append(float(pd.Series(xs).rank().corr(pd.Series(ys).rank())))
    if not values:
        return None, None
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def permutation_pvalue(
    x: pd.Series,
    y: pd.Series,
    method: str,
    samples: int,
    seed: int,
) -> float | None:
    pair = pd.concat([x, y], axis=1).dropna().astype(float)
    n_obs = len(pair)
    if n_obs < 5:
        return None
    if method == "pearson":
        observed = float(np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1])
    else:
        observed = float(pair.iloc[:, 0].rank().corr(pair.iloc[:, 1].rank()))
    rng = np.random.default_rng(seed)
    larger = 0
    y_val = pair.iloc[:, 1].to_numpy()
    x_val = pair.iloc[:, 0].to_numpy()
    for _ in range(samples):
        perm = rng.permutation(y_val)
        if method == "pearson":
            stat = float(np.corrcoef(x_val, perm)[0, 1])
        else:
            stat = float(pd.Series(x_val).rank().corr(pd.Series(perm).rank()))
        if abs(stat) >= abs(observed):
            larger += 1
    return (larger + 1) / (samples + 1)


def normalize_series(series: pd.Series, method: str) -> pd.Series:
    values = series.astype(float).fillna(0.0)
    if method == "minmax":
        low = values.min()
        high = values.max()
        if high == low:
            return values * 0.0
        return (values - low) / (high - low)
    std = values.std(ddof=0)
    if std == 0 or pd.isna(std):
        return values * 0.0
    return (values - values.mean()) / std


def load_posts(start: str, end: str) -> pd.DataFrame:
    posts = pd.read_csv(DATA_DIR / "telegram_posts.csv", parse_dates=["datetime_msk"])
    posts["date"] = pd.to_datetime(posts["date"])
    mask = (posts["date"] >= pd.Timestamp(start)) & (posts["date"] <= pd.Timestamp(end))
    posts = posts[mask].copy()
    numeric_cols = ["views", "forwards", "comments_count", "reactions_total"]
    for col in numeric_cols:
        posts[col] = pd.to_numeric(posts[col], errors="coerce")
    return posts


def daily_template(start: str, end: str) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame({"date": dates})


def build_daily_series(posts: pd.DataFrame, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = daily_template(start, end)

    uav = posts[posts["has_uav_keywords"]].copy()
    uav_daily = (
        uav.groupby("date", as_index=False)
        .agg(
            uav_post_count=("post_id", "count"),
            uav_views_sum=("views", "sum"),
            uav_reactions_sum=("reactions_total", "sum"),
            uav_comments_sum=("comments_count", "sum"),
            uav_reposts_sum=("forwards", "sum"),
        )
    )
    uav_daily["uav_avg_reactions_per_post"] = np.where(
        uav_daily["uav_post_count"] > 0,
        uav_daily["uav_reactions_sum"] / uav_daily["uav_post_count"],
        np.nan,
    )
    uav_daily = base.merge(uav_daily, on="date", how="left").fillna(0)

    shutdown = posts[posts["has_shutdown_keywords"]].copy()
    shutdown_daily = (
        shutdown.groupby("date", as_index=False)
        .agg(
            shutdown_post_count=("post_id", "count"),
            shutdown_views_sum=("views", "sum"),
            shutdown_reactions_sum=("reactions_total", "sum"),
            shutdown_comments_sum=("comments_count", "sum"),
            shutdown_reposts_sum=("forwards", "sum"),
        )
    )
    shutdown_daily = base.merge(shutdown_daily, on="date", how="left").fillna(0)

    return base, uav_daily, shutdown_daily


def build_reaction_index(
    uav_daily: pd.DataFrame,
    norm_method: str,
    weights: dict[str, float],
) -> pd.DataFrame:
    frame = uav_daily.copy()
    frame["views_norm"] = normalize_series(np.log1p(frame["uav_views_sum"]), norm_method)
    frame["reactions_norm"] = normalize_series(np.log1p(frame["uav_reactions_sum"]), norm_method)
    frame["comments_norm"] = normalize_series(np.log1p(frame["uav_comments_sum"]), norm_method)
    frame["reposts_norm"] = normalize_series(np.log1p(frame["uav_reposts_sum"]), norm_method)
    denom = sum(weights.values()) or 1.0
    frame["reaction_index"] = (
        frame["views_norm"] * weights["views"]
        + frame["reactions_norm"] * weights["reactions"]
        + frame["comments_norm"] * weights["comments"]
        + frame["reposts_norm"] * weights["reposts"]
    ) / denom
    return frame[
        [
            "date",
            "views_norm",
            "reactions_norm",
            "comments_norm",
            "reposts_norm",
            "reaction_index",
        ]
    ]


def load_existing_series(start: str, end: str) -> pd.DataFrame:
    merged = daily_template(start, end)

    shutdowns = pd.read_csv(TABLES_DIR / "mobile_shutdown_uav_national_daily.csv", parse_dates=["date"])
    merged = merged.merge(shutdowns, on="date", how="left")

    trends = pd.read_csv(DATA_DIR / "google_trends_monthly.csv", parse_dates=["date"]).sort_values("date")
    keep = [col for col in ["VPN", "Telegram", "YouTube", "Discord", "Instagram"] if col in trends.columns]
    trends = trends.groupby("date", as_index=False)[keep].mean(numeric_only=True)
    daily = trends.set_index("date")[keep].resample("D").ffill().reset_index()
    merged = merged.merge(daily, on="date", how="left")
    return merged


def lagged_series(series: pd.Series, lag: int) -> pd.Series:
    return series.shift(lag)


def build_correlations(
    merged: pd.DataFrame,
    bootstrap_samples: int,
    permutation_samples: int,
    seed: int,
) -> pd.DataFrame:
    pairs = [
        ("regions_with_shutdown", "uav_post_count"),
        ("regions_with_shutdown", "shutdown_post_count"),
        ("regions_with_shutdown", "reaction_index"),
        ("uav_reports_total", "uav_post_count"),
        ("uav_reports_total", "reaction_index"),
        ("VPN", "shutdown_post_count"),
        ("Telegram", "uav_post_count"),
    ]
    rows: list[dict[str, object]] = []
    for left, right in pairs:
        if left not in merged.columns or right not in merged.columns:
            continue
        for lag in range(-14, 15):
            shifted = lagged_series(merged[right], lag)
            pearson_r_value, pearson_p_value, n_obs = correlation(merged[left], shifted, "pearson")
            spearman_r_value, spearman_p_value, _ = correlation(merged[left], shifted, "spearman")
            pearson_ci_low, pearson_ci_high = bootstrap_ci(merged[left], shifted, "pearson", bootstrap_samples, seed + lag + 1000)
            spearman_ci_low, spearman_ci_high = bootstrap_ci(merged[left], shifted, "spearman", bootstrap_samples, seed + lag + 2000)
            rows.append(
                {
                    "analysis_type": "lag_correlation",
                    "subset": "base",
                    "x_metric": left,
                    "y_metric": right,
                    "lag_days": lag,
                    "n_obs": n_obs,
                    "pearson_r": pearson_r_value,
                    "pearson_p_value": pearson_p_value,
                    "pearson_bootstrap_ci_low": pearson_ci_low,
                    "pearson_bootstrap_ci_high": pearson_ci_high,
                    "pearson_permutation_p_value": permutation_pvalue(merged[left], shifted, "pearson", permutation_samples, seed + lag + 3000),
                    "spearman_r": spearman_r_value,
                    "spearman_p_value": spearman_p_value,
                    "spearman_bootstrap_ci_low": spearman_ci_low,
                    "spearman_bootstrap_ci_high": spearman_ci_high,
                    "spearman_permutation_p_value": permutation_pvalue(merged[left], shifted, "spearman", permutation_samples, seed + lag + 4000),
                }
            )
    return pd.DataFrame(rows)


def build_rolling(merged: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    pairs = [
        ("regions_with_shutdown", "uav_post_count"),
        ("regions_with_shutdown", "reaction_index"),
        ("uav_reports_total", "uav_post_count"),
        ("uav_reports_total", "reaction_index"),
    ]
    rows: list[dict[str, object]] = []
    for window in windows:
        for left, right in pairs:
            if left not in merged.columns or right not in merged.columns:
                continue
            for lag in range(-14, 15):
                shifted = lagged_series(merged[right], lag)
                for idx in range(window - 1, len(merged)):
                    subset_x = merged[left].iloc[idx - window + 1 : idx + 1]
                    subset_y = shifted.iloc[idx - window + 1 : idx + 1]
                    pearson_r_value, pearson_p_value, n_obs = correlation(subset_x, subset_y, "pearson")
                    spearman_r_value, spearman_p_value, _ = correlation(subset_x, subset_y, "spearman")
                    rows.append(
                        {
                            "window_days": window,
                            "window_start": merged["date"].iloc[idx - window + 1].date().isoformat(),
                            "window_end": merged["date"].iloc[idx].date().isoformat(),
                            "x_metric": left,
                            "y_metric": right,
                            "lag_days": lag,
                            "n_obs": n_obs,
                            "pearson_r": pearson_r_value,
                            "pearson_p_value": pearson_p_value,
                            "spearman_r": spearman_r_value,
                            "spearman_p_value": spearman_p_value,
                        }
                    )
    return pd.DataFrame(rows)


def build_sensitivity(
    merged: pd.DataFrame,
    bootstrap_samples: int,
    permutation_samples: int,
    seed: int,
) -> pd.DataFrame:
    subsets = {
        "base": merged.copy(),
        "drop_first_30d": merged.iloc[30:].copy(),
        "drop_last_30d": merged.iloc[:-30].copy(),
        "high_shutdown_days_only": merged[merged["regions_with_shutdown"].fillna(0) >= merged["regions_with_shutdown"].fillna(0).median()].copy(),
        "uav_post_days_only": merged[merged["uav_post_count"].fillna(0) > 0].copy(),
    }
    rows: list[dict[str, object]] = []
    for subset_name, frame in subsets.items():
        if frame.empty:
            continue
        for left, right in [("regions_with_shutdown", "uav_post_count"), ("regions_with_shutdown", "reaction_index")]:
            for lag in [0, 1, 3, 7, 14]:
                shifted = lagged_series(frame[right], lag)
                pearson_r_value, pearson_p_value, n_obs = correlation(frame[left], shifted, "pearson")
                spearman_r_value, spearman_p_value, _ = correlation(frame[left], shifted, "spearman")
                rows.append(
                    {
                        "analysis_type": "sensitivity",
                        "subset": subset_name,
                        "x_metric": left,
                        "y_metric": right,
                        "lag_days": lag,
                        "n_obs": n_obs,
                        "pearson_r": pearson_r_value,
                        "pearson_p_value": pearson_p_value,
                        "pearson_bootstrap_ci_low": bootstrap_ci(frame[left], shifted, "pearson", bootstrap_samples, seed + lag + 5000)[0],
                        "pearson_bootstrap_ci_high": bootstrap_ci(frame[left], shifted, "pearson", bootstrap_samples, seed + lag + 5000)[1],
                        "pearson_permutation_p_value": permutation_pvalue(frame[left], shifted, "pearson", permutation_samples, seed + lag + 6000),
                        "spearman_r": spearman_r_value,
                        "spearman_p_value": spearman_p_value,
                        "spearman_bootstrap_ci_low": bootstrap_ci(frame[left], shifted, "spearman", bootstrap_samples, seed + lag + 7000)[0],
                        "spearman_bootstrap_ci_high": bootstrap_ci(frame[left], shifted, "spearman", bootstrap_samples, seed + lag + 7000)[1],
                        "spearman_permutation_p_value": permutation_pvalue(frame[left], shifted, "spearman", permutation_samples, seed + lag + 8000),
                    }
                )
    return pd.DataFrame(rows)


def write_report(
    posts: pd.DataFrame,
    uav_daily: pd.DataFrame,
    shutdown_daily: pd.DataFrame,
    reaction_index: pd.DataFrame,
    correlations: pd.DataFrame,
) -> None:
    best = correlations[correlations["analysis_type"] == "lag_correlation"].copy()
    best = best.dropna(subset=["pearson_r"]).sort_values("pearson_r", ascending=False).head(10)
    lines = [
        "# Telegram Corpus Report",
        "",
        "## Scope",
        "",
        f"- Period: `{uav_daily['date'].min().date().isoformat()}` — `{uav_daily['date'].max().date().isoformat()}`.",
        f"- Posts collected: `{len(posts)}`.",
        f"- UAV-tagged posts: `{int(posts['has_uav_keywords'].sum())}`.",
        f"- Mobile-network-tagged posts: `{int(posts['has_shutdown_keywords'].sum())}`.",
        "",
        "## Daily series",
        "",
        f"- Days with at least one UAV post: `{int((uav_daily['uav_post_count'] > 0).sum())}`.",
        f"- Days with at least one shutdown-related post: `{int((shutdown_daily['shutdown_post_count'] > 0).sum())}`.",
        f"- Reaction Index mean: `{reaction_index['reaction_index'].mean():.3f}`.",
        "",
        "## Strongest observed lag correlations in this run",
        "",
    ]
    if best.empty:
        lines.append("- No non-null lag correlations were produced.")
    else:
        for row in best.itertuples(index=False):
            lines.append(
                f"- `{row.x_metric}` vs `{row.y_metric}`, lag `{row.lag_days}`: "
                f"Pearson `{row.pearson_r:.3f}`, Spearman `{row.spearman_r:.3f}`, n=`{row.n_obs}`."
            )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Keyword tagging is lexical and may include false positives or miss paraphrases.",
            "- Telegram views, comments, forwards, and reaction counters are platform-level indicators, not independent surveys.",
            "- Some channels may have inaccessible comments or disabled discussion threads.",
            "- Monthly Google Trends series were forward-filled to daily granularity only for comparison; this does not create true daily search data.",
            "- Correlation, rolling correlation, bootstrap intervals, and permutation tests do not establish causality.",
        ]
    )
    (REPORT_DIR / "telegram_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    args = parse_args()
    posts = load_posts(args.start, args.end)
    _, uav_daily, shutdown_daily = build_daily_series(posts, args.start, args.end)
    reaction_index = build_reaction_index(
        uav_daily,
        norm_method=args.norm_method,
        weights={
            "views": args.weight_views,
            "reactions": args.weight_reactions,
            "comments": args.weight_comments,
            "reposts": args.weight_reposts,
        },
    )
    existing = load_existing_series(args.start, args.end)
    merged = existing.merge(uav_daily, on="date", how="left").merge(shutdown_daily, on="date", how="left").merge(reaction_index, on="date", how="left")
    merged.to_csv(DATA_DIR / "telegram_comparison_daily.csv", index=False, encoding="utf-8-sig")

    lag_corr = build_correlations(merged, args.bootstrap_samples, args.permutation_samples, args.seed)
    sensitivity = build_sensitivity(merged, args.bootstrap_samples, args.permutation_samples, args.seed)
    correlations = pd.concat([lag_corr, sensitivity], ignore_index=True)
    rolling = build_rolling(merged, [int(x) for x in args.rolling_windows.split(",") if x.strip()])

    uav_daily.to_csv(DATA_DIR / "telegram_uav_daily.csv", index=False, encoding="utf-8-sig")
    shutdown_daily.to_csv(DATA_DIR / "telegram_shutdown_daily.csv", index=False, encoding="utf-8-sig")
    reaction_index.to_csv(DATA_DIR / "telegram_reaction_index.csv", index=False, encoding="utf-8-sig")
    correlations.to_csv(DATA_DIR / "telegram_correlations.csv", index=False, encoding="utf-8-sig")
    rolling.to_csv(DATA_DIR / "telegram_rolling.csv", index=False, encoding="utf-8-sig")
    write_report(posts, uav_daily, shutdown_daily, reaction_index, correlations)


if __name__ == "__main__":
    main()
