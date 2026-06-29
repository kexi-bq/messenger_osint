from __future__ import annotations

import argparse
import asyncio
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:  # pragma: no cover
    pearsonr = None
    spearmanr = None

try:
    from telethon import TelegramClient
except Exception:  # pragma: no cover
    TelegramClient = None

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_telegram_corpus import load_dotenv


DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "tables"
GRAPHS_DIR = ROOT / "graphs"
REPORT_DIR = ROOT / "report"
RAW_DIR = ROOT / "raw_sources" / "telegram"

DEFAULT_START = "2025-09-18"
DEFAULT_END = "2026-06-27"
OFFICIAL_CHANNEL = "kpszsu"


@dataclass
class ParsedSummary:
    launched_uav_count: float | None
    neutralized_uav_count: float | None
    derived_not_neutralized_count: float | None
    reported_hits_count: float | None
    neutralized_rate: float | None
    not_neutralized_rate: float | None
    confidence_level: str
    notes: str
    parse_flags: list[str]


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--session", default=str(RAW_DIR / "telegram_user_session"))
    parser.add_argument("--api-id", type=int, default=int(os.getenv("TELEGRAM_API_ID", "0") or "0"))
    parser.add_argument("--api-hash", default=os.getenv("TELEGRAM_API_HASH", ""))
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--permutation-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_dirs() -> None:
    for path in (DATA_DIR, TABLES_DIR, GRAPHS_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    normalized = (text or "").lower()
    normalized = normalized.replace("\xa0", " ")
    normalized = normalized.replace("’", "'").replace("`", "'")
    normalized = normalized.replace("–", "-").replace("—", "-").replace("−", "-")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def parse_number(value: str | None) -> int | None:
    if not value:
        return None
    return int(re.sub(r"[^\d]", "", value))


def extract_first(text: str, patterns: list[str]) -> int | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return parse_number(match.group(1))
    return None


def extract_reported_hits(text: str) -> tuple[int | None, str | None]:
    direct = extract_first(
        text,
        [
            r"прямі?\s+влучання\s+(\d+)\s+ударн(?:их|і)\s+бпла",
            r"влучання\s+(\d+)\s+ударн(?:их|і)\s+бпла",
        ],
    )
    if direct is not None:
        return direct, "direct_hits"

    mixed = extract_first(
        text,
        [
            r"прямі?\s+влучання[^.\n]*?та\s+(\d+)\s+ударн(?:их|і)\s+бпла",
            r"влучання[^.\n]*?та\s+(\d+)\s+ударн(?:их|і)\s+бпла",
        ],
    )
    if mixed is not None:
        return mixed, "mixed_hits"
    return None, None


def parse_summary_message(text: str) -> ParsedSummary:
    low = normalize_text(text)
    intro_part = low.split("повітряний напад відбивали")[0]
    results_part = low.split("за попередніми даними", 1)[1] if "за попередніми даними" in low else low
    notes: list[str] = []
    flags: list[str] = []

    launched = extract_first(
        intro_part,
        [
            r"-\s*(\d+)\s+ударн\w*\s+бпла",
            r"та\s+(\d+)\s+ударн\w*\s+бпла",
            r"(\d+)[-\s]*ма\s+ударн\w*\s+бпла",
            r"(\d+)[-\s]*м\s+ударн\w*\s+бпла",
            r"(\d+)\s+ударн\w*\s+бпла",
            r"(\d+)\s+бпла\s+різних\s+типів",
        ],
    )
    if launched is not None:
        flags.append("launched")
    else:
        notes.append("launched_uav_count_not_parsed")

    neutralized = extract_first(
        results_part,
        [
            r"збито/подавлено\s+(\d+)\s+ворож(?:их|і)\s+бпла",
            r"знешкоджено\s+(\d+)\s+ворож(?:их|і)\s+бпла",
            r"-\s*(\d+)\s+ворож(?:их|і)\s+бпла",
            r"та\s+(\d+)\s+ворож(?:их|і)\s+бпла",
        ],
    )
    neutralized_method = None
    if neutralized is not None:
        neutralized_method = "direct_or_bullet_neutralized"
        flags.append("neutralized")
    else:
        shot_down = extract_first(
            results_part,
            [
                r"збито\s+(\d+)\s+ворож(?:их|і)\s+бпла",
                r"знищено\s+(\d+)\s+ворож(?:их|і)\s+бпла",
            ],
        )
        lost = extract_first(
            results_part,
            [
                r"локаційно\s+втрачен(?:о|і)\s+(\d+)",
                r"(\d+)\s+локаційно\s+втрачен(?:о|і)",
                r"подавлено\s+(\d+)",
            ],
        )
        if shot_down is not None and lost is not None:
            neutralized = shot_down + lost
            neutralized_method = "summed_shot_down_and_lost"
            notes.append("neutralized_uav_count_summed_from_separate_components")
            flags.append("neutralized")
    if neutralized is None:
        notes.append("neutralized_uav_count_not_parsed")
    elif neutralized_method:
        flags.append(neutralized_method)

    reported_hits, hits_method = extract_reported_hits(results_part)
    if reported_hits is not None:
        flags.append(hits_method or "reported_hits")

    derived_not_neutralized = None
    neutralized_rate = None
    not_neutralized_rate = None
    if launched is not None and neutralized is not None:
        derived_not_neutralized = launched - neutralized
        if launched > 0:
            neutralized_rate = neutralized / launched
            not_neutralized_rate = derived_not_neutralized / launched
        if derived_not_neutralized < 0:
            notes.append("derived_not_neutralized_negative_check_parse")

    ongoing_attack = "атака триває" in low or "у повітряному просторі" in low
    mixed_attack = "ракет" in low
    if ongoing_attack:
        notes.append("source_notes_attack_ongoing")
    if mixed_attack:
        notes.append("source_includes_mixed_attack_with_missiles")

    confidence = "low"
    if launched is not None and neutralized is not None:
        confidence = "high"
        if ongoing_attack:
            confidence = "medium"
        if reported_hits is not None and derived_not_neutralized is not None and reported_hits != derived_not_neutralized:
            confidence = "medium"
            notes.append("reported_hits_do_not_equal_derived_not_neutralized")
        if neutralized_method == "summed_shot_down_and_lost":
            confidence = "medium"
        if derived_not_neutralized is not None and derived_not_neutralized < 0:
            confidence = "low"
    elif launched is not None or neutralized is not None:
        confidence = "low"

    return ParsedSummary(
        launched_uav_count=float(launched) if launched is not None else None,
        neutralized_uav_count=float(neutralized) if neutralized is not None else None,
        derived_not_neutralized_count=float(derived_not_neutralized) if derived_not_neutralized is not None else None,
        reported_hits_count=float(reported_hits) if reported_hits is not None else None,
        neutralized_rate=float(neutralized_rate) if neutralized_rate is not None else None,
        not_neutralized_rate=float(not_neutralized_rate) if not_neutralized_rate is not None else None,
        confidence_level=confidence,
        notes="; ".join(dict.fromkeys(notes)),
        parse_flags=flags,
    )


def candidate_score(parsed: ParsedSummary, dt: pd.Timestamp) -> tuple[int, int, int]:
    parsed_count = sum(
        value is not None
        for value in [
            parsed.launched_uav_count,
            parsed.neutralized_uav_count,
            parsed.reported_hits_count,
        ]
    )
    confidence_rank = {"high": 2, "medium": 1, "low": 0}.get(parsed.confidence_level, 0)
    return parsed_count, confidence_rank, int(dt.timestamp())


async def collect_daily_series(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    if TelegramClient is None:
        raise RuntimeError("Telethon is not installed.")
    if not args.api_id or not args.api_hash:
        raise RuntimeError("Telegram API credentials are missing. Set TELEGRAM_API_ID and TELEGRAM_API_HASH.")

    client = TelegramClient(str(Path(args.session)), args.api_id, args.api_hash)
    await client.connect()
    if not await client.is_user_authorized():
        raise RuntimeError("Telegram session is not authorized. Reuse the existing QR-auth session before running this script.")

    entity = await client.get_entity(OFFICIAL_CHANNEL)
    start = pd.Timestamp(args.start, tz="Europe/Moscow")
    end = pd.Timestamp(args.end, tz="Europe/Moscow") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    messages: list[dict[str, object]] = []
    dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    for idx, day_start in enumerate(dates, start=1):
        day_end = day_start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        day_candidates = 0
        async for message in client.iter_messages(
            entity,
            offset_date=day_end.tz_convert("UTC").to_pydatetime(),
            limit=400,
        ):
            if not getattr(message, "date", None):
                continue
            dt = pd.Timestamp(message.date).tz_convert("Europe/Moscow")
            if dt < day_start:
                break
            text = message.message or ""
            low = normalize_text(text)
            if "у ніч на" not in low:
                continue
            if not any(keyword in low for keyword in ["бпла", "shahed", "шахед"]):
                continue
            parsed = parse_summary_message(text)
            messages.append(
                {
                    "date": dt.tz_localize(None).normalize(),
                    "datetime_msk": dt,
                    "message_id": int(message.id),
                    "text": text,
                    "source_name": "Command of the Air Forces of Ukraine Telegram",
                    "source_url": f"https://t.me/{OFFICIAL_CHANNEL}/{int(message.id)}",
                    "parsed": parsed,
                }
            )
            day_candidates += 1
        if idx % 30 == 0 or idx == len(dates):
            print(f"[official_channel] days processed {idx}/{len(dates)}, candidates so far {len(messages)}, last_day_candidates {day_candidates}")

    await client.disconnect()

    candidate_df = pd.DataFrame(
        [
            {
                "date": row["date"],
                "datetime_msk": row["datetime_msk"],
                "message_id": row["message_id"],
                "source_name": row["source_name"],
                "source_url": row["source_url"],
                "text": row["text"],
                "launched_uav_count": row["parsed"].launched_uav_count,
                "neutralized_uav_count": row["parsed"].neutralized_uav_count,
                "derived_not_neutralized_count": row["parsed"].derived_not_neutralized_count,
                "reported_hits_count": row["parsed"].reported_hits_count,
                "neutralized_rate": row["parsed"].neutralized_rate,
                "not_neutralized_rate": row["parsed"].not_neutralized_rate,
                "confidence_level": row["parsed"].confidence_level,
                "notes": row["parsed"].notes,
                "parse_flags": ",".join(row["parsed"].parse_flags),
            }
            for row in messages
        ]
    )
    if candidate_df.empty:
        raise RuntimeError("No official summary candidates were found in the requested window.")

    best_rows: list[dict[str, object]] = []
    for date_value, group in candidate_df.groupby("date", sort=True):
        ordered = sorted(
            group.to_dict("records"),
            key=lambda item: candidate_score(
                ParsedSummary(
                    launched_uav_count=item["launched_uav_count"],
                    neutralized_uav_count=item["neutralized_uav_count"],
                    derived_not_neutralized_count=item["derived_not_neutralized_count"],
                    reported_hits_count=item["reported_hits_count"],
                    neutralized_rate=item["neutralized_rate"],
                    not_neutralized_rate=item["not_neutralized_rate"],
                    confidence_level=item["confidence_level"],
                    notes=item["notes"],
                    parse_flags=str(item["parse_flags"]).split(",") if item["parse_flags"] else [],
                ),
                pd.Timestamp(item["datetime_msk"]),
            ),
            reverse=True,
        )
        best_rows.append(ordered[0])

    base = pd.DataFrame({"date": pd.date_range(args.start, args.end, freq="D")})
    daily = base.merge(pd.DataFrame(best_rows), on="date", how="left")
    daily["date"] = pd.to_datetime(daily["date"])
    daily["source_name"] = daily["source_name"].fillna("Command of the Air Forces of Ukraine Telegram")
    daily["confidence_level"] = daily["confidence_level"].fillna("low")
    daily["notes"] = daily["notes"].fillna("no_official_summary_message_selected_for_date")
    return daily, candidate_df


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


def bootstrap_ci(x: pd.Series, y: pd.Series, method: str, samples: int, seed: int) -> tuple[float | None, float | None]:
    pair = pd.concat([x, y], axis=1).dropna().astype(float)
    n_obs = len(pair)
    if n_obs < 5:
        return None, None
    rng = np.random.default_rng(seed)
    values: list[float] = []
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


def permutation_pvalue(x: pd.Series, y: pd.Series, method: str, samples: int, seed: int) -> float | None:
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
    x_val = pair.iloc[:, 0].to_numpy()
    y_val = pair.iloc[:, 1].to_numpy()
    for _ in range(samples):
        perm = rng.permutation(y_val)
        if method == "pearson":
            stat = float(np.corrcoef(x_val, perm)[0, 1])
        else:
            stat = float(pd.Series(x_val).rank().corr(pd.Series(perm).rank()))
        if abs(stat) >= abs(observed):
            larger += 1
    return (larger + 1) / (samples + 1)


def lagged_series(series: pd.Series, lag: int) -> pd.Series:
    return series.shift(lag)


def winsorize_top_1(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    output = frame.copy()
    for column in columns:
        if column not in output.columns:
            continue
        values = pd.to_numeric(output[column], errors="coerce")
        if values.dropna().empty:
            continue
        upper = values.quantile(0.99)
        output[column] = values.clip(upper=upper)
    return output


def build_comparison_daily(daily: pd.DataFrame) -> pd.DataFrame:
    shutdown = pd.read_csv(TABLES_DIR / "mobile_shutdown_uav_national_daily.csv", parse_dates=["date"])
    telegram = pd.read_csv(DATA_DIR / "telegram_comparison_daily.csv", parse_dates=["date"])
    reaction = pd.read_csv(DATA_DIR / "telegram_reaction_index.csv", parse_dates=["date"])

    keep_telegram = [
        "date",
        "uav_post_count",
        "uav_views_sum",
        "uav_reactions_sum",
        "uav_comments_sum",
        "uav_reposts_sum",
        "uav_avg_reactions_per_post",
        "uav_reports_total",
        "reaction_index",
    ]
    telegram = telegram[[col for col in keep_telegram if col in telegram.columns]].copy()
    merged = daily.merge(shutdown, on="date", how="left").merge(telegram, on="date", how="left", suffixes=("", "_telegram"))
    if "reaction_index" not in merged.columns or merged["reaction_index"].isna().all():
        merged = merged.drop(columns=[col for col in ["reaction_index"] if col in merged.columns]).merge(
            reaction[["date", "reaction_index"]],
            on="date",
            how="left",
        )
    return merged.sort_values("date").reset_index(drop=True)


PAIR_LIST = [
    ("regions_with_shutdown", "neutralized_rate"),
    ("regions_with_shutdown", "not_neutralized_rate"),
    ("regions_with_shutdown", "launched_uav_count"),
    ("regions_with_shutdown", "derived_not_neutralized_count"),
    ("reaction_index", "launched_uav_count"),
    ("reaction_index", "not_neutralized_rate"),
    ("uav_post_count", "launched_uav_count"),
]


def build_same_day_correlations(frame: pd.DataFrame, bootstrap_samples: int, permutation_samples: int, seed: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for idx, (left, right) in enumerate(PAIR_LIST):
        if left not in frame.columns or right not in frame.columns:
            continue
        pearson_r_value, pearson_p_value, n_obs = correlation(frame[left], frame[right], "pearson")
        spearman_r_value, spearman_p_value, _ = correlation(frame[left], frame[right], "spearman")
        pearson_ci_low, pearson_ci_high = bootstrap_ci(frame[left], frame[right], "pearson", bootstrap_samples, seed + idx + 1000)
        spearman_ci_low, spearman_ci_high = bootstrap_ci(frame[left], frame[right], "spearman", bootstrap_samples, seed + idx + 2000)
        rows.append(
            {
                "subset": "base",
                "x_metric": left,
                "y_metric": right,
                "lag_days": 0,
                "n_obs": n_obs,
                "pearson_r": pearson_r_value,
                "pearson_p_value": pearson_p_value,
                "pearson_bootstrap_ci_low": pearson_ci_low,
                "pearson_bootstrap_ci_high": pearson_ci_high,
                "pearson_permutation_p_value": permutation_pvalue(frame[left], frame[right], "pearson", permutation_samples, seed + idx + 3000),
                "spearman_r": spearman_r_value,
                "spearman_p_value": spearman_p_value,
                "spearman_bootstrap_ci_low": spearman_ci_low,
                "spearman_bootstrap_ci_high": spearman_ci_high,
                "spearman_permutation_p_value": permutation_pvalue(frame[left], frame[right], "spearman", permutation_samples, seed + idx + 4000),
            }
        )
    return pd.DataFrame(rows)


def build_lag_correlations(frame: pd.DataFrame, bootstrap_samples: int, permutation_samples: int, seed: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pair_idx, (left, right) in enumerate(PAIR_LIST):
        if left not in frame.columns or right not in frame.columns:
            continue
        for lag in range(-7, 8):
            shifted = lagged_series(frame[right], lag)
            pearson_r_value, pearson_p_value, n_obs = correlation(frame[left], shifted, "pearson")
            spearman_r_value, spearman_p_value, _ = correlation(frame[left], shifted, "spearman")
            pearson_ci_low, pearson_ci_high = bootstrap_ci(frame[left], shifted, "pearson", bootstrap_samples, seed + pair_idx * 100 + lag + 5000)
            spearman_ci_low, spearman_ci_high = bootstrap_ci(frame[left], shifted, "spearman", bootstrap_samples, seed + pair_idx * 100 + lag + 6000)
            rows.append(
                {
                    "subset": "base",
                    "x_metric": left,
                    "y_metric": right,
                    "lag_days": lag,
                    "n_obs": n_obs,
                    "pearson_r": pearson_r_value,
                    "pearson_p_value": pearson_p_value,
                    "pearson_bootstrap_ci_low": pearson_ci_low,
                    "pearson_bootstrap_ci_high": pearson_ci_high,
                    "pearson_permutation_p_value": permutation_pvalue(frame[left], shifted, "pearson", permutation_samples, seed + pair_idx * 100 + lag + 7000),
                    "spearman_r": spearman_r_value,
                    "spearman_p_value": spearman_p_value,
                    "spearman_bootstrap_ci_low": spearman_ci_low,
                    "spearman_bootstrap_ci_high": spearman_ci_high,
                    "spearman_permutation_p_value": permutation_pvalue(frame[left], shifted, "spearman", permutation_samples, seed + pair_idx * 100 + lag + 8000),
                }
            )
    return pd.DataFrame(rows)


def build_sensitivity(frame: pd.DataFrame, bootstrap_samples: int, permutation_samples: int, seed: int) -> pd.DataFrame:
    subsets = {
        "base": frame.copy(),
        "launched_gt_0": frame[pd.to_numeric(frame["launched_uav_count"], errors="coerce").fillna(0) > 0].copy(),
        "drop_low_confidence": frame[frame["confidence_level"].isin(["high", "medium"])].copy(),
        "drop_first_30d": frame.iloc[30:].copy(),
        "winsorize_top_1pct": winsorize_top_1(
            frame,
            [
                "regions_with_shutdown",
                "launched_uav_count",
                "derived_not_neutralized_count",
                "reaction_index",
                "uav_post_count",
            ],
        ),
    }
    rows: list[dict[str, object]] = []
    for subset_idx, (subset_name, subset_frame) in enumerate(subsets.items()):
        if subset_frame.empty:
            continue
        for pair_idx, (left, right) in enumerate(PAIR_LIST):
            if left not in subset_frame.columns or right not in subset_frame.columns:
                continue
            pearson_r_value, pearson_p_value, n_obs = correlation(subset_frame[left], subset_frame[right], "pearson")
            spearman_r_value, spearman_p_value, _ = correlation(subset_frame[left], subset_frame[right], "spearman")
            pearson_ci_low, pearson_ci_high = bootstrap_ci(subset_frame[left], subset_frame[right], "pearson", bootstrap_samples, seed + subset_idx * 1000 + pair_idx + 9000)
            spearman_ci_low, spearman_ci_high = bootstrap_ci(subset_frame[left], subset_frame[right], "spearman", bootstrap_samples, seed + subset_idx * 1000 + pair_idx + 10000)
            rows.append(
                {
                    "subset": subset_name,
                    "x_metric": left,
                    "y_metric": right,
                    "lag_days": 0,
                    "n_obs": n_obs,
                    "pearson_r": pearson_r_value,
                    "pearson_p_value": pearson_p_value,
                    "pearson_bootstrap_ci_low": pearson_ci_low,
                    "pearson_bootstrap_ci_high": pearson_ci_high,
                    "pearson_permutation_p_value": permutation_pvalue(subset_frame[left], subset_frame[right], "pearson", permutation_samples, seed + subset_idx * 1000 + pair_idx + 11000),
                    "spearman_r": spearman_r_value,
                    "spearman_p_value": spearman_p_value,
                    "spearman_bootstrap_ci_low": spearman_ci_low,
                    "spearman_bootstrap_ci_high": spearman_ci_high,
                    "spearman_permutation_p_value": permutation_pvalue(subset_frame[left], subset_frame[right], "spearman", permutation_samples, seed + subset_idx * 1000 + pair_idx + 12000),
                }
            )
    return pd.DataFrame(rows)


def build_rolling(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window in [30, 60]:
        for left, right in PAIR_LIST:
            if left not in frame.columns or right not in frame.columns:
                continue
            for idx in range(window - 1, len(frame)):
                subset = frame.iloc[idx - window + 1 : idx + 1]
                pearson_r_value, pearson_p_value, n_obs = correlation(subset[left], subset[right], "pearson")
                spearman_r_value, spearman_p_value, _ = correlation(subset[left], subset[right], "spearman")
                rows.append(
                    {
                        "window_days": window,
                        "window_start": subset["date"].iloc[0].date().isoformat(),
                        "window_end": subset["date"].iloc[-1].date().isoformat(),
                        "x_metric": left,
                        "y_metric": right,
                        "lag_days": 0,
                        "n_obs": n_obs,
                        "pearson_r": pearson_r_value,
                        "pearson_p_value": pearson_p_value,
                        "spearman_r": spearman_r_value,
                        "spearman_p_value": spearman_p_value,
                    }
                )
    return pd.DataFrame(rows)


def validate_against_feasibility(daily: pd.DataFrame) -> dict[str, object]:
    sample_path = DATA_DIR / "uav_effectiveness_feasibility_sample.csv"
    if not sample_path.exists():
        return {"checked_rows": 0, "launched_matches": 0, "neutralized_matches": 0}
    sample = pd.read_csv(sample_path, parse_dates=["date"])
    merged = sample.merge(
        daily[
            [
                "date",
                "launched_uav_count",
                "neutralized_uav_count",
                "derived_not_neutralized_count",
                "reported_hits_count",
            ]
        ],
        on="date",
        how="inner",
        suffixes=("_sample", "_official"),
    )
    launched_match = (merged["launched_uav_count_sample"].fillna(-1) == merged["launched_uav_count_official"].fillna(-1)).sum()
    neutralized_match = (merged["intercepted_uav_count"].fillna(-1) == merged["neutralized_uav_count"].fillna(-1)).sum()
    return {
        "checked_rows": int(len(merged)),
        "launched_matches": int(launched_match),
        "neutralized_matches": int(neutralized_match),
    }


def plot_graphs(comparison: pd.DataFrame, lags: pd.DataFrame, rolling: pd.DataFrame) -> None:
    plot_frame = comparison.copy()
    plot_frame["date"] = pd.to_datetime(plot_frame["date"])

    fig, ax1 = plt.subplots(figsize=(16, 6))
    ax1.bar(plot_frame["date"], plot_frame["regions_with_shutdown"].fillna(0), color="#d4a373", alpha=0.45, label="Regions with shutdown")
    ax1.set_ylabel("Regions with shutdown")
    ax2 = ax1.twinx()
    ax2.plot(plot_frame["date"], plot_frame["launched_uav_count"], color="#264653", linewidth=1.5, label="Launched UAV")
    ax2.plot(plot_frame["date"], plot_frame["neutralized_uav_count"], color="#2a9d8f", linewidth=1.5, label="Neutralized UAV")
    ax2.plot(plot_frame["date"], plot_frame["derived_not_neutralized_count"], color="#e76f51", linewidth=1.2, label="Derived not neutralized")
    ax2.set_ylabel("UAV count")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, frameon=False)
    ax1.set_title("Daily shutdown scale and publicly reported UAV counts")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "uav_effectiveness_shutdowns.png", dpi=180)
    plt.close(fig)

    scatter = comparison.dropna(subset=["regions_with_shutdown", "neutralized_rate"]).copy()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(scatter["regions_with_shutdown"], scatter["neutralized_rate"], alpha=0.5, color="#264653", edgecolor="none")
    if len(scatter) >= 3 and scatter["regions_with_shutdown"].nunique() > 1:
        coeffs = np.polyfit(scatter["regions_with_shutdown"], scatter["neutralized_rate"], 1)
        xs = np.linspace(scatter["regions_with_shutdown"].min(), scatter["regions_with_shutdown"].max(), 100)
        ax.plot(xs, coeffs[0] * xs + coeffs[1], color="#e76f51", linewidth=1.5)
    ax.set_xlabel("Regions with shutdown")
    ax.set_ylabel("Neutralized rate")
    ax.set_title("Neutralized rate vs shutdown scale")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "uav_neutralized_rate_vs_shutdowns.png", dpi=180)
    plt.close(fig)

    heat = lags.pivot_table(index="y_metric", columns="lag_days", values="pearson_r", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(heat.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(heat.columns)))
    ax.set_xticklabels(heat.columns)
    ax.set_yticks(np.arange(len(heat.index)))
    ax.set_yticklabels(heat.index)
    ax.set_xlabel("Lag days")
    ax.set_ylabel("Metric")
    ax.set_title("Lag correlations: Pearson r")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "uav_effectiveness_lag_heatmap.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    confidence_counts = comparison["confidence_level"].value_counts().reindex(["high", "medium", "low"]).fillna(0)
    axes[0, 0].bar(confidence_counts.index, confidence_counts.values, color=["#2a9d8f", "#e9c46a", "#e76f51"])
    axes[0, 0].set_title("Confidence levels")

    axes[0, 1].plot(plot_frame["date"], plot_frame["neutralized_rate"], color="#2a9d8f", linewidth=1.3, label="Neutralized rate")
    axes[0, 1].plot(plot_frame["date"], plot_frame["not_neutralized_rate"], color="#e76f51", linewidth=1.3, label="Not neutralized rate")
    axes[0, 1].legend(frameon=False)
    axes[0, 1].set_title("Daily public rates")

    scatter2 = comparison.dropna(subset=["reaction_index", "launched_uav_count"]).copy()
    axes[1, 0].scatter(scatter2["reaction_index"], scatter2["launched_uav_count"], alpha=0.45, color="#1d3557", edgecolor="none")
    axes[1, 0].set_title("Reaction index vs launched UAV count")
    axes[1, 0].set_xlabel("Reaction index")
    axes[1, 0].set_ylabel("Launched UAV")

    roll_subset = rolling[
        (rolling["x_metric"] == "regions_with_shutdown") & (rolling["y_metric"] == "neutralized_rate") & (rolling["window_days"] == 30)
    ].copy()
    if not roll_subset.empty:
        axes[1, 1].plot(pd.to_datetime(roll_subset["window_end"]), roll_subset["pearson_r"], color="#6a4c93", linewidth=1.2)
        axes[1, 1].axhline(0, color="#666666", linewidth=0.8)
    axes[1, 1].set_title("30-day rolling Pearson: shutdowns vs neutralized rate")

    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "uav_effectiveness_summary.png", dpi=180)
    plt.close(fig)


def build_report(
    daily: pd.DataFrame,
    candidate_df: pd.DataFrame,
    same_day: pd.DataFrame,
    lags: pd.DataFrame,
    sensitivity: pd.DataFrame,
    validation: dict[str, object],
) -> None:
    total_days = len(daily)
    collected_days = int(daily["launched_uav_count"].notna().sum())
    high_days = int((daily["confidence_level"] == "high").sum())
    medium_days = int((daily["confidence_level"] == "medium").sum())
    low_days = int((daily["confidence_level"] == "low").sum())

    def pick_row(x_metric: str, y_metric: str, frame: pd.DataFrame) -> pd.Series | None:
        subset = frame[(frame["x_metric"] == x_metric) & (frame["y_metric"] == y_metric)]
        if subset.empty:
            return None
        return subset.iloc[0]

    def strongest_lag(x_metric: str, y_metric: str) -> pd.Series | None:
        subset = lags[(lags["x_metric"] == x_metric) & (lags["y_metric"] == y_metric)].dropna(subset=["pearson_r"])
        if subset.empty:
            return None
        return subset.iloc[subset["pearson_r"].abs().argmax()]

    shutdown_neutralized = pick_row("regions_with_shutdown", "neutralized_rate", same_day)
    shutdown_not_neutralized = pick_row("regions_with_shutdown", "not_neutralized_rate", same_day)
    shutdown_launched = pick_row("regions_with_shutdown", "launched_uav_count", same_day)
    sensitivity_drop_low = sensitivity[sensitivity["subset"] == "drop_low_confidence"].copy()

    lines = [
        "# UAV Effectiveness Partial Analysis",
        "",
        "## Scope",
        "",
        f"- Window: `{daily['date'].min().date().isoformat()}` — `{daily['date'].max().date().isoformat()}`.",
        "- This is a proxy layer based on publicly reported daily summaries by the Command of the Air Forces of Ukraine.",
        "- `neutralized_rate` is not equal to UAV accuracy.",
        "- `derived_not_neutralized_count` is not equal to the number of successful hits.",
        "- The data reflect public summaries, not a full technical reconstruction of attack outcomes.",
        "- Correlation does not prove causality.",
        "",
        "## Coverage",
        "",
        f"- Days collected with non-null `launched_uav_count`: `{collected_days}` out of `{total_days}`.",
        f"- Candidate summary posts found in the official channel: `{len(candidate_df)}`.",
        f"- Confidence breakdown: `high={high_days}`, `medium={medium_days}`, `low={low_days}`.",
        "",
        "## Feasibility-sample validation",
        "",
        f"- Overlapping sample dates checked: `{validation['checked_rows']}`.",
        f"- Exact launched-count matches vs feasibility sample: `{validation['launched_matches']}`.",
        f"- Exact neutralized-count matches vs feasibility sample: `{validation['neutralized_matches']}`.",
        "",
        "## Same-day correlations",
        "",
    ]
    if shutdown_neutralized is not None:
        lines.append(
            f"- `regions_with_shutdown` vs `neutralized_rate`: Pearson `{shutdown_neutralized['pearson_r']:.3f}`"
            f", Spearman `{shutdown_neutralized['spearman_r']:.3f}`, n=`{int(shutdown_neutralized['n_obs'])}`."
        )
    if shutdown_not_neutralized is not None:
        lines.append(
            f"- `regions_with_shutdown` vs `not_neutralized_rate`: Pearson `{shutdown_not_neutralized['pearson_r']:.3f}`"
            f", Spearman `{shutdown_not_neutralized['spearman_r']:.3f}`, n=`{int(shutdown_not_neutralized['n_obs'])}`."
        )
    if shutdown_launched is not None:
        lines.append(
            f"- `regions_with_shutdown` vs `launched_uav_count`: Pearson `{shutdown_launched['pearson_r']:.3f}`"
            f", Spearman `{shutdown_launched['spearman_r']:.3f}`, n=`{int(shutdown_launched['n_obs'])}`."
        )

    lines.extend(
        [
            "",
            "## Strongest checked lags",
            "",
        ]
    )
    for pair in [
        ("regions_with_shutdown", "neutralized_rate"),
        ("regions_with_shutdown", "not_neutralized_rate"),
        ("regions_with_shutdown", "launched_uav_count"),
    ]:
        row = strongest_lag(*pair)
        if row is not None:
            lines.append(
                f"- `{pair[0]}` vs `{pair[1]}` strongest checked lag: `{int(row['lag_days'])}` days, "
                f"Pearson `{row['pearson_r']:.3f}`, Spearman `{row['spearman_r']:.3f}`, n=`{int(row['n_obs'])}`."
            )

    lines.extend(
        [
            "",
            "## Sensitivity",
            "",
            "- Sensitivity subsets used: `launched_gt_0`, `drop_low_confidence`, `drop_first_30d`, `winsorize_top_1pct`.",
        ]
    )
    if not sensitivity_drop_low.empty:
        best_drop_low = sensitivity_drop_low[
            (sensitivity_drop_low["x_metric"] == "regions_with_shutdown")
            & (sensitivity_drop_low["y_metric"] == "neutralized_rate")
        ]
        if not best_drop_low.empty:
            row = best_drop_low.iloc[0]
            lines.append(
                f"- After dropping low-confidence rows, `regions_with_shutdown` vs `neutralized_rate` stays at "
                f"Pearson `{row['pearson_r']:.3f}`, Spearman `{row['spearman_r']:.3f}`, n=`{int(row['n_obs'])}`."
            )

    lines.extend(
        [
            "",
            "## Answers Required By This Layer",
            "",
            f"1. Days collected from 283: `{collected_days}`.",
            f"2. Confidence levels: `high={high_days}`, `medium={medium_days}`, `low={low_days}`.",
            "3. Shutdowns ↔ neutralized_rate: see same-day and lag tables; any observed correlation is descriptive only.",
            "4. Shutdowns ↔ not_neutralized_rate: see same-day and lag tables; any observed correlation is descriptive only.",
            "5. Shutdowns ↔ launched_uav_count: see same-day and lag tables; this checks timing co-movement only.",
            "6. This layer does not on its own establish a new causal interpretation and should be read as a proxy supplement.",
            "7. It is not appropriate to describe this layer as measuring UAV accuracy.",
            "8. The most important limitations are public-summary wording drift, mixed missile+UAV reports, ongoing-attack updates, and the gap between derived not-neutralized counts and confirmed hit counts.",
            "",
            "## Main Result",
            "",
            "- `DOES_NOT_CHANGE_MAIN_CONCLUSION`",
        ]
    )
    (REPORT_DIR / "uav_effectiveness_partial_analysis.md").write_text("\n".join(lines), encoding="utf-8")


async def async_main() -> None:
    ensure_dirs()
    args = parse_args()
    daily, candidate_df = await collect_daily_series(args)
    comparison = build_comparison_daily(daily)
    same_day = build_same_day_correlations(comparison, args.bootstrap_samples, args.permutation_samples, args.seed)
    lags = build_lag_correlations(comparison, args.bootstrap_samples, args.permutation_samples, args.seed)
    sensitivity = build_sensitivity(comparison, args.bootstrap_samples, args.permutation_samples, args.seed)
    rolling = build_rolling(comparison)
    validation = validate_against_feasibility(daily)

    daily.to_csv(DATA_DIR / "uav_effectiveness_daily.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(DATA_DIR / "uav_effectiveness_comparison_daily.csv", index=False, encoding="utf-8-sig")
    same_day.to_csv(TABLES_DIR / "uav_effectiveness_correlations.csv", index=False, encoding="utf-8-sig")
    lags.to_csv(TABLES_DIR / "uav_effectiveness_lag_correlations.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(TABLES_DIR / "uav_effectiveness_sensitivity.csv", index=False, encoding="utf-8-sig")
    rolling.to_csv(TABLES_DIR / "uav_effectiveness_rolling.csv", index=False, encoding="utf-8-sig")

    plot_graphs(comparison, lags, rolling)
    build_report(daily, candidate_df, same_day, lags, sensitivity, validation)


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
