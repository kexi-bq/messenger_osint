from __future__ import annotations

import time
from pathlib import Path
from urllib3.util.retry import Retry

import pandas as pd
from pytrends.request import TrendReq


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw_sources" / "google_trends"
DATA_DIR = ROOT / "data"

QUERY_GROUPS = [
    ["VPN", "Telegram", "YouTube", "Discord", "Instagram"],
    ["ChatGPT", "DeepSeek", "Rutube", "VK Видео", "MAX"],
]

TIMEFRAME = "2018-01-01 2026-06-30"
GEO = "RU"


_retry_init = Retry.__init__


def _patched_retry_init(self, *args, **kwargs):
    if "method_whitelist" in kwargs and "allowed_methods" not in kwargs:
        kwargs["allowed_methods"] = kwargs.pop("method_whitelist")
    return _retry_init(self, *args, **kwargs)


Retry.__init__ = _patched_retry_init


def fetch_group(pytrends: TrendReq, keywords: list[str]) -> pd.DataFrame:
    pytrends.build_payload(keywords, timeframe=TIMEFRAME, geo=GEO)
    frame = pytrends.interest_over_time()
    if "isPartial" in frame.columns:
        frame = frame.drop(columns=["isPartial"])
    return frame


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    pytrends = TrendReq(hl="ru-RU", tz=180, retries=3, backoff_factor=0.5)
    monthly_frames: list[pd.DataFrame] = []

    for idx, keywords in enumerate(QUERY_GROUPS, start=1):
        frame = fetch_group(pytrends, keywords)
        raw_path = RAW_DIR / f"group_{idx}.csv"
        frame.to_csv(raw_path, encoding="utf-8-sig")

        monthly = frame.resample("MS").mean().reset_index()
        monthly["group_id"] = idx
        monthly_frames.append(monthly)
        time.sleep(3)

    combined = pd.concat(monthly_frames, ignore_index=True)
    combined.to_csv(DATA_DIR / "google_trends_monthly.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
