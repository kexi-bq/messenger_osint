from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "wordstat.csv"

QUERIES = ["VPN", "Ютуб", "YouTube", "Телеграм", "Telegram", "Дискорд", "Discord", "Инстаграм", "Instagram", "Рутуб", "Rutube", "ВК видео", "VK Видео"]


def main() -> None:
    months = pd.date_range("2021-01-01", "2026-06-01", freq="MS")
    rows: list[dict[str, object]] = []
    for query in QUERIES:
        for month in months:
            rows.append(
                {
                    "query": query,
                    "month": month.date().isoformat(),
                    "requests": None,
                    "source_url": "https://wordstat.yandex.ru/",
                    "collection_method": "manual_wordstat_login_required",
                    "notes": "Yandex Wordstat requires interactive access/login; structured historical extraction not reproducible from this environment.",
                }
            )
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DATA_PATH, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
