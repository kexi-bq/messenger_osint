from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cloudflare.csv"


ROWS = [
    {
        "event_date": "2025-01-01",
        "service": "Russia overall internet",
        "metric_name": "internet_traffic_growth_yoy",
        "metric_value": 17.0,
        "metric_unit": "percent",
        "source_url": "https://radar.cloudflare.com/year-in-review/2025/ru",
        "source_note": "Cloudflare Radar Year in Review 2025 for Russian Federation",
        "coverage": "annual",
        "notes": "Годовой показатель, не привязан к отдельному событию ограничения.",
    },
    {
        "event_date": "2024-07-12",
        "service": "YouTube",
        "metric_name": "event_level_traffic_change",
        "metric_value": None,
        "metric_unit": "percent",
        "source_url": "https://radar.cloudflare.com/year-in-review/2025/ru",
        "source_note": "Cloudflare Radar public event-specific RU traffic series not reproducibly accessible from this environment",
        "coverage": "event",
        "notes": "Из-за антибот-защиты и отсутствия открытого анонимного API в этой среде не удалось получить надежный ряд по конкретной дате.",
    },
    {
        "event_date": "2024-10-08",
        "service": "Discord",
        "metric_name": "event_level_traffic_change",
        "metric_value": None,
        "metric_unit": "percent",
        "source_url": "https://radar.cloudflare.com/year-in-review/2025/ru",
        "source_note": "Cloudflare Radar public event-specific RU traffic series not reproducibly accessible from this environment",
        "coverage": "event",
        "notes": "Требуется ручная выгрузка из веб-интерфейса Radar или доступ к авторизованному API.",
    },
    {
        "event_date": "2025-05-07",
        "service": "Mobile internet",
        "metric_name": "event_level_traffic_change",
        "metric_value": None,
        "metric_unit": "percent",
        "source_url": "https://blog.cloudflare.com/q2-2025-internet-disruption-summary/",
        "source_note": "Cloudflare blog summary mentions Russian provider outages in Q2 2025 but does not provide reusable event series for all regional shutdown dates",
        "coverage": "event",
        "notes": "Зафиксировано, что в Q2 2025 наблюдались отключения российских сетей, однако без открытой числовой разбивки по нужным регионам и датам.",
    },
]


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ROWS).to_csv(DATA_PATH, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
