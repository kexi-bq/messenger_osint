from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tgstat.csv"

KEYWORDS = ["мошенничество", "скам", "развод", "VPN", "YouTube", "Discord", "Instagram"]


def main() -> None:
    rows: list[dict[str, object]] = [
        {
            "date": "2026-06-27",
            "metric": "catalog_channels_groups_world",
            "value": 2775629,
            "keyword": None,
            "source_url": "https://tgstat.com/",
            "collection_method": "search_snippet_public",
            "notes": "DuckDuckGo snippet for TGStat world catalog: 'More than 2 775 629 channels and groups'.",
        },
        {
            "date": "2026-06-27",
            "metric": "catalog_channels_groups_russia",
            "value": 2708742,
            "keyword": None,
            "source_url": "https://tgstat.ru/",
            "collection_method": "search_snippet_public",
            "notes": "DuckDuckGo snippet for TGStat Russia catalog: 'Более 2 708 742 каналов и чатов'.",
        },
        {
            "date": "2026-06-27",
            "metric": "analytics_channels_and_chats_count",
            "value": 3053000,
            "keyword": None,
            "source_url": "https://in.tgstat.com/ru/analytics",
            "collection_method": "search_snippet_public",
            "notes": "Search snippet: 'Статистика более 3053 тысяч Telegram-каналов и чатов'.",
        },
    ]

    for keyword in KEYWORDS:
        rows.append(
            {
                "date": None,
                "metric": "keyword_mentions",
                "value": None,
                "keyword": keyword,
                "source_url": "https://en.tgstat.com/ru/channels/search",
                "collection_method": "manual_tgstat_keyword_search_required",
                "notes": "Public TGStat pages returned Cloudflare challenge from this environment; keyword counts require manual browser extraction.",
            }
        )

    for metric in ["channels_count", "posts_count", "audience_total", "subscriber_growth", "category_distribution"]:
        rows.append(
            {
                "date": None,
                "metric": metric,
                "value": None,
                "keyword": None,
                "source_url": "https://tgstat.ru/",
                "collection_method": "manual_tgstat_browser_required",
                "notes": "Structured time series unavailable from this environment due Cloudflare challenge and no public unauthenticated API.",
            }
        )

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DATA_PATH, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
