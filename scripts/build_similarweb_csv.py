from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "similarweb.csv"

DOMAINS = {
    "youtube.com": "YouTube",
    "telegram.org": "Telegram",
    "t.me": "Telegram",
    "discord.com": "Discord",
    "instagram.com": "Instagram",
    "rutube.ru": "Rutube",
    "vk.com": "VK",
    "dzen.ru": "Dzen",
}


def traffic_to_number(raw: str) -> float | None:
    match = re.search(r"with\s+([\d.]+)([BM])\s+Traffic", raw)
    if not match:
        return None
    value = float(match.group(1))
    scale = match.group(2)
    return value * (1_000_000_000 if scale == "B" else 1_000_000)


def month_template() -> list[dict[str, object]]:
    months = pd.date_range("2021-01-01", "2026-06-01", freq="MS")
    rows: list[dict[str, object]] = []
    for domain, service in DOMAINS.items():
        source_url = f"https://www.similarweb.com/website/{domain}/"
        for month in months:
            rows.append(
                {
                    "domain": domain,
                    "service": service,
                    "month": month.date().isoformat(),
                    "visits": None,
                    "country": "RU",
                    "source_url": source_url,
                    "collection_method": "manual_template_similarweb_403",
                    "notes": "Public Similarweb pages returned 403 from this environment on 2026-06-27; monthly values require manual browser collection.",
                }
            )
    return rows


def semrush_snapshots() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    for domain, service in DOMAINS.items():
        url = f"https://www.semrush.com/website/{domain}/overview/"
        response = session.get(url, timeout=30)
        soup = BeautifulSoup(response.text, "html.parser")
        meta = soup.find("meta", attrs={"name": "description"})
        desc = meta.get("content", "") if meta else ""
        visits = traffic_to_number(desc)
        country_match = re.search(r"ranked\s+#\d+\s+in\s+([A-Z]{2})", desc)
        country = country_match.group(1) if country_match else None
        rows.append(
            {
                "domain": domain,
                "service": service,
                "month": "2026-05-01",
                "visits": visits,
                "country": country,
                "source_url": url,
                "collection_method": "supplementary_semrush_meta_snapshot",
                "notes": desc or "Semrush page accessible, but description metric not found.",
            }
        )
    return rows


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = month_template() + semrush_snapshots()
    pd.DataFrame(rows).to_csv(DATA_PATH, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
