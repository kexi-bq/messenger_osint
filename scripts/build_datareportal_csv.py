from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "datareportal.csv"


def parse_number(raw: str | None) -> float | None:
    if raw is None:
        return None
    raw = raw.replace("&nbsp;", " ").replace(",", "").replace("\xa0", " ").strip()
    match = re.match(r"([\d.]+)\s+(million|billion|thousand|percent)", raw)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    multipliers = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000, "percent": 1}
    return value * multipliers[unit]


def extract_between(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, re.I | re.S)
    return match.group(1) if match else None


def extract_block_metric(start_pattern: str, value_pattern: str, html: str, window: int = 900) -> str | None:
    start = re.search(start_pattern, html, re.I | re.S)
    if not start:
        return None
    chunk = html[start.start() : start.start() + window]
    value = re.search(value_pattern, chunk, re.I | re.S)
    return value.group(1) if value else None


def extract_after(marker_pattern: str, value_pattern: str, html: str, window: int = 250) -> str | None:
    marker = re.search(marker_pattern, html, re.I | re.S)
    if not marker:
        return None
    chunk = html[marker.start() : marker.start() + window]
    value = re.search(value_pattern, chunk, re.I | re.S)
    return value.group(1) if value else None


def fetch_year(year: int) -> list[dict[str, object]]:
    url = f"https://datareportal.com/reports/digital-{year}-russian-federation"
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text

    internet_users = extract_block_metric(
        r"(Internet users in the Russian Federation|Internet use in the Russian Federation in)",
        r"<b>([\d.]+\s*(?:&nbsp;)?million)</b>\s+internet users",
        html,
    ) or extract_between(r"There were <b>([\d.]+\s*(?:&nbsp;)?million)</b> internet users", html)
    internet_pen = extract_block_metric(
        r"(Internet users in the Russian Federation|Internet use in the Russian Federation in)",
        r"(?:penetration (?:rate )?stood at|Internet penetration .*? stood at)\s*<b>([\d.]+\s*(?:&nbsp;)?percent|[\d.]+%)</b>",
        html,
    )
    social_users = extract_block_metric(
        r"(Social media statistics for the Russian Federation|Social media use in the Russian Federation)",
        r"<b>([\d.]+\s*(?:&nbsp;)?million)</b>\s+social media (?:user identities|users)",
        html,
    ) or extract_between(r"There were <b>([\d.]+\s*(?:&nbsp;)?million)</b> social media users", html) or extract_between(
        r"Russia was home to <b>([\d.]+\s*(?:&nbsp;)?million)</b> (?:active )?social media (?:user identities|users)",
        html,
    )
    social_pen = extract_block_metric(
        r"(Social media statistics for the Russian Federation|Social media use in the Russian Federation)",
        r"(?:equivalent to|equating to)\s*<b>([\d.]+\s*(?:&nbsp;)?percent|[\d.]+%)</b>",
        html,
    ) or extract_between(r"social media users .*? equivalent to <b>([\d.]+\s*(?:&nbsp;)?percent|[\d.]+%)</b>", html) or extract_between(
        r"social media user identities .*? equating to <b>([\d.]+\s*(?:&nbsp;)?percent|[\d.]+%)</b>",
        html,
    )
    mobile_connections = extract_block_metric(
        r"(Mobile connections in the Russian Federation|adoption and use of connected devices and services in Russia)",
        r"<b>([\d.]+\s*(?:&nbsp;)?million)</b>\s+cellular mobile connections",
        html,
    ) or extract_between(r"there were <b>([\d.]+\s*(?:&nbsp;)?million)</b> cellular mobile connections", html)
    mobile_pen = extract_block_metric(
        r"(Mobile connections in the Russian Federation|adoption and use of connected devices and services in Russia)",
        r"equivalent to\s*<b>([\d.]+\s*(?:&nbsp;)?percent|[\d.]+%)</b>",
        html,
    )
    vk_users = extract_between(r"VK(?:</b> \(VKontakte\))? had <b>([\d.]+\s*(?:&nbsp;)?million)</b> (?:active users|monthly active users)", html)
    tiktok_users = extract_between(r"TikTok</b> had <b>([\d.]+\s*(?:&nbsp;)?million)</b> users aged <b>18 and above</b>", html)

    if social_users:
        social_pen_near = extract_after(
            re.escape(social_users),
            r"(?:equivalent to|equating to)\s*<b>([\d.]+\s*(?:&nbsp;)?percent|[\d.]+%)</b>",
            html,
        )
        social_pen = social_pen_near or social_pen
    if mobile_connections:
        mobile_pen_near = extract_after(
            re.escape(mobile_connections),
            r"equivalent to\s*<b>([\d.]+\s*(?:&nbsp;)?percent|[\d.]+%)</b>",
            html,
        )
        mobile_pen = mobile_pen_near or mobile_pen

    rows = [
        {"year": year, "metric": "internet_users", "value": parse_number(internet_users), "unit": "count", "platform": None, "source_url": url, "notes": internet_users},
        {"year": year, "metric": "internet_penetration", "value": parse_number((internet_pen or "").replace("&nbsp;", " ").replace("%", " percent")), "unit": "percent", "platform": None, "source_url": url, "notes": internet_pen},
        {"year": year, "metric": "social_media_users", "value": parse_number(social_users), "unit": "count", "platform": None, "source_url": url, "notes": social_users},
        {"year": year, "metric": "social_media_penetration", "value": parse_number((social_pen or "").replace("&nbsp;", " ").replace("%", " percent")), "unit": "percent", "platform": None, "source_url": url, "notes": social_pen},
        {"year": year, "metric": "mobile_connections", "value": parse_number(mobile_connections), "unit": "count", "platform": None, "source_url": url, "notes": mobile_connections},
        {"year": year, "metric": "mobile_connections_penetration", "value": parse_number((mobile_pen or "").replace("&nbsp;", " ").replace("%", " percent")), "unit": "percent", "platform": None, "source_url": url, "notes": mobile_pen},
        {"year": year, "metric": "platform_active_users", "value": parse_number((vk_users or "").replace("&nbsp;", " ")), "unit": "count", "platform": "VK", "source_url": url, "notes": vk_users},
        {"year": year, "metric": "platform_ad_or_active_users", "value": parse_number(tiktok_users), "unit": "count", "platform": "TikTok_18_plus", "source_url": url, "notes": tiktok_users},
    ]
    return rows


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for year in range(2021, 2027):
        rows.extend(fetch_year(year))
    pd.DataFrame(rows).to_csv(DATA_PATH, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
