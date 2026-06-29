from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = ROOT / "graphs"
VIDEO_DIR = ROOT / "video_assets"
DATA_DIR = ROOT / "data"


def build_datareportal_social_graph() -> Path:
    df = pd.read_csv(DATA_DIR / "datareportal.csv")
    internet = df[df["metric"] == "internet_users"][["year", "value"]].dropna()
    social = df[df["metric"] == "social_media_users"][["year", "value"]].dropna()

    plt.figure(figsize=(10, 5))
    plt.plot(internet["year"], internet["value"] / 1_000_000, marker="o", linewidth=2, label="Internet users")
    plt.plot(social["year"], social["value"] / 1_000_000, marker="o", linewidth=2, label="Social media users")
    plt.title("DataReportal: internet and social media users in Russia")
    plt.xlabel("Year")
    plt.ylabel("Millions")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    out = GRAPH_DIR / "datareportal_social_media.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def copy_assets() -> list[str]:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    datareportal_graph = build_datareportal_social_graph()
    selected = [
        GRAPH_DIR / "vpn_interest_vs_block_events.png",
        GRAPH_DIR / "mvd_it_crimes_yearly.png",
        GRAPH_DIR / "court_fraud_articles_breakdown.png",
        datareportal_graph,
        GRAPH_DIR / "platform_migration.png",
        GRAPH_DIR / "similarweb_services_visits.png",
        GRAPH_DIR / "google_trends_instagram.png",
        GRAPH_DIR / "google_trends_youtube.png",
    ]
    copied: list[str] = []
    for src in selected:
        dst = VIDEO_DIR / src.name
        shutil.copy2(src, dst)
        copied.append(dst.name)
    return copied


def write_readme(copied: list[str]) -> None:
    text = """# Video Assets

- `vpn_interest_vs_block_events.png`: ставить в блоке про всплеск интереса к VPN после ограничений.
- `mvd_it_crimes_yearly.png`: ставить в блоке про рост ИТ-преступлений по данным МВД.
- `court_fraud_articles_breakdown.png`: ставить в блоке про судебную статистику и статью 159.3.
- `datareportal_social_media.png`: ставить между блоком сервисов и МВД как общий фон по цифровой аудитории.
- `platform_migration.png`: ставить в блоке про платформы и возможную миграцию интереса.
- `similarweb_services_visits.png`: запасной кадр для блока про альтернативы и текущую веб-аудиторию.
- `google_trends_instagram.png`: короткая вставка в момент разговора про Instagram после марта 2022 года.
- `google_trends_youtube.png`: короткая вставка в момент разговора про YouTube после июля 2024 года.

Все графики показывают корреляции и динамику из доступных открытых данных. Они не используются как доказательство причинности.
"""
    (VIDEO_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    copied = copy_assets()
    write_readme(copied)


if __name__ == "__main__":
    main()
