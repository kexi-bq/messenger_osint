from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = ROOT / "graphs"


def plot_mvd() -> None:
    df = pd.read_csv(ROOT / "data" / "mvd_statistics.csv")
    yearly = df[df["period_type"] == "year"].sort_values("year")

    plt.figure(figsize=(10, 5))
    plt.plot(yearly["year"], yearly["it_crimes_total"], marker="o", linewidth=2)
    plt.title("МВД: зарегистрированные ИТ-преступления")
    plt.xlabel("Год")
    plt.ylabel("Тыс. преступлений")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "mvd_it_crimes_yearly.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(yearly["year"], yearly["material_damage_it_or_remote"], marker="o", linewidth=2, color="#b24a2a")
    plt.title("МВД: материальный ущерб от ИТ/дистанционных преступлений")
    plt.xlabel("Год")
    plt.ylabel("Млрд руб.")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "mvd_damage_yearly.png", dpi=150)
    plt.close()


def plot_court() -> None:
    df = pd.read_csv(ROOT / "data" / "court_statistics.csv")
    yearly = df[df["period_type"] == "year"].sort_values("year")

    plt.figure(figsize=(10, 5))
    plt.plot(yearly["year"], yearly["criminal_cases_fraud_total"], marker="o", linewidth=2, label="Дела по мошенничеству")
    plt.plot(yearly["year"], yearly["criminal_cases_fraud_persons_convicted"], marker="o", linewidth=2, label="Осуждено лиц")
    plt.title("Судебная статистика: мошенничество")
    plt.xlabel("Год")
    plt.ylabel("Количество")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "court_fraud_cases_and_convicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(yearly["year"], yearly["convicted_fraud_articles_total"], marker="o", linewidth=2, label="159-159.6")
    plt.plot(yearly["year"], yearly["convicted_article_159_3_total"], marker="o", linewidth=2, label="159.3")
    plt.plot(yearly["year"], yearly["convicted_article_159_6_total"], marker="o", linewidth=2, label="159.6")
    plt.title("Осужденные по мошенническим составам")
    plt.xlabel("Год")
    plt.ylabel("Количество осужденных")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "court_fraud_articles_breakdown.png", dpi=150)
    plt.close()


def main() -> None:
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    plot_mvd()
    plot_court()


if __name__ == "__main__":
    main()
