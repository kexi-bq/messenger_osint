from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = ROOT / "graphs"
DATA_DIR = ROOT / "data"
TABLE_DIR = ROOT / "tables"
REPORT_DIR = ROOT / "report"


def plot_similarweb_services() -> None:
    df = pd.read_csv(DATA_DIR / "similarweb.csv")
    snap = df[df["collection_method"] == "supplementary_semrush_meta_snapshot"].copy()
    snap = snap.dropna(subset=["visits"])
    snap = snap.groupby("service", as_index=False)["visits"].sum().sort_values("visits", ascending=False)

    plt.figure(figsize=(10, 5))
    plt.bar(snap["service"], snap["visits"] / 1_000_000, color="#3d7ea6")
    plt.ylabel("Visits, millions")
    plt.title("Website traffic snapshots for selected services, May 2026")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "similarweb_services_visits.png", dpi=150)
    plt.close()


def plot_tgstat_keywords() -> None:
    df = pd.read_csv(DATA_DIR / "tgstat.csv")
    keyword_rows = df[df["metric"] == "keyword_mentions"].copy()
    available = keyword_rows.dropna(subset=["value"])

    plt.figure(figsize=(10, 5))
    if available.empty:
        plt.text(
            0.5,
            0.5,
            "No reproducible public TGStat keyword counts\navailable from this environment.\nManual browser extraction required.",
            ha="center",
            va="center",
            fontsize=12,
        )
        plt.axis("off")
    else:
        plt.bar(available["keyword"], available["value"])
        plt.xticks(rotation=20)
        plt.ylabel("Mentions")
    plt.title("TGStat keyword mentions")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "tgstat_keywords.png", dpi=150)
    plt.close()


def plot_platform_migration() -> None:
    trends = pd.read_csv(DATA_DIR / "google_trends_monthly.csv", parse_dates=["date"])
    keep = ["YouTube", "Rutube", "VK Видео", "Instagram", "Telegram", "Discord", "VPN"]
    available = [col for col in keep if col in trends.columns]

    plt.figure(figsize=(11, 6))
    for col in available:
        subset = trends[["date", col]].dropna()
        plt.plot(subset["date"], subset[col], label=col, linewidth=1.8)
    for dt, label in [("2022-03-14", "Instagram block"), ("2024-07-25", "YouTube slowdown"), ("2024-10-08", "Discord block")]:
        plt.axvline(pd.to_datetime(dt), linestyle="--", linewidth=1, color="#777")
    plt.legend(ncol=2)
    plt.title("Google Trends series around blocked and alternative platforms")
    plt.ylabel("Interest index")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "platform_migration.png", dpi=150)
    plt.close()


def plot_vpn_vs_events() -> None:
    trends = pd.read_csv(DATA_DIR / "google_trends_monthly.csv", parse_dates=["date"])
    timeline = pd.read_csv(ROOT / "timeline" / "events.csv", parse_dates=["event_date"])
    vpn = trends[["date", "VPN"]].dropna()

    plt.figure(figsize=(11, 5))
    plt.plot(vpn["date"], vpn["VPN"], color="#b24a2a", linewidth=2)
    event_subset = timeline[timeline["service"].isin(["Instagram", "YouTube", "Discord", "VPN services", "Mobile internet", "Twitter"])]
    for row in event_subset.itertuples(index=False):
        plt.axvline(row.event_date, linestyle="--", linewidth=0.8, color="#999")
    plt.title("Google Trends: VPN interest vs block-related events")
    plt.ylabel("Interest index")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "vpn_interest_vs_block_events.png", dpi=150)
    plt.close()


def update_merged() -> None:
    merged = pd.read_csv(DATA_DIR / "all_data_merged.csv")
    for col in [
        "web_snapshot_visits_2026_05",
        "web_snapshot_visits_2026_05_x",
        "web_snapshot_visits_2026_05_y",
        "datareportal_social_media_users",
        "datareportal_social_media_users_x",
        "datareportal_social_media_users_y",
        "datareportal_internet_users",
        "datareportal_internet_users_x",
        "datareportal_internet_users_y",
    ]:
        if col in merged.columns:
            merged = merged.drop(columns=[col])
    semrush = pd.read_csv(DATA_DIR / "similarweb.csv")
    semrush = (
        semrush[semrush["collection_method"] == "supplementary_semrush_meta_snapshot"][["service", "visits"]]
        .groupby("service", as_index=False)["visits"]
        .sum()
        .rename(columns={"visits": "web_snapshot_visits_2026_05"})
    )
    datareportal = pd.read_csv(DATA_DIR / "datareportal.csv")
    social = datareportal[(datareportal["metric"] == "social_media_users")][["year", "value"]].rename(columns={"value": "datareportal_social_media_users"})
    internet = datareportal[(datareportal["metric"] == "internet_users")][["year", "value"]].rename(columns={"value": "datareportal_internet_users"})

    merged["year"] = pd.to_datetime(merged["event_date"]).dt.year
    merged = merged.merge(semrush, on="service", how="left")
    merged = merged.merge(social, on="year", how="left")
    merged = merged.merge(internet, on="year", how="left")
    merged.to_csv(DATA_DIR / "all_data_merged.csv", index=False, encoding="utf-8-sig")


def update_correlations() -> None:
    corr = pd.read_csv(TABLE_DIR / "correlations.csv")
    datareportal = pd.read_csv(DATA_DIR / "datareportal.csv")
    social = datareportal[datareportal["metric"] == "social_media_users"][["year", "value"]].rename(columns={"value": "social_media_users"})
    internet = datareportal[datareportal["metric"] == "internet_users"][["year", "value"]].rename(columns={"value": "internet_users"})
    trends = pd.read_csv(DATA_DIR / "google_trends_monthly.csv", parse_dates=["date"])
    yearly_trends = trends.assign(year=trends["date"].dt.year).groupby("year", as_index=False).mean(numeric_only=True)
    mvd = pd.read_csv(DATA_DIR / "mvd_statistics.csv")
    mvd = mvd[mvd["period_type"] == "year"][["year", "it_crimes_total", "material_damage_it_or_remote"]]
    merged = yearly_trends.merge(mvd, on="year", how="inner").merge(social, on="year", how="left").merge(internet, on="year", how="left")
    numeric = merged.select_dtypes(include="number").drop(columns=["year"])
    extra = numeric.corr(method="pearson")
    rows = []
    for left in extra.index:
        for right in extra.columns:
            if left >= right:
                continue
            rows.append({"metric_left": left, "metric_right": right, "pearson_r": extra.loc[left, right], "n_years": len(merged)})
    combined = pd.concat([corr, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(subset=["metric_left", "metric_right"], keep="last")
    combined.sort_values("pearson_r", ascending=False).to_csv(TABLE_DIR / "correlations.csv", index=False, encoding="utf-8-sig")


def update_reports() -> None:
    summary_path = REPORT_DIR / "summary.md"
    summary = summary_path.read_text(encoding="utf-8")
    addition = "\n- В `data/similarweb.csv` создан шаблон помесячного сбора по 8 доменам и добавлены публичные snapshot-значения посещаемости за `2026-05` из открытых страниц Semrush как вспомогательный слой, потому что Similarweb отдавал `403` в этой среде.\n- В `data/datareportal.csv` собраны годовые срезы DataReportal по России за `2021–2026` годы по интернет-пользователям, соцсетям и мобильным подключениям.\n- В `data/tgstat.csv` зафиксированы публичные snapshot-оценки масштаба каталога TGStat и созданы строки для ручного сбора keyword-метрик.\n- В `data/wordstat.csv` создан шаблон помесячной выгрузки Wordstat по заданным запросам; автоматическая историческая выгрузка в этой среде недоступна.\n"
    if addition.strip() not in summary:
        summary = summary.rstrip() + "\n" + addition
    summary_path.write_text(summary, encoding="utf-8")

    final_path = REPORT_DIR / "final_report.md"
    final_text = final_path.read_text(encoding="utf-8")
    extra = "\n## 7. Дополнительные источники аудитории и миграции\n\n- `data/similarweb.csv`: Similarweb-шаблон по доменам `youtube.com`, `telegram.org`, `t.me`, `discord.com`, `instagram.com`, `rutube.ru`, `vk.com`, `dzen.ru`; автоматический сбор из Similarweb заблокирован, поэтому добавлены вспомогательные snapshot-строки из открытых страниц Semrush.\n- `data/tgstat.csv`: зафиксированы доступные публичные snapshot-показатели масштаба TGStat и строки под ручной сбор keyword-метрик.\n- `data/datareportal.csv`: добавлены годовые срезы DataReportal по России за 2021–2026 годы.\n- `data/wordstat.csv`: создан шаблон под ручной сбор из Wordstat.\n"
    if extra.strip() not in final_text:
        final_text = final_text.rstrip() + "\n" + extra
    final_path.write_text(final_text, encoding="utf-8")


def main() -> None:
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    plot_similarweb_services()
    plot_tgstat_keywords()
    plot_platform_migration()
    plot_vpn_vs_events()
    update_merged()
    update_correlations()
    update_reports()


if __name__ == "__main__":
    main()
