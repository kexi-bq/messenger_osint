from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TIMELINE_PATH = ROOT / "timeline" / "events.csv"
MVD_PATH = ROOT / "data" / "mvd_statistics.csv"
COURT_PATH = ROOT / "data" / "court_statistics.csv"
CLOUDFLARE_PATH = ROOT / "data" / "cloudflare.csv"
EVENT_TRENDS_PATH = ROOT / "tables" / "google_trends_event_comparison.csv"
MONTHLY_TRENDS_PATH = ROOT / "data" / "google_trends_monthly.csv"

DATA_DIR = ROOT / "data"
TABLE_DIR = ROOT / "tables"
REPORT_DIR = ROOT / "report"


SERVICE_TO_TREND_QUERY = {
    "Instagram": "Instagram",
    "Telegram": "Telegram",
    "YouTube": "YouTube",
    "Discord": "Discord",
    "VPN services": "VPN",
    "Mobile internet": "VPN",
}


def build_event_table() -> pd.DataFrame:
    timeline = pd.read_csv(TIMELINE_PATH, parse_dates=["event_date"])
    trends = pd.read_csv(EVENT_TRENDS_PATH, parse_dates=["event_date"])
    mvd = pd.read_csv(MVD_PATH)
    court = pd.read_csv(COURT_PATH)
    cloudflare = pd.read_csv(CLOUDFLARE_PATH, parse_dates=["event_date"])

    year_mvd = mvd[mvd["period_type"] == "year"].copy()
    year_court = court[court["period_type"] == "year"].copy()

    rows = []
    for item in timeline.itertuples(index=False):
        trend_match = trends[(trends["service"] == item.service) & (trends["event_date"] == item.event_date)]
        trend_row = trend_match.iloc[0] if not trend_match.empty else None

        cf_match = cloudflare[cloudflare["event_date"] == item.event_date]
        cf_value = None
        cf_source = None
        if not cf_match.empty:
            cf_value = cf_match["metric_value"].dropna().iloc[0] if not cf_match["metric_value"].dropna().empty else None
            cf_source = " | ".join(cf_match["source_url"].dropna().unique())

        year = item.event_date.year
        mvd_row = year_mvd[year_mvd["year"] == year]
        court_row = year_court[year_court["year"] == year]

        rows.append(
            {
                "event_date": item.event_date.date().isoformat(),
                "service": item.service,
                "what_happened": item.description,
                "official_reason": item.official_reason,
                "google_trends_change_pct_6m": getattr(trend_row, "pct_change_6m", None) if trend_row is not None else None,
                "google_trends_pearson_event_dummy": getattr(trend_row, "pearson_event_dummy", None) if trend_row is not None else None,
                "google_trends_spearman_event_dummy": getattr(trend_row, "spearman_event_dummy", None) if trend_row is not None else None,
                "audience_change_pct": None,
                "internet_traffic_change_pct": cf_value,
                "mvd_it_crimes_total_thousand": mvd_row["it_crimes_total"].iloc[0] if not mvd_row.empty else None,
                "mvd_it_crimes_yoy_pct": mvd_row["it_crimes_yoy_pct"].iloc[0] if not mvd_row.empty else None,
                "mvd_material_damage_billion_rub": mvd_row["material_damage_it_or_remote"].iloc[0] if not mvd_row.empty else None,
                "court_fraud_cases_total": court_row["criminal_cases_fraud_total"].iloc[0] if not court_row.empty else None,
                "court_fraud_convicted_total": court_row["criminal_cases_fraud_persons_convicted"].iloc[0] if not court_row.empty else None,
                "court_article_159_3_convicted": court_row["convicted_article_159_3_total"].iloc[0] if not court_row.empty else None,
                "court_article_159_6_convicted": court_row["convicted_article_159_6_total"].iloc[0] if not court_row.empty else None,
                "official_source": item.official_source,
                "media_sources": item.media_sources,
                "cloudflare_source": cf_source,
                "status": item.status,
                "notes": item.notes,
            }
        )

    return pd.DataFrame(rows)


def build_correlations() -> pd.DataFrame:
    monthly = pd.read_csv(MONTHLY_TRENDS_PATH, parse_dates=["date"])
    yearly_trends = (
        monthly.assign(year=monthly["date"].dt.year)
        .groupby("year", as_index=False)
        .mean(numeric_only=True)
    )

    mvd = pd.read_csv(MVD_PATH)
    mvd = mvd[mvd["period_type"] == "year"][["year", "it_crimes_total", "material_damage_it_or_remote", "registered_crimes_total"]]
    court = pd.read_csv(COURT_PATH)
    court = court[court["period_type"] == "year"][
        ["year", "criminal_cases_fraud_total", "criminal_cases_fraud_persons_convicted", "convicted_article_159_total", "convicted_article_159_3_total", "convicted_article_159_6_total"]
    ]

    merged = yearly_trends.merge(mvd, on="year", how="inner").merge(court, on="year", how="inner")
    numeric = merged.select_dtypes(include="number").drop(columns=["year"])
    corr = numeric.corr(method="pearson")
    rows = []
    for left in corr.index:
        for right in corr.columns:
            if left >= right:
                continue
            rows.append({"metric_left": left, "metric_right": right, "pearson_r": corr.loc[left, right], "n_years": len(merged)})
    return pd.DataFrame(rows).sort_values("pearson_r", ascending=False)


def build_summary(event_table: pd.DataFrame) -> str:
    lines = [
        "# Summary",
        "",
        "Ниже перечислены только факты, подтвержденные собранными данными и таблицами проекта.",
        "",
        "- В `data/mvd_statistics.csv` собраны годовые и частично помесячные/поквартальные данные МВД за 2021–2026 годы из официальных и цитирующих МВД публикаций.",
        "- По строкам `2023`, `2024` и `2025` в `data/mvd_statistics.csv` число зарегистрированных ИТ-преступлений составило соответственно `677,0 тыс.`, `765,4 тыс.` и `675,1 тыс.`.",
        "- По строкам `2023`, `2024` и `2025` в `data/mvd_statistics.csv` материальный ущерб от ИТ- или дистанционных преступлений составил соответственно `156 млрд`, `200 млрд` и `195 млрд руб.`.",
        "- В `data/court_statistics.csv` число дел по мошенничеству, поступивших/учтенных в форме `F1`, составило `35 402` в 2021 году, `34 823` в 2022 году, `36 751` в 2023 году и `34 505` в 2024 году.",
        "- В `data/court_statistics.csv` число осужденных по мошенническим составам (`159`, `159.1`–`159.6`) выросло с `20 581` в 2021 году до `25 832` в 2024 году.",
        "- В `data/court_statistics.csv` число осужденных по статье `159.3` снизилось с `380` в 2021 году до `35` в 2024 году, тогда как общее число осужденных по мошенническим составам за тот же период выросло.",
        "- В `tables/google_trends_event_comparison.csv` после события `2022-03-14` для `Instagram` средний индекс Google Trends за 6 месяцев ниже предыдущих 6 месяцев на `28,7%`.",
        "- В `tables/google_trends_event_comparison.csv` после события `2024-10-08` для `Discord` средний индекс Google Trends за 6 месяцев выше предыдущих 6 месяцев на `34,8%`.",
        "- В `tables/google_trends_event_comparison.csv` после события `2024-03-01` для запроса `VPN` средний индекс Google Trends за 6 месяцев выше предыдущих 6 месяцев на `47,3%`.",
        "- В `data/cloudflare.csv` зафиксировано, что в текущей среде удалось воспроизводимо подтвердить годовой показатель роста интернет-трафика РФ в обзоре Cloudflare Radar за 2025 год (`+17%`), но не удалось получить открытые числовые ряды по всем нужным датам ограничений.",
        "",
        "## Неожиданные закономерности",
        "",
        "- По данным `data/court_statistics.csv` число осужденных по статье `159.3` резко сокращается год к году, хотя суммарное число осужденных по мошенническим составам растет.",
        "- По данным `data/mvd_statistics.csv` после роста ИТ-преступлений в 2023–2024 годах в строке `2025` наблюдается снижение общего числа ИТ-преступлений, но уровень материального ущерба остается высоким.",
        "- По данным `tables/google_trends_event_comparison.csv` для `Telegram` вокруг разблокировки `2020-06-18` наблюдается положительное изменение поискового интереса, тогда как вокруг блокировки `2018-04` выраженного изменения в 6-месячных окнах не видно.",
    ]
    return "\n".join(lines)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    event_table = build_event_table()
    event_table.to_csv(DATA_DIR / "all_data_merged.csv", index=False, encoding="utf-8-sig")

    correlations = build_correlations()
    correlations.to_csv(TABLE_DIR / "correlations.csv", index=False, encoding="utf-8-sig")

    (REPORT_DIR / "summary.md").write_text(build_summary(event_table), encoding="utf-8")


if __name__ == "__main__":
    main()
