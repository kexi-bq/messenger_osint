from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw_sources" / "court"
DATA_PATH = ROOT / "data" / "court_statistics.csv"

FILES = [
    ("2021", "year", "f1", "https://cdep.ru/userimages/Statistika_2021/F1-svod_vse_sudy-2021.xls"),
    ("2021", "year", "k3", "https://cdep.ru/userimages/Statistika_2021/k3-svod_vse_sudy-2021.xls"),
    ("2022", "year", "f1", "https://cdep.ru/userimages/Statistika_2022/F1-svod_vse_sudy-2022.xls"),
    ("2022", "year", "k3", "https://cdep.ru/userimages/Statistika_2022/k3-svod_vse_sudy-2022.xls"),
    ("2023", "year", "f1", "https://cdep.ru/userimages/Statistika_2023/F1-svod_vse_sudy-2023.xls"),
    ("2023", "year", "k3", "https://cdep.ru/userimages/Statistika_2023/k3-svod_vse_sudy-2023.xls"),
    ("2024", "year", "f1", "https://cdep.ru/userimages/Statistika_2024/F1-svod_vse_sudy-2024.xls"),
    ("2024", "year", "k3", "https://cdep.ru/userimages/Statistika_2024/k3-svod_vse_sudy-2024.xls"),
    ("2025", "half_year_1", "f1", "https://cdep.ru/userimages/Statistika_2025/F1-svod_vse_sudy-1-2025.xls"),
    ("2025", "half_year_1", "k3", "https://cdep.ru/userimages/Statistika_2025/k3-svod_vse_sudy-1-2025.xls"),
]

USER_AGENT = {"User-Agent": "Mozilla/5.0", "Referer": "https://cdep.ru/"}


def download_file(url: str, path: Path) -> None:
    if path.exists():
        return
    response = requests.get(url, headers=USER_AGENT, timeout=30, verify=False)
    response.raise_for_status()
    path.write_bytes(response.content)


def load_sheet(path: Path, sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name, header=None)


def extract_f1_metrics(df: pd.DataFrame) -> dict[str, float]:
    fraud_row = df[df[0].astype(str).str.fullmatch("Мошенничество", na=False)].iloc[0]
    total_row = df[df[0].astype(str).str.contains("ВСЕГО", na=False)].iloc[0]
    return {
        "criminal_cases_fraud_total": float(fraud_row[6]),
        "criminal_cases_fraud_convicted_disposals": float(fraud_row[7]),
        "criminal_cases_fraud_terminated": float(fraud_row[8]),
        "criminal_cases_fraud_compulsory_measures": float(fraud_row[9]),
        "criminal_cases_fraud_returned_to_prosecutor": float(fraud_row[10]),
        "criminal_cases_fraud_transferred": float(fraud_row[11]),
        "criminal_cases_fraud_persons_convicted": float(fraud_row[15]),
        "criminal_cases_fraud_persons_acquitted": float(fraud_row[16]),
        "criminal_cases_fraud_rehabilitative_termination": float(fraud_row[17]),
        "criminal_cases_fraud_other_termination": float(fraud_row[19]),
        "criminal_cases_total_all_articles": float(total_row[6]),
        "criminal_cases_total_persons_convicted_all_articles": float(total_row[15]),
        "criminal_cases_total_persons_acquitted_all_articles": float(total_row[16]),
    }


def extract_k3_metrics(df: pd.DataFrame) -> dict[str, float]:
    fraud_mask = df[1].astype(str).str.contains(r"159(?:\.|\s|,)", regex=True, na=False) | df[0].astype(str).str.contains("Мошенничество", na=False)
    fraud_rows = df[fraud_mask].copy()
    fraud_rows = fraud_rows[pd.to_numeric(fraud_rows[3], errors="coerce").notna()]

    def sum_by_article(pattern: str) -> float:
        rows = df[df[1].astype(str).str.contains(pattern, regex=True, na=False)]
        return float(pd.to_numeric(rows[3], errors="coerce").fillna(0).sum())

    total_convicted = float(pd.to_numeric(fraud_rows[3], errors="coerce").fillna(0).sum())
    total_women = float(pd.to_numeric(fraud_rows[4], errors="coerce").fillna(0).sum())
    return {
        "convicted_fraud_articles_total": total_convicted,
        "convicted_fraud_articles_women": total_women,
        "convicted_article_159_3_total": sum_by_article(r"159\.3"),
        "convicted_article_159_6_total": sum_by_article(r"159\.6"),
        "convicted_article_159_total": sum_by_article(r"159 ч"),
        "convicted_article_159_1_total": sum_by_article(r"159\.1"),
        "convicted_article_159_2_total": sum_by_article(r"159\.2"),
        "convicted_article_159_5_total": sum_by_article(r"159\.5"),
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    grouped: dict[tuple[str, str], dict[str, object]] = {}

    for year, period_type, file_kind, url in FILES:
        local_path = RAW_DIR / Path(url).name
        download_file(url, local_path)

        key = (year, period_type)
        grouped.setdefault(
            key,
            {
                "year": int(year),
                "period_type": period_type,
                "source_url_f1": None,
                "source_url_k3": None,
                "source_org": "Судебный департамент при Верховном Суде РФ",
            },
        )

        if file_kind == "f1":
            section = load_sheet(local_path, "Раздел 1")
            grouped[key].update(extract_f1_metrics(section))
            grouped[key]["source_url_f1"] = url
        else:
            section = load_sheet(local_path, "Раздел 7 (Гл. 21)")
            grouped[key].update(extract_k3_metrics(section))
            grouped[key]["source_url_k3"] = url

    frame = pd.DataFrame(grouped.values()).sort_values(["year", "period_type"])
    frame["notes"] = (
        "F1: движение уголовных дел по первой инстанции; "
        "K3 (форма 10-а): число осужденных по статьям УК. "
        "Для 2025 доступны данные только за 1 полугодие."
    )
    frame.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
