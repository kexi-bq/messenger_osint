from __future__ import annotations

import shutil
import time
from pathlib import Path
from urllib.parse import quote_plus

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pytrends.request import TrendReq
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "tables"
GRAPHS_DIR = ROOT / "graphs"
RAW_DIR = ROOT / "raw_sources" / "google_trends_max_block"
REPORT_DIR = ROOT / "report"
VIDEO_DIR = ROOT / "video_assets"

TIMEFRAME = "2024-01-01 2026-06-30"
GEO = "RU"

KEYWORDS = [
    "блокировка сервисов",
    "блокировка мессенджеров",
    "замедление YouTube",
    "блокировка YouTube",
    "блокировка Telegram",
    "блокировка WhatsApp",
    "блокировка Discord",
    "VPN",
    "Роскомнадзор",
    "MAX мессенджер",
    "национальный мессенджер",
]

TIMELINE_ROWS = [
    {
        "date": "2025-03-25",
        "event_type": "announcement",
        "event_title": "VK подтвердил скорый запуск бета-версии MAX",
        "description": "ТАСС со ссылкой на пресс-службу VK сообщил о скором появлении бета-версии цифровой платформы MAX.",
        "source_url": "https://tass.ru/ekonomika/23491561",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Используется как первый публичный анонс, найденный в текущем наборе открытых источников.",
    },
    {
        "date": "2025-03-26",
        "event_type": "launch",
        "event_title": "Бета-версия MAX появилась в магазинах приложений",
        "description": "ТАСС сообщил о появлении бета-версии MAX в App Store, RuStore и Google Play.",
        "source_url": "https://tass.ru/ekonomika/23512795",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Используется как дата запуска приложения в публичном доступе.",
    },
    {
        "date": "2025-05-30",
        "event_type": "bill",
        "event_title": "В Госдуму внесены поправки о национальном цифровом сервисе",
        "description": "Сергей Боярский представил в Госдуму проект поправок о создании многофункционального цифрового сервиса.",
        "source_url": "https://tass.ru/obschestvo/24140935",
        "source_name": "ТАСС",
        "confidence_level": "medium",
        "notes": "Дата следует из публикации ТАСС от 4 июня 2025 года, где прямо сказано, что проект внесён 30 мая.",
    },
    {
        "date": "2025-06-04",
        "event_type": "official_statement",
        "event_title": "Шадаев связал MAX с будущим национальным мессенджером",
        "description": "Максут Шадаев сообщил о проработке сервисов для национального мессенджера и упомянул MAX как недавно выведенный на рынок российский мессенджер.",
        "source_url": "https://tass.ru/ekonomika/24138853",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Ключевое официальное заявление на совещании президента с правительством.",
    },
    {
        "date": "2025-06-06",
        "event_type": "official_explainer",
        "event_title": "Минцифры выпустило разъяснение о национальном мессенджере",
        "description": "В новостной ленте Минцифры опубликован материал «Национальный мессенджер: для чего нужен и как будет работать».",
        "source_url": "https://digital.gov.ru/news-feed?page=18&type=28",
        "source_name": "Минцифры России",
        "confidence_level": "medium",
        "notes": "Точная дата подтверждена сниппетом ленты Минцифры в поисковой выдаче.",
    },
    {
        "date": "2025-06-09",
        "event_type": "official_position",
        "event_title": "Минцифры: национальным мессенджером станет цифровая платформа MAX",
        "description": "В ленте Минцифры опубликована новость с прямым указанием, что цифровая платформа MAX станет национальным мессенджером.",
        "source_url": "https://digital.gov.ru/news-feed?themes%5B%5D=1276",
        "source_name": "Минцифры России",
        "confidence_level": "medium",
        "notes": "Точная дата подтверждена сниппетом ленты Минцифры.",
    },
    {
        "date": "2025-06-10",
        "event_type": "law_adopted",
        "event_title": "Госдума приняла закон о национальном мессенджере",
        "description": "Минцифры сообщило о принятии закона о создании национального многофункционального цифрового сервиса.",
        "source_url": "https://digital.gov.ru/news/gosduma-prinyala-zakon-o-naczionalnom-messendzhere",
        "source_name": "Минцифры России",
        "confidence_level": "high",
        "notes": "Официальная публикация Минцифры.",
    },
    {
        "date": "2025-06-24",
        "event_type": "law_published",
        "event_title": "Опубликован федеральный закон № 156-ФЗ",
        "description": "Официально опубликован закон о создании многофункционального сервиса обмена информацией.",
        "source_url": "https://publication.pravo.gov.ru/document/0001202506240021",
        "source_name": "Официальное опубликование правовых актов",
        "confidence_level": "high",
        "notes": "Закон не называет MAX напрямую в заголовке, но относится к правовой рамке национального мессенджера.",
    },
    {
        "date": "2025-07-25",
        "event_type": "integration",
        "event_title": "Объявлена интеграция Сферума в MAX к началу учебного года",
        "description": "Минпросвещения сообщило об интеграции Сферума в MAX к сентябрю 2025 года.",
        "source_url": "https://tass.ru/ekonomika/24615361",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Используется как дата начала массового продвижения через образовательный контур.",
    },
    {
        "date": "2025-07-28",
        "event_type": "official_statement",
        "event_title": "Горелкин публично отверг логику «блокировок ради MAX»",
        "description": "Антон Горелкин заявил, что MAX должен конкурировать за счёт функциональности, а не за счёт блокировок других приложений.",
        "source_url": "https://tass.ru/obschestvo/24647663",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Полезно для контекста публичных заявлений, но не используется как доказательство мотивов.",
    },
    {
        "date": "2025-08-06",
        "event_type": "integration",
        "event_title": "Объявлено о скорой интеграции MAX с Госуслугами",
        "description": "Антон Горелкин сообщил, что полная интеграция MAX с Госуслугами ожидается через несколько недель.",
        "source_url": "https://tass.ru/obschestvo/24718821",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Заявление депутата со ссылкой на разработчиков.",
    },
    {
        "date": "2025-08-07",
        "event_type": "integration_security",
        "event_title": "Шадаев сообщил о согласовании доступа MAX к инфраструктуре Госуслуг",
        "description": "Минцифры подтвердило согласование модели угроз с ФСБ для доступа MAX к инфраструктуре Госуслуг.",
        "source_url": "https://tass.ru/ekonomika/24732251",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Ключевой этап перед интеграцией госсервисов.",
    },
    {
        "date": "2025-08-19",
        "event_type": "promotion_metric",
        "event_title": "Сообщено о 18 млн зарегистрированных пользователей MAX",
        "description": "Пресс-служба платформы сообщила ТАСС о достижении отметки в 18 млн зарегистрированных пользователей.",
        "source_url": "https://tass.ru/obschestvo/24818491",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Используется как индикатор масштабного продвижения и распространения.",
    },
    {
        "date": "2025-08-20",
        "event_type": "integration_gosuslugi",
        "event_title": "В MAX запущены коды для входа на Госуслуги в тестовом режиме",
        "description": "Минцифры сообщило, что одноразовый код для входа на Госуслуги можно получать в MAX.",
        "source_url": "https://tass.ru/obschestvo/24828593",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Конкретная интеграция с госуслугами.",
    },
    {
        "date": "2025-08-20",
        "event_type": "promotion",
        "event_title": "Минцифры объявило о расширении списка предустановленных приложений с MAX",
        "description": "В новостной ленте Минцифры опубликована новость о расширении выбора предустановленных приложений; в список вошёл MAX.",
        "source_url": "https://digital.gov.ru/news/dlya-rossijskih-polzovatelej-rasshiritsya-vybor-predustanovlennyh-prilozhenij",
        "source_name": "Минцифры России",
        "confidence_level": "medium",
        "notes": "Точная дата подтверждена сниппетом поисковой выдачи.",
    },
    {
        "date": "2025-08-29",
        "event_type": "major_update",
        "event_title": "В MAX появились видеосообщения",
        "description": "Платформа объявила о запуске видеосообщений в формате «кружков».",
        "source_url": "https://tass.ru/obschestvo/24902245",
        "source_name": "ТАСС",
        "confidence_level": "high",
        "notes": "Используется как пример крупного продуктового обновления.",
    },
]

ANNOTATION_DATES = {
    "2025-03-25": "Анонс beta",
    "2025-03-26": "Появление в сторах",
    "2025-06-10": "Закон принят",
    "2025-06-24": "156-ФЗ",
    "2025-08-20": "Госуслуги в MAX",
}

VIDEO_KEYWORDS = [
    "MAX мессенджер",
    "национальный мессенджер",
    "VPN",
    "замедление YouTube",
    "Роскомнадзор",
]


_retry_init = Retry.__init__


def _patched_retry_init(self, *args, **kwargs):
    if "method_whitelist" in kwargs and "allowed_methods" not in kwargs:
        kwargs["allowed_methods"] = kwargs.pop("method_whitelist")
    return _retry_init(self, *args, **kwargs)


Retry.__init__ = _patched_retry_init


def ensure_dirs() -> None:
    for path in (DATA_DIR, TABLES_DIR, GRAPHS_DIR, RAW_DIR, REPORT_DIR, VIDEO_DIR):
        path.mkdir(parents=True, exist_ok=True)


def build_timeline() -> pd.DataFrame:
    frame = pd.DataFrame(TIMELINE_ROWS)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["date", "event_type", "event_title"]).reset_index(drop=True)
    frame.to_csv(DATA_DIR / "max_timeline.csv", index=False, encoding="utf-8-sig")
    return frame


def fetch_trends() -> pd.DataFrame:
    pytrends = TrendReq(hl="ru-RU", tz=180, retries=3, backoff_factor=0.5)
    rows: list[dict[str, object]] = []
    for keyword in KEYWORDS:
        pytrends.build_payload([keyword], timeframe=TIMEFRAME, geo=GEO)
        frame = pytrends.interest_over_time()
        if "isPartial" in frame.columns:
            frame = frame.drop(columns=["isPartial"])
        raw_path = RAW_DIR / f"{keyword.replace(' ', '_').replace('/', '_')}.csv"
        frame.to_csv(raw_path, encoding="utf-8-sig")
        for dt, value in frame[keyword].items():
            rows.append(
                {
                    "date": pd.Timestamp(dt).date().isoformat(),
                    "period_type": "week",
                    "keyword": keyword,
                    "mentions_count": float(value),
                    "source": "Google Trends index",
                    "source_url": f"https://trends.google.com/trends/explore?geo=RU&q={quote_plus(keyword)}",
                    "collection_method": "pytrends_interest_over_time",
                    "notes": "Weekly Google Trends search-interest index for RU; series fetched individually, so levels across different keywords are not strictly comparable.",
                }
            )
        time.sleep(2)
    result = pd.DataFrame(rows).sort_values(["keyword", "date"]).reset_index(drop=True)
    result.to_csv(DATA_DIR / "max_block_mentions.csv", index=False, encoding="utf-8-sig")
    return result


def build_event_comparison(timeline: pd.DataFrame, mentions: pd.DataFrame) -> pd.DataFrame:
    frame = mentions.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    rows: list[dict[str, object]] = []
    for event in timeline.itertuples(index=False):
        event_date = pd.Timestamp(event.date)
        for keyword, subset in frame.groupby("keyword"):
            subset = subset.sort_values("date")
            before_30 = subset[(subset["date"] < event_date) & (subset["date"] >= event_date - pd.Timedelta(days=30))]
            after_30 = subset[(subset["date"] >= event_date) & (subset["date"] < event_date + pd.Timedelta(days=30))]
            before_90 = subset[(subset["date"] < event_date) & (subset["date"] >= event_date - pd.Timedelta(days=90))]
            after_90 = subset[(subset["date"] >= event_date) & (subset["date"] < event_date + pd.Timedelta(days=90))]
            before_30_mean = before_30["mentions_count"].mean() if not before_30.empty else np.nan
            after_30_mean = after_30["mentions_count"].mean() if not after_30.empty else np.nan
            before_90_mean = before_90["mentions_count"].mean() if not before_90.empty else np.nan
            after_90_mean = after_90["mentions_count"].mean() if not after_90.empty else np.nan
            pct_30 = ((after_30_mean - before_30_mean) / before_30_mean * 100) if pd.notna(before_30_mean) and before_30_mean != 0 else np.nan
            pct_90 = ((after_90_mean - before_90_mean) / before_90_mean * 100) if pd.notna(before_90_mean) and before_90_mean != 0 else np.nan
            rows.append(
                {
                    "event_date": event_date.date().isoformat(),
                    "event_title": event.event_title,
                    "event_type": event.event_type,
                    "keyword": keyword,
                    "before_mean_30d": before_30_mean,
                    "after_mean_30d": after_30_mean,
                    "pct_change_30d": pct_30,
                    "before_mean_90d": before_90_mean,
                    "after_mean_90d": after_90_mean,
                    "pct_change_90d": pct_90,
                    "source": "Google Trends weekly index around MAX event dates",
                    "notes": "30d/90d windows use weekly Google Trends points; interpret as information-background comparison, not absolute mention counts.",
                }
            )
    result = pd.DataFrame(rows).sort_values(["event_date", "keyword"]).reset_index(drop=True)
    result.to_csv(TABLES_DIR / "max_mentions_event_comparison.csv", index=False, encoding="utf-8-sig")
    return result


def make_plot(mentions: pd.DataFrame, timeline: pd.DataFrame, keywords: list[str], out_path: Path, title: str, subtitle: str) -> None:
    frame = mentions[mentions["keyword"].isin(keywords)].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(15, 8))

    for keyword in keywords:
        subset = frame[frame["keyword"] == keyword].sort_values("date")
        if subset.empty:
            continue
        ax.plot(subset["date"], subset["mentions_count"], linewidth=2, label=keyword)

    important_dates = timeline[timeline["date"].astype(str).isin(ANNOTATION_DATES.keys())].copy()
    for event in timeline.itertuples(index=False):
        ax.axvline(pd.Timestamp(event.date), color="#7f8c8d", alpha=0.15, linewidth=1)

    for event in important_dates.itertuples(index=False):
        label = ANNOTATION_DATES[pd.Timestamp(event.date).date().isoformat()]
        ax.axvline(pd.Timestamp(event.date), color="#c0392b", alpha=0.45, linewidth=1.5)
        ymax = ax.get_ylim()[1]
        ax.text(
            pd.Timestamp(event.date),
            ymax * 0.96,
            label,
            rotation=90,
            va="top",
            ha="right",
            fontsize=9,
            color="#922b21",
        )

    ax.set_title(title, fontsize=15)
    ax.text(
        0.01,
        0.98,
        subtitle,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#555555",
    )
    ax.set_ylabel("Google Trends index")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45, ha="right")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def add_event_shapes(fig: go.Figure, timeline: pd.DataFrame, y_max: float, annotate: bool = True) -> None:
    for event in timeline.itertuples(index=False):
        x_value = pd.Timestamp(event.date)
        color = "rgba(127,140,141,0.22)"
        width = 1
        if pd.Timestamp(event.date).date().isoformat() in ANNOTATION_DATES:
            color = "rgba(192,57,43,0.45)"
            width = 2
        fig.add_vline(x=x_value, line_color=color, line_width=width)
        if annotate and pd.Timestamp(event.date).date().isoformat() in ANNOTATION_DATES:
            fig.add_annotation(
                x=x_value,
                y=y_max,
                text=ANNOTATION_DATES[pd.Timestamp(event.date).date().isoformat()],
                showarrow=False,
                textangle=-90,
                xanchor="right",
                yanchor="top",
                font={"size": 10, "color": "#922b21"},
            )


def make_interactive_plot(
    mentions: pd.DataFrame,
    timeline: pd.DataFrame,
    keywords: list[str],
    out_path: Path,
    title: str,
    subtitle: str,
) -> None:
    frame = mentions[mentions["keyword"].isin(keywords)].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    fig = go.Figure()

    y_max = float(frame["mentions_count"].max()) if not frame.empty else 100.0
    colors = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#9467bd",
        "#ff7f0e",
        "#8c564b",
        "#e377c2",
        "#17becf",
        "#7f7f7f",
        "#bcbd22",
        "#393b79",
    ]

    for idx, keyword in enumerate(keywords):
        subset = frame[frame["keyword"] == keyword].sort_values("date")
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["date"],
                y=subset["mentions_count"],
                mode="lines",
                name=keyword,
                line={"width": 2.5, "color": colors[idx % len(colors)]},
                hovertemplate="%{x|%Y-%m-%d}<br>%{fullData.name}: %{y}<extra></extra>",
            )
        )

    add_event_shapes(fig, timeline, y_max)
    fig.update_layout(
        title={"text": f"{title}<br><sup>{subtitle}</sup>", "x": 0.01, "xanchor": "left"},
        xaxis_title="Date",
        yaxis_title="Google Trends index",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "itemclick": "toggle",
            "itemdoubleclick": "toggleothers",
        },
        margin={"l": 60, "r": 30, "t": 100, "b": 60},
        template="plotly_white",
    )
    fig.write_html(str(out_path), include_plotlyjs="cdn")


def make_animated_plot(
    mentions: pd.DataFrame,
    timeline: pd.DataFrame,
    keywords: list[str],
    out_path: Path,
    title: str,
    subtitle: str,
) -> None:
    frame = mentions[mentions["keyword"].isin(keywords)].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    unique_dates = sorted(frame["date"].drop_duplicates())
    colors = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#9467bd",
        "#ff7f0e",
        "#8c564b",
        "#e377c2",
        "#17becf",
        "#7f7f7f",
        "#bcbd22",
        "#393b79",
    ]
    y_max = float(frame["mentions_count"].max()) if not frame.empty else 100.0

    fig = go.Figure()
    initial_date = unique_dates[0] if unique_dates else None

    for idx, keyword in enumerate(keywords):
        subset = frame[frame["keyword"] == keyword].sort_values("date")
        if subset.empty:
            continue
        if initial_date is not None:
            initial_subset = subset[subset["date"] <= initial_date]
        else:
            initial_subset = subset.head(0)
        fig.add_trace(
            go.Scatter(
                x=initial_subset["date"],
                y=initial_subset["mentions_count"],
                mode="lines",
                name=keyword,
                line={"width": 2.5, "color": colors[idx % len(colors)]},
                hovertemplate="%{x|%Y-%m-%d}<br>%{fullData.name}: %{y}<extra></extra>",
            )
        )

    frames = []
    steps = []
    for current_date in unique_dates:
        traces = []
        for idx, keyword in enumerate(keywords):
            subset = frame[(frame["keyword"] == keyword) & (frame["date"] <= current_date)].sort_values("date")
            traces.append(
                go.Scatter(
                    x=subset["date"],
                    y=subset["mentions_count"],
                    mode="lines",
                    name=keyword,
                    line={"width": 2.5, "color": colors[idx % len(colors)]},
                )
            )
        frame_name = current_date.strftime("%Y-%m-%d")
        frames.append(go.Frame(data=traces, name=frame_name))
        steps.append(
            {
                "label": current_date.strftime("%Y-%m-%d"),
                "method": "animate",
                "args": [
                    [frame_name],
                    {
                        "mode": "immediate",
                        "frame": {"duration": 120, "redraw": True},
                        "transition": {"duration": 0},
                    },
                ],
            }
        )

    fig.frames = frames
    add_event_shapes(fig, timeline, y_max, annotate=False)
    fig.update_layout(
        title={"text": f"{title}<br><sup>{subtitle}</sup>", "x": 0.01, "xanchor": "left"},
        xaxis_title="Date",
        yaxis_title="Google Trends index",
        hovermode="x unified",
        template="plotly_white",
        margin={"l": 60, "r": 30, "t": 100, "b": 120},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {"frame": {"duration": 160, "redraw": True}, "transition": {"duration": 0}, "fromcurrent": True},
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
                "x": 0.0,
                "y": -0.18,
                "xanchor": "left",
                "yanchor": "top",
            }
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "Date: "},
                "pad": {"t": 45},
                "steps": steps,
            }
        ],
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "itemclick": "toggle",
            "itemdoubleclick": "toggleothers",
        },
    )
    fig.write_html(str(out_path), include_plotlyjs="cdn")


def build_summary(timeline: pd.DataFrame, comparison: pd.DataFrame) -> None:
    focus_keywords = ["MAX мессенджер", "национальный мессенджер", "VPN", "замедление YouTube", "Роскомнадзор"]
    focus = comparison[comparison["keyword"].isin(focus_keywords)].copy()
    focus = focus.sort_values("pct_change_30d", ascending=False)
    top_spikes = focus.head(8)
    nearby_max = timeline[timeline["date"] >= pd.Timestamp("2025-06-01")].copy()
    mentions = pd.read_csv(DATA_DIR / "max_block_mentions.csv")
    peak_map: dict[str, tuple[str, float]] = {}
    for keyword, subset in mentions.groupby("keyword"):
        top = subset.sort_values("mentions_count", ascending=False).head(1)
        if not top.empty:
            peak_map[keyword] = (str(top.iloc[0]["date"]), float(top.iloc[0]["mentions_count"]))

    lines = [
        "# MAX and Mentions Summary",
        "",
        "## Что проверяли",
        "",
        "- Проверяли, как по времени соотносятся ключевые события вокруг MAX и изменение информационного фона по запросам о блокировках, замедлениях, VPN и отдельных сервисах.",
        "- Анализ касается только временного совпадения и динамики упоминаний/поискового интереса.",
        "",
        "## Какие источники использовали",
        "",
        "- Хронология MAX: ТАСС, Минцифры России, официальный портал публикации правовых актов.",
        "- Динамика упоминаний: Google Trends weekly index по России, выгрузка через `pytrends`.",
        "",
        "## Какие всплески нашли",
        "",
        f"- По запросу `национальный мессенджер` максимум weekly index приходится на неделю `{peak_map['национальный мессенджер'][0]}`; это рядом с июньским кластером событий MAX (`2025-06-04` — `2025-06-10`).",
        f"- По запросу `MAX мессенджер` максимум weekly index приходится на неделю `{peak_map['MAX мессенджер'][0]}`; это рядом с августовским блоком интеграций и продвижения MAX.",
        f"- В том же наборе пик запроса `блокировка WhatsApp` тоже приходится на неделю `{peak_map['блокировка WhatsApp'][0]}`; на графике это выглядит как временное совпадение с августовским пиком вокруг MAX.",
        f"- Пик запроса `замедление YouTube` приходится на неделю `{peak_map['замедление YouTube'][0]}`, а пик `блокировка Discord` — на неделю `{peak_map['блокировка Discord'][0]}`; оба всплеска происходят раньше основного кластера событий MAX.",
        f"- Пики запроса `VPN` в этом наборе приходятся на конец марта и начало апреля 2026 года, то есть позже июньско-августовского блока событий MAX.",
        "",
    ]

    for row in top_spikes.itertuples(index=False):
        if pd.isna(row.pct_change_30d):
            continue
        lines.append(
            f"- После события `{row.event_date}` (`{row.event_title}`) по запросу `{row.keyword}` 30-дневное среднее weekly index изменилось на `{row.pct_change_30d:.1f}%`."
        )

    lines.extend(
        [
            "",
            "## Какие события MAX попали рядом по времени",
            "",
        ]
    )

    for row in nearby_max.itertuples(index=False):
        lines.append(f"- `{pd.Timestamp(row.date).date().isoformat()}`: {row.event_title}.")

    lines.extend(
        [
            "",
            "## Ограничения данных",
            "",
            "- В `max_block_mentions.csv` используются индексы Google Trends, а не абсолютное число публикаций или сообщений.",
            "- Запросы выгружались по отдельности; поэтому уровни между разными ключевыми словами сопоставимы по времени всплесков, но не как прямое сравнение масштаба.",
            "- Хронология MAX собрана из открытых публикаций и официальных сообщений, часть дат подтверждена через ленты/сниппеты официальных сайтов.",
            "",
            "## Почему нельзя делать вывод о мотивах",
            "",
            "- На графике можно видеть временное совпадение или расхождение событий MAX и информационных всплесков.",
            "- Это не доказывает, что одно событие вызвало другое.",
            "- Данные показывают информационный фон, а не намерения участников процесса.",
        ]
    )

    (REPORT_DIR / "max_mentions_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    timeline = build_timeline()
    mentions = fetch_trends()
    comparison = build_event_comparison(timeline, mentions)

    make_plot(
        mentions,
        timeline,
        KEYWORDS,
        GRAPHS_DIR / "max_mentions_timeline.png",
        "MAX and information background around restrictions",
        "Weekly Google Trends index, RU. Separate query series; timing of spikes is comparable, absolute levels are not. Temporary coincidence does not prove causality.",
    )
    make_plot(
        mentions,
        timeline,
        VIDEO_KEYWORDS,
        VIDEO_DIR / "max_mentions_timeline_video.png",
        "MAX and information background",
        "Weekly Google Trends index (RU). Temporary coincidence does not prove causality.",
    )
    make_interactive_plot(
        mentions,
        timeline,
        KEYWORDS,
        GRAPHS_DIR / "max_mentions_timeline_interactive.html",
        "MAX and information background around restrictions",
        "Interactive version: click legend items to show/hide lines. Temporary coincidence does not prove causality.",
    )
    make_animated_plot(
        mentions,
        timeline,
        KEYWORDS,
        GRAPHS_DIR / "max_mentions_timeline_animated.html",
        "MAX and information background around restrictions",
        "Animated version: play timeline growth and toggle lines in legend. Temporary coincidence does not prove causality.",
    )
    build_summary(timeline, comparison)


if __name__ == "__main__":
    main()
