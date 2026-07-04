from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "tables"
GRAPHS_DIR = ROOT / "graphs"
REPORT_DIR = ROOT / "report"

st.set_page_config(
    page_title="Блокировки интернета: что показывают данные",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=IBM+Plex+Serif:wght@600;700&display=swap');

        :root {
            --bg-main: #07111a;
            --bg-panel: rgba(15, 27, 39, 0.88);
            --bg-soft: rgba(23, 40, 56, 0.7);
            --line: rgba(180, 205, 228, 0.16);
            --text-main: #eef5fb;
            --text-soft: #9db4c9;
            --accent: #8ae8c8;
            --accent-2: #f1b36b;
            --accent-3: #88a8ff;
            --danger: #ff8d8d;
        }

        html, body, [class*="css"] {
            font-family: 'Manrope', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 0% 0%, rgba(74, 144, 226, 0.18), transparent 28%),
                radial-gradient(circle at 100% 20%, rgba(138, 232, 200, 0.12), transparent 24%),
                linear-gradient(180deg, #07111a 0%, #09131d 38%, #050b11 100%);
            color: var(--text-main);
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(7,17,26,0.96), rgba(10,18,29,0.96));
            border-right: 1px solid var(--line);
        }

        .block-container {
            max-width: 1420px;
            padding-top: 1.2rem;
            padding-bottom: 4rem;
        }

        .hero-title {
            font-family: 'IBM Plex Serif', serif;
            font-size: clamp(2.6rem, 4vw, 4.4rem);
            line-height: 1.02;
            letter-spacing: -0.04em;
            margin: 0 0 0.5rem 0;
            color: var(--text-main);
        }

        .hero-subtitle {
            font-size: 1.18rem;
            color: var(--text-soft);
            margin: 0 0 1.2rem 0;
        }

        .section-wrap {
            background: linear-gradient(180deg, rgba(12,22,33,0.82), rgba(9,17,27,0.92));
            border: 1px solid var(--line);
            border-radius: 26px;
            padding: 1.3rem 1.4rem 1.2rem 1.4rem;
            margin: 0.7rem 0 1rem 0;
            box-shadow: 0 22px 60px rgba(0,0,0,0.22);
            animation: fadeUp 0.55s ease both;
        }

        .section-kicker {
            color: var(--accent);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.4rem;
            font-weight: 800;
        }

        .section-title {
            font-family: 'IBM Plex Serif', serif;
            font-size: 2rem;
            line-height: 1.08;
            margin: 0;
        }

        .section-note {
            color: var(--text-soft);
            margin-top: 0.55rem;
            font-size: 1rem;
        }

        .big-claim {
            background: linear-gradient(135deg, rgba(138,232,200,0.12), rgba(136,168,255,0.10));
            border: 1px solid rgba(138,232,200,0.22);
            border-radius: 24px;
            padding: 1.25rem 1.3rem;
            font-size: 1.5rem;
            line-height: 1.35;
            font-weight: 800;
            margin: 0.75rem 0 1rem 0;
        }

        .soft-card {
            background: var(--bg-soft);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 1rem 1rem 0.9rem 1rem;
            min-height: 120px;
            transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;
            animation: fadeUp 0.55s ease both;
        }

        .soft-card:hover {
            transform: translateY(-3px);
            border-color: rgba(138, 232, 200, 0.34);
            box-shadow: 0 14px 36px rgba(0,0,0,0.18);
        }

        .soft-card-title {
            color: var(--text-soft);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.4rem;
            font-weight: 700;
        }

        .soft-card-value {
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.02;
            color: var(--text-main);
            margin-bottom: 0.28rem;
        }

        .soft-card-note {
            color: var(--text-soft);
            font-size: 0.95rem;
            line-height: 1.35;
        }

        .video-badge {
            display: inline-block;
            padding: 0.4rem 0.7rem;
            border-radius: 999px;
            background: rgba(241,179,107,0.12);
            color: var(--accent-2);
            border: 1px solid rgba(241,179,107,0.2);
            font-size: 0.86rem;
            font-weight: 700;
            margin-bottom: 0.8rem;
        }

        .foot-note {
            color: var(--text-soft);
            font-size: 0.9rem;
            margin-top: 0.6rem;
        }

        div[data-testid="stMetricValue"] {
            color: var(--text-main);
        }

        div[data-testid="stMetric"] {
            background: var(--bg-soft);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 0.8rem 0.9rem;
        }

        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def read_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def read_text_safe(path: Path) -> str | None:
    if not path.exists():
        return None
    for encoding in ("utf-8", "utf-8-sig"):
        try:
            return path.read_text(encoding=encoding)
        except Exception:
            continue
    return None


@st.cache_data(show_spinner=False)
def load_data() -> dict[str, pd.DataFrame | str | None]:
    return {
        "telegram_posts": read_csv_safe(DATA_DIR / "telegram_posts.csv"),
        "telegram_reaction_posts_5y": read_csv_safe(DATA_DIR / "telegram_reaction_posts_5y.csv"),
        "telegram_reaction_yearly": read_csv_safe(TABLES_DIR / "telegram_reaction_yearly_summary_5y.csv"),
        "telegram_reaction_monthly": read_csv_safe(TABLES_DIR / "telegram_reaction_monthly_summary_5y.csv"),
        "telegram_reaction_channels": read_csv_safe(TABLES_DIR / "telegram_reaction_channel_summary_5y.csv"),
        "telegram_reaction_emojis": read_csv_safe(TABLES_DIR / "telegram_reaction_top_emojis_5y.csv"),
        "telegram_reaction_window": read_csv_safe(TABLES_DIR / "telegram_reaction_window_comparison_5y.csv"),
        "google_trends_events": read_csv_safe(TABLES_DIR / "google_trends_event_comparison.csv"),
        "platform_shift": read_csv_safe(TABLES_DIR / "platform_shift_proxies.csv"),
        "mobile_daily": read_csv_safe(TABLES_DIR / "mobile_shutdown_uav_national_daily.csv"),
        "mobile_corr": read_csv_safe(TABLES_DIR / "mobile_shutdown_uav_correlations.csv"),
        "mobile_sensitivity": read_csv_safe(TABLES_DIR / "mobile_shutdown_uav_sensitivity.csv"),
        "mobile_rolling": read_csv_safe(TABLES_DIR / "mobile_shutdown_uav_rolling.csv"),
        "regional_robustness": read_csv_safe(TABLES_DIR / "regional_robustness_summary.csv"),
        "uav_effectiveness_corr": read_csv_safe(TABLES_DIR / "uav_effectiveness_correlations.csv"),
        "max_timeline": read_csv_safe(DATA_DIR / "max_timeline.csv"),
        "max_event_comparison": read_csv_safe(TABLES_DIR / "max_mentions_event_comparison.csv"),
        "summary_md": read_text_safe(REPORT_DIR / "summary.md"),
        "final_robustness_md": read_text_safe(REPORT_DIR / "final_robustness_summary.md"),
        "max_summary_md": read_text_safe(REPORT_DIR / "max_mentions_summary.md"),
        "telegram_reaction_md": read_text_safe(REPORT_DIR / "telegram_reaction_history_analysis.md"),
        "platform_shift_md": read_text_safe(REPORT_DIR / "platform_shift_measurement.md"),
    }


def file_warning(path: Path) -> None:
    st.warning(f"Файл не найден: {path.as_posix()}")


def render_png(path: Path, caption: str, use_container_width: bool = True) -> None:
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=use_container_width)
    else:
        file_warning(path)


def format_big_int(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{int(round(float(value))):,}".replace(",", " ")


def find_assets(*keywords: str) -> list[str]:
    dirs = [DATA_DIR, TABLES_DIR, GRAPHS_DIR, REPORT_DIR]
    keys = [keyword.lower() for keyword in keywords]
    found: list[str] = []
    for folder in dirs:
        for path in folder.glob("*"):
            name = path.name.lower()
            if all(keyword in name for keyword in keys):
                found.append(path.relative_to(ROOT).as_posix())
    return sorted(found)


def show_asset_expander(title: str, *keywords: str) -> None:
    assets = find_assets(*keywords)
    with st.expander(title, expanded=False):
        if not assets:
            st.caption("Подходящие файлы не найдены.")
            return
        for item in assets:
            st.code(item)


def animated_stats_block(cards: list[dict[str, str | int | float]]) -> None:
    card_html = []
    for card in cards:
        value = str(card["value"])
        raw = str(card.get("raw", card["value"]))
        suffix = str(card.get("suffix", ""))
        card_html.append(
            f"""
            <div class="hero-card">
                <div class="hero-card-title">{card['title']}</div>
                <div class="hero-card-value"><span class="counter" data-target="{raw}">0</span>{suffix}</div>
                <div class="hero-card-note">{card['note']}</div>
            </div>
            """
        )
    html = f"""
    <html>
    <head>
    <style>
    body {{
        margin: 0;
        background: transparent;
        font-family: Manrope, Segoe UI, sans-serif;
        color: #eef5fb;
    }}
    .hero-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 16px;
    }}
    .hero-card {{
        background: linear-gradient(180deg, rgba(16,30,43,0.95), rgba(12,24,35,0.98));
        border: 1px solid rgba(181, 206, 228, 0.15);
        border-radius: 24px;
        padding: 18px 18px 16px 18px;
        min-height: 150px;
        box-shadow: 0 18px 44px rgba(0,0,0,0.22);
        opacity: 0;
        transform: translateY(14px);
        animation: cardIn .55s ease forwards;
    }}
    .hero-card:nth-child(2) {{ animation-delay: .05s; }}
    .hero-card:nth-child(3) {{ animation-delay: .1s; }}
    .hero-card:nth-child(4) {{ animation-delay: .15s; }}
    .hero-card:nth-child(5) {{ animation-delay: .2s; }}
    .hero-card:nth-child(6) {{ animation-delay: .25s; }}
    .hero-card-title {{
        color: #98aec4;
        text-transform: uppercase;
        font-size: 12px;
        letter-spacing: .12em;
        font-weight: 800;
        margin-bottom: 10px;
    }}
    .hero-card-value {{
        font-size: 40px;
        font-weight: 800;
        line-height: 1;
        margin-bottom: 10px;
        color: #eef5fb;
    }}
    .hero-card-note {{
        color: #a8bdd0;
        font-size: 14px;
        line-height: 1.35;
    }}
    @keyframes cardIn {{
        to {{
            opacity: 1;
            transform: translateY(0);
        }}
    }}
    </style>
    </head>
    <body>
        <div class="hero-grid">
            {''.join(card_html)}
        </div>
        <script>
        const counters = document.querySelectorAll('.counter');
        counters.forEach((counter) => {{
            const target = parseFloat(counter.dataset.target);
            if (Number.isNaN(target)) {{
                counter.textContent = counter.dataset.target;
                return;
            }}
            const duration = 1100;
            const start = performance.now();
            const formatter = (value) => {{
                if (target >= 1000000) return Math.round(value).toLocaleString('ru-RU');
                if (target >= 1000) return Math.round(value).toLocaleString('ru-RU');
                if (target % 1 !== 0) return value.toFixed(1);
                return Math.round(value).toLocaleString('ru-RU');
            }};
            function tick(now) {{
                const progress = Math.min((now - start) / duration, 1);
                const eased = 1 - Math.pow(1 - progress, 3);
                const value = target * eased;
                counter.textContent = formatter(value);
                if (progress < 1) requestAnimationFrame(tick);
            }}
            requestAnimationFrame(tick);
        }});
        </script>
    </body>
    </html>
    """
    components.html(html, height=370, scrolling=False)


def section_header(kicker: str, title: str, note: str = "") -> None:
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def section_footer() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def soft_card(title: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="soft-card">
            <div class="soft-card-title">{title}</div>
            <div class="soft-card-value">{value}</div>
            <div class="soft-card-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def claim_box(text: str) -> None:
    st.markdown(f'<div class="big-claim">{text}</div>', unsafe_allow_html=True)


def metric_from_event_table(df: pd.DataFrame | None, query: str, event_date: str) -> float | None:
    if df is None or df.empty:
        return None
    subset = df[(df["query"] == query) & (df["event_date"] == event_date)]
    if subset.empty:
        return None
    value = pd.to_numeric(subset.iloc[0]["pct_change_6m"], errors="coerce")
    return None if pd.isna(value) else float(value)


def metric_from_shift_table(df: pd.DataFrame | None, platform: str, event_text: str) -> float | None:
    if df is None or df.empty:
        return None
    subset = df[df["platform"].astype(str).str.contains(platform, case=False, na=False)]
    subset = subset[subset["period_or_event"].astype(str).str.contains(event_text, case=False, na=False)]
    if subset.empty:
        return None
    value = pd.to_numeric(subset.iloc[0]["pct_change"], errors="coerce")
    return None if pd.isna(value) else float(value)


def render_hero(data: dict[str, object]) -> None:
    st.markdown('<div class="video-badge">Интерфейс для записи ролика</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Блокировки интернета: что показывают данные</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Меньше веры. Больше данных.</div>', unsafe_allow_html=True)

    telegram_posts = data["telegram_posts"]
    telegram_reaction_posts = data["telegram_reaction_posts_5y"]
    mobile_daily = data["mobile_daily"]
    trends_events = data["google_trends_events"]
    shift = data["platform_shift"]

    hero_cards = [
        {
            "title": "Telegram-публикации",
            "value": "340 000+",
            "raw": len(telegram_posts) if isinstance(telegram_posts, pd.DataFrame) else 340000,
            "suffix": "+",
            "note": "Почти 340 тысяч публикаций в основном корпусе Telegram.",
        },
        {
            "title": "Открытые данные по отключениям",
            "value": "283 дня",
            "raw": len(mobile_daily) if isinstance(mobile_daily, pd.DataFrame) else 283,
            "suffix": "",
            "note": "Почти год ежедневных открытых данных по отключениям и БПЛА.",
        },
        {
            "title": "Telegram-реакции за 5 лет",
            "value": "425+ млн",
            "raw": int(pd.to_numeric(telegram_reaction_posts["reactions_total"], errors="coerce").fillna(0).sum())
            if isinstance(telegram_reaction_posts, pd.DataFrame)
            else 425_000_000,
            "suffix": "",
            "note": "Суммарный слой общественной реакции по тематическим постам.",
        },
        {
            "title": "Интерес к VPN",
            "value": "+47%",
            "raw": metric_from_event_table(trends_events, "VPN", "2024-03-01") or 47.3,
            "suffix": "%",
            "note": "Рост интереса после мартовского события 2024 года.",
        },
        {
            "title": "Интерес к VK Видео",
            "value": "+300%",
            "raw": metric_from_shift_table(shift, "VK", "YouTube slowdown") or 300.0,
            "suffix": "%",
            "note": "Прокси-рост поискового интереса после окна замедления YouTube.",
        },
        {
            "title": "Интерес к Rutube",
            "value": "+565%",
            "raw": metric_from_shift_table(shift, "Rutube", "YouTube slowdown") or 565.2,
            "suffix": "%",
            "note": "Самый сильный прокси-рост внимания среди альтернатив в текущем стеке.",
        },
    ]
    animated_stats_block(hero_cards)


def render_shutdown_question(data: dict[str, object]) -> None:
    section_header(
        "Вопрос 1",
        "Работают ли отключения мобильного интернета?",
        "Главный слой исследования: массовые отключения связи и динамика UAV-related показателей.",
    )
    claim_box(
        "По открытым данным мы не нашли заметного устойчивого влияния массовых отключений мобильного интернета на динамику атак БПЛА."
    )

    mobile_daily = data["mobile_daily"]
    if isinstance(mobile_daily, pd.DataFrame) and not mobile_daily.empty:
        df = mobile_daily.copy()
        df["date"] = pd.to_datetime(df["date"])
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["regions_with_shutdown"],
                name="Регионов с отключениями",
                line=dict(color="#8ae8c8", width=2.5),
                yaxis="y1",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["uav_reports_total"],
                name="UAV-related события",
                line=dict(color="#f1b36b", width=2.2),
                yaxis="y2",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            margin=dict(l=20, r=20, t=20, b=20),
            height=430,
            yaxis=dict(title="Отключения"),
            yaxis2=dict(title="UAV", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.1, x=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        file_warning(TABLES_DIR / "mobile_shutdown_uav_national_daily.csv")

    corr_df = data["mobile_corr"]
    sensitivity_df = data["mobile_sensitivity"]
    col1, col2, col3 = st.columns(3)
    with col1:
        soft_card(
            "Национальный same-day Spearman",
            "0.066",
            "Слабая связь в национальном дневном ряду.",
        )
    with col2:
        soft_card(
            "Лучший лаг в национальном ряду",
            "1 день",
            "Даже на лучшем лаге связь остаётся слабой.",
        )
    with col3:
        soft_card(
            "Итог слоя",
            "Устойчивого эффекта нет",
            "Если эффект и есть, в нашем наборе данных он слишком слабый, чтобы его надёжно выделить.",
        )

    if isinstance(corr_df, pd.DataFrame) and not corr_df.empty:
        preview = corr_df[corr_df["scope"] == "national_daily"][["lag_days", "pearson_r", "spearman_r", "n_obs"]]
        st.dataframe(preview, use_container_width=True, hide_index=True)
    else:
        file_warning(TABLES_DIR / "mobile_shutdown_uav_correlations.csv")

    render_png(GRAPHS_DIR / "mobile_shutdowns_vs_uav_daily.png", "Готовый график из исследования: отключения и UAV")
    st.markdown('<div class="foot-note">Осторожная формулировка: если эффект и существует, в нашем наборе данных он оказался слишком слабым, чтобы его надёжно выделить.</div>', unsafe_allow_html=True)
    show_asset_expander("Файлы раздела", "mobile", "uav")
    section_footer()


def render_robustness(data: dict[str, object]) -> None:
    section_header(
        "Проверка на прочность",
        "Вывод держится не на одном графике",
        "Лаги, sensitivity, регионы, rolling windows и дополнительные независимые слои.",
    )
    cols = st.columns(5)
    labels = [
        ("Лаги", "Проверяли смещения 0, 1, 3, 7 и 14 дней."),
        ("Периоды", "Меняли окна и выбрасывали части выборки."),
        ("Регионы", "Проверяли, не прячется ли эффект локально."),
        ("Источники", "Добавляли Telegram и публичные daily-summaries."),
        ("Методы", "Сравнивали несколько статистических слоёв."),
    ]
    for col, (title, note) in zip(cols, labels):
        with col:
            soft_card(title, "Проверено", note)

    claim_box(
        "Мы не доказали, что эффекта не существует. Мы проверили несколько независимых открытых прокси-слоёв и не нашли устойчивого статистического эффекта, который можно было бы надёжно отделить от шума."
    )

    row1, row2 = st.columns(2)
    with row1:
        render_png(GRAPHS_DIR / "mobile_shutdown_uav_lag_correlations.png", "Лаги: готовый график из исследования")
    with row2:
        render_png(GRAPHS_DIR / "regional_shutdown_uav_heatmap.png", "Регионы: готовый heatmap")

    rolling_df = data["mobile_rolling"]
    if isinstance(rolling_df, pd.DataFrame) and not rolling_df.empty:
        df = rolling_df.copy()
        df["window_end"] = pd.to_datetime(df["window_end"])
        fig = px.line(
            df[df["lag_days"].isin([0, 1])],
            x="window_end",
            y="spearman_r",
            color="lag_days",
            title="Rolling Spearman по окнам",
            template="plotly_dark",
        )
        fig.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="Лаг",
        )
        st.plotly_chart(fig, use_container_width=True)

    render_png(GRAPHS_DIR / "regional_summary.png", "Сводка по региональной проверке")
    show_asset_expander("Файлы раздела", "regional")
    section_footer()


def render_service_changes(data: dict[str, object]) -> None:
    section_header(
        "После блокировок сервисов",
        "Единой схемы «заблокировали — все ушли» данные не показали",
        "Смотрим только на измеримые изменения в открытых прокси-данных.",
    )
    claim_box("Единой схемы 'заблокировали — все ушли' данные не показали.")

    events = data["google_trends_events"]
    rows = []
    if isinstance(events, pd.DataFrame) and not events.empty:
        mapping = [
            ("Instagram", "2022-03-14", "Instagram"),
            ("YouTube", "2024-07-25", "YouTube"),
            ("Discord", "2024-10-08", "Discord"),
            ("VPN", "2024-03-01", "VPN"),
            ("VPN после отключений 2025-05-07", "2025-05-07", "VPN"),
        ]
        for label, date, query in mapping:
            value = metric_from_event_table(events, query, date)
            if value is not None:
                rows.append({"Показатель": label, "Изменение, %": value})
    if rows:
        df = pd.DataFrame(rows)
        fig = px.bar(
            df.sort_values("Изменение, %"),
            x="Изменение, %",
            y="Показатель",
            orientation="h",
            text=df.sort_values("Изменение, %")["Изменение, %"].map(lambda v: f"{v:+.1f}%"),
            color="Изменение, %",
            color_continuous_scale=["#ff8d8d", "#f1b36b", "#8ae8c8"],
            template="plotly_dark",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            height=430,
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        file_warning(TABLES_DIR / "google_trends_event_comparison.csv")

    cols = st.columns(3)
    with cols[0]:
        soft_card("Instagram", "-28.7%", "После ограничения интерес в нашем 6-месячном окне снизился.")
    with cols[1]:
        soft_card("YouTube", "-4.4%", "Снижение есть, но оно заметно слабее.")
    with cols[2]:
        soft_card("Discord", "+34.8%", "По Discord после ограничения интерес вырос, а не упал.")

    render_png(GRAPHS_DIR / "platform_migration.png", "Готовый график по сервисам и альтернативам")
    show_asset_expander("Файлы раздела", "google_trends")
    section_footer()


def render_attention_shift(data: dict[str, object]) -> None:
    section_header(
        "Куда ушло внимание?",
        "Российские альтернативы получили рост интереса",
        "Но это рост поискового интереса, а не точное число перешедших пользователей.",
    )

    shift_df = data["platform_shift"]
    claim_box("Это рост поискового интереса, а не точное число перешедших пользователей.")

    cols = st.columns(4)
    with cols[0]:
        soft_card("VK Видео", "+300%", "Прокси-рост интереса после окна замедления YouTube.")
    with cols[1]:
        soft_card("Rutube", "+565.2%", "Самый сильный прокси-рост среди альтернатив.")
    with cols[2]:
        soft_card("MAX после запуска", "+36%", "Рост внимания после запуска MAX.")
    with cols[3]:
        soft_card("MAX после июньского кластера", "+65.2%", "Рост после июньского информационного кластера.")

    if isinstance(shift_df, pd.DataFrame) and not shift_df.empty:
        view = shift_df.dropna(subset=["pct_change"]).copy()
        fig = px.bar(
            view,
            x="pct_change",
            y="platform",
            color="platform",
            orientation="h",
            text=view["pct_change"].map(lambda v: f"{v:+.1f}%"),
            template="plotly_dark",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            height=420,
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        file_warning(TABLES_DIR / "platform_shift_proxies.csv")

    render_png(GRAPHS_DIR / "similarweb_services_visits.png", "Snapshot по веб-аудитории альтернатив")
    section_footer()


def render_max_theory(data: dict[str, object]) -> None:
    section_header(
        "Теория про MAX",
        "Есть отдельные совпадения по времени, но устойчивой картины нет",
        "Слой показывает информационный фон, а не мотивы.",
    )
    claim_box("Отдельные совпадения по времени есть, но устойчивой картины 'блокировки сервисов → рост MAX' данные не показали.")

    cols = st.columns(4)
    with cols[0]:
        soft_card("Пик «национальный мессенджер»", "2025-06-08", "Рядом с июньским кластером событий MAX.")
    with cols[1]:
        soft_card("Пик «MAX мессенджер»", "2025-08-17", "Рядом с августовским блоком интеграций.")
    with cols[2]:
        soft_card("WhatsApp", "Совпал по неделе", "Есть временное совпадение на неделе 2025-08-17.")
    with cols[3]:
        soft_card("YouTube и Discord", "Раньше", "Часть всплесков произошла до основного кластера MAX.")

    render_png(GRAPHS_DIR / "max_mentions_timeline.png", "Информационный фон вокруг MAX и ограничений")

    timeline = data["max_timeline"]
    if isinstance(timeline, pd.DataFrame) and not timeline.empty:
        preview = timeline.copy()
        preview = preview[["date", "event_type", "event_title"]].tail(12)
        st.dataframe(preview, use_container_width=True, hide_index=True)
    else:
        file_warning(DATA_DIR / "max_timeline.csv")

    st.markdown('<div class="foot-note">На графике можно видеть временные совпадения или расхождения. Это не доказывает, что одно событие вызвало другое.</div>', unsafe_allow_html=True)
    show_asset_expander("Файлы раздела", "max")
    section_footer()


def render_telegram_reactions(data: dict[str, object]) -> None:
    section_header(
        "Telegram-реакции за 5 лет",
        "Большой слой общественной реакции",
        "Это не прямой индикатор масштаба событий, а слой внимания и эмоционального отклика.",
    )

    reaction_posts = data["telegram_reaction_posts_5y"]
    channels = data["telegram_reaction_channels"]
    yearly = data["telegram_reaction_yearly"]
    monthly = data["telegram_reaction_monthly"]
    emojis = data["telegram_reaction_emojis"]

    total_posts = len(reaction_posts) if isinstance(reaction_posts, pd.DataFrame) else 224223
    total_reactions = (
        int(pd.to_numeric(reaction_posts["reactions_total"], errors="coerce").fillna(0).sum())
        if isinstance(reaction_posts, pd.DataFrame)
        else 425_916_669
    )
    nonzero_share = (
        float((pd.to_numeric(reaction_posts["reactions_total"], errors="coerce").fillna(0) > 0).mean())
        if isinstance(reaction_posts, pd.DataFrame)
        else 0.655
    )
    matched_channels = int(channels["channel_slug"].nunique()) if isinstance(channels, pd.DataFrame) else 19

    cols = st.columns(4)
    with cols[0]:
        soft_card("Тематические посты", format_big_int(total_posts), "Посты за 5 лет по словарю БПЛА / связь / СВО / удары.")
    with cols[1]:
        soft_card("Реакции", format_big_int(total_reactions), "Суммарный слой реакций по matched-постам.")
    with cols[2]:
        soft_card("Посты с реакциями", f"{nonzero_share * 100:.1f}%", "Доля постов с ненулевыми публичными реакциями.")
    with cols[3]:
        soft_card("Каналы", str(matched_channels), "Столько каналов дали matched-посты в 5-летнем слое.")

    if isinstance(monthly, pd.DataFrame) and not monthly.empty:
        monthly["month"] = pd.to_datetime(monthly["month"])
        fig1 = px.line(
            monthly,
            x="month",
            y=["matched_posts", "uav_posts", "shutdown_posts"],
            template="plotly_dark",
            title="Посты по месяцам",
        )
        fig1.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
        )
        fig2 = px.bar(
            monthly,
            x="month",
            y="reactions_total_sum",
            template="plotly_dark",
            title="Реакции по месяцам",
        )
        fig2.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            st.plotly_chart(fig2, use_container_width=True)
    else:
        file_warning(TABLES_DIR / "telegram_reaction_monthly_summary_5y.csv")

    c1, c2 = st.columns(2)
    with c1:
        if isinstance(channels, pd.DataFrame) and not channels.empty:
            top = channels.head(10).copy().sort_values("reactions_total_sum")
            fig = px.bar(
                top,
                x="reactions_total_sum",
                y="channel_title",
                orientation="h",
                text=top["reactions_total_sum"].map(lambda v: format_big_int(v)),
                template="plotly_dark",
                title="Топ каналов по реакциям",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                height=420,
                margin=dict(l=20, r=20, t=45, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            file_warning(TABLES_DIR / "telegram_reaction_channel_summary_5y.csv")
    with c2:
        if isinstance(emojis, pd.DataFrame) and not emojis.empty:
            top = emojis.head(8).copy().sort_values("count")
            fig = px.bar(
                top,
                x="count",
                y="reaction",
                orientation="h",
                text=top["count"].map(lambda v: format_big_int(v)),
                template="plotly_dark",
                title="Топ эмодзи",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                height=420,
                margin=dict(l=20, r=20, t=45, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            file_warning(TABLES_DIR / "telegram_reaction_top_emojis_5y.csv")

    claim_box("Это слой общественной реакции, но не прямой индикатор масштаба событий.")
    show_asset_expander("Файлы раздела", "telegram_reaction")
    section_footer()


def render_final_screen() -> None:
    section_header(
        "Финал",
        "Меньше веры. Больше данных.",
        "Итог для ролика: не доказывать заранее нужный ответ, а проверять гипотезы на прочность.",
    )
    claim_box(
        "Открытые данные хорошо показывают динамику, корреляции, всплески интереса и слабые места популярных версий. Но они не дают права подменять анализ удобной историей."
    )
    cols = st.columns(3)
    with cols[0]:
        soft_card("Что можно сказать", "Есть измеримая динамика", "VPN, альтернативы, Telegram-реакции и сервисные ряды дают наблюдаемую картину.")
    with cols[1]:
        soft_card("Что нельзя сказать", "Нет автоматической причинности", "Корреляция и совпадение по времени сами по себе ничего не доказывают.")
    with cols[2]:
        soft_card("Главная привычка", "Ломать свои выводы", "Если вывод выдержал stress-test, ему можно доверять больше.")
    section_footer()


def render_all_sections(data: dict[str, object]) -> None:
    render_hero(data)
    render_shutdown_question(data)
    render_robustness(data)
    render_service_changes(data)
    render_attention_shift(data)
    render_max_theory(data)
    render_telegram_reactions(data)
    render_final_screen()


def render_recording_mode(data: dict[str, object]) -> None:
    slides = [
        ("Масштаб исследования", lambda: render_hero(data)),
        ("БПЛА и отключения", lambda: render_shutdown_question(data)),
        ("Проверка на прочность", lambda: render_robustness(data)),
        ("Сервисы", lambda: render_service_changes(data)),
        ("VPN и альтернативы", lambda: render_attention_shift(data)),
        ("MAX", lambda: render_max_theory(data)),
        ("Telegram-реакции", lambda: render_telegram_reactions(data)),
        ("Финал", render_final_screen),
    ]
    if "video_slide_index" not in st.session_state:
        st.session_state.video_slide_index = 0

    st.markdown('<div class="video-badge">Режим записи</div>', unsafe_allow_html=True)
    nav1, nav2, nav3 = st.columns([1, 3, 1])
    with nav1:
        if st.button("← Назад", use_container_width=True):
            st.session_state.video_slide_index = max(0, st.session_state.video_slide_index - 1)
    with nav3:
        if st.button("Вперёд →", use_container_width=True):
            st.session_state.video_slide_index = min(len(slides) - 1, st.session_state.video_slide_index + 1)
    with nav2:
        labels = [f"{i + 1}. {title}" for i, (title, _) in enumerate(slides)]
        selected = st.selectbox("Сцена", range(len(slides)), index=st.session_state.video_slide_index, format_func=lambda i: labels[i])
        st.session_state.video_slide_index = selected

    st.progress((st.session_state.video_slide_index + 1) / len(slides))
    slides[st.session_state.video_slide_index][1]()


def main() -> None:
    inject_styles()
    data = load_data()

    st.sidebar.markdown("## Навигация")
    mode = st.sidebar.radio("Режим", ["Обычный просмотр", "Режим записи"], index=0)
    if mode == "Обычный просмотр":
        section = st.sidebar.radio(
            "Раздел",
            [
                "Все разделы",
                "Главный экран",
                "Вопрос 1. Отключения и БПЛА",
                "Проверка на прочность",
                "После блокировок сервисов",
                "Куда ушло внимание",
                "Теория про MAX",
                "Telegram-реакции за 5 лет",
                "Финальный экран",
            ],
            index=0,
        )
        if section == "Все разделы":
            render_all_sections(data)
        elif section == "Главный экран":
            render_hero(data)
        elif section == "Вопрос 1. Отключения и БПЛА":
            render_shutdown_question(data)
        elif section == "Проверка на прочность":
            render_robustness(data)
        elif section == "После блокировок сервисов":
            render_service_changes(data)
        elif section == "Куда ушло внимание":
            render_attention_shift(data)
        elif section == "Теория про MAX":
            render_max_theory(data)
        elif section == "Telegram-реакции за 5 лет":
            render_telegram_reactions(data)
        elif section == "Финальный экран":
            render_final_screen()
    else:
        render_recording_mode(data)

    with st.sidebar:
        st.markdown("---")
        st.caption("Если какой-то CSV, PNG или markdown не найден, приложение покажет предупреждение и продолжит работу.")
        st.caption("Команда запуска: `streamlit run app_video_dashboard.py`")


if __name__ == "__main__":
    main()
