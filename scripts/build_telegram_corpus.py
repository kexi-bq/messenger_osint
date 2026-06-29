from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

try:
    import qrcode
    from telethon import TelegramClient
    from telethon.errors import FloodWaitError
    from telethon.errors import SessionPasswordNeededError
except Exception:  # pragma: no cover
    qrcode = None
    TelegramClient = None
    FloodWaitError = Exception
    SessionPasswordNeededError = Exception


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = ROOT / "raw_sources" / "telegram"
MSK = ZoneInfo("Europe/Moscow")
UTC = ZoneInfo("UTC")

DEFAULT_START = "2025-09-18"
DEFAULT_END = "2026-06-27"
ENV_PATHS = [
    Path.cwd() / ".env",
    ROOT / ".env",
]

CHANNELS = [
    {"slug": "mash", "title": "Mash", "username": "mash"},
    {"slug": "baza", "title": "Baza", "username": "bazabazon"},
    {"slug": "ria", "title": "РИА Новости", "username": "rian_ru"},
    {"slug": "shot", "title": "SHOT", "username": "shot_shot"},
    {"slug": "ostorozhno_novosti", "title": "Осторожно, новости", "username": "ostorozhno_novosti"},
    {"slug": "rbc", "title": "РБК", "username": "rbc_news"},
    {"slug": "tass", "title": "ТАСС", "username": "tass_agency"},
    {"slug": "kommersant", "title": "Коммерсант", "username": "kommersant"},
    {"slug": "rt_russian", "title": "RT на русском", "username": "rt_russian"},
    {"slug": "readovka", "title": "Readovka", "username": "readovkanews"},
    {"slug": "lentadnya", "title": "Лента дня", "username": "lentadnya"},
    {"slug": "bbbreaking", "title": "Раньше всех. Ну почти", "username": "bbbreaking"},
    {"slug": "moscow24", "title": "Москва 24", "username": "infomoscow24"},
    {"slug": "fontanka", "title": "Фонтанка", "username": "fontankaspb"},
    {"slug": "ura", "title": "URA.RU", "username": "uranews"},
    {"slug": "tsargrad", "title": "Царьград", "username": "tsargradtv"},
    {"slug": "topor_live", "title": "Topor Live", "username": "toporlive"},
    {"slug": "novosti_msk", "title": "Новости Москвы", "username": "novosti_msk"},
    {"slug": "newsach", "title": "Ньюсач / Двач", "username": "ru2ch"},
    {"slug": "kp", "title": "КП", "username": "truekpru"},
]

UAV_KEYWORDS = [
    "бпла",
    "беспилотник",
    "дрон",
    "дроны",
    "атака",
    "атаки",
    "налет",
    "налёт",
    "налеты",
    "налёты",
    "угроза",
    "опасность",
    "воздушная тревога",
    "пво",
    "аэропорт",
    "ограничения полетов",
    "ограничения полётов",
]

SHUTDOWN_KEYWORDS = [
    "мобильный интернет",
    "отключение",
    "интернет отключен",
    "интернет отключён",
    "связь",
    "lte",
    "4g",
    "5g",
    "оператор",
    "мтс",
    "билайн",
    "мегафон",
    "tele2",
    "t2",
    "ростелеком",
]


@dataclass
class Config:
    api_id: int
    api_hash: str
    phone: str | None
    start: pd.Timestamp
    end: pd.Timestamp
    session_path: Path
    fetch_comment_text: str
    max_comments_per_post: int
    max_comment_chars: int
    password: str | None


def load_dotenv(paths: list[Path] = ENV_PATHS) -> None:
    for path in paths:
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--session", default=str(RAW_DIR / "telegram_user_session"))
    parser.add_argument("--api-id", type=int, default=int(os.getenv("TELEGRAM_API_ID", "0") or "0"))
    parser.add_argument("--api-hash", default=os.getenv("TELEGRAM_API_HASH", ""))
    parser.add_argument("--phone", default=os.getenv("TELEGRAM_PHONE"))
    parser.add_argument("--password", default=os.getenv("TELEGRAM_PASSWORD"))
    parser.add_argument(
        "--fetch-comment-text",
        choices=["none", "matched", "all"],
        default=os.getenv("TELEGRAM_FETCH_COMMENT_TEXT", "matched"),
    )
    parser.add_argument("--max-comments-per-post", type=int, default=int(os.getenv("TELEGRAM_MAX_COMMENTS", "100")))
    parser.add_argument("--max-comment-chars", type=int, default=int(os.getenv("TELEGRAM_MAX_COMMENT_CHARS", "4000")))
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    start = pd.Timestamp(args.start, tz=MSK).normalize()
    end = pd.Timestamp(args.end, tz=MSK).normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return Config(
        api_id=args.api_id,
        api_hash=args.api_hash,
        phone=args.phone,
        password=args.password,
        start=start,
        end=end,
        session_path=Path(args.session),
        fetch_comment_text=args.fetch_comment_text,
        max_comments_per_post=args.max_comments_per_post,
        max_comment_chars=args.max_comment_chars,
    )


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(value: str | None) -> str:
    text = (value or "").strip().lower()
    text = text.replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return text


def match_keywords(text: str, keywords: list[str]) -> list[str]:
    normalized = normalize_text(text)
    found: list[str] = []
    for keyword in keywords:
        key = normalize_text(keyword)
        pattern = rf"(?<!\w){re.escape(key)}(?!\w)"
        if re.search(pattern, normalized):
            found.append(keyword)
    return found


def print_qr_to_console(url: str) -> None:
    if qrcode is None:
        print("QR rendering library is unavailable, showing login link only.\n")
        print(url)
        return
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)
    matrix = qr.get_matrix()
    print("Scan this QR in Telegram:\n")
    for row in matrix:
        line = "".join("##" if cell else "  " for cell in row)
        print(line)
    print("")
    print("Fallback link:")
    print(url)
    print("")


def extract_reactions(message: Any) -> tuple[dict[str, int], int]:
    reactions = getattr(message, "reactions", None)
    results = getattr(reactions, "results", None) or []
    reaction_map: dict[str, int] = {}
    total = 0
    for item in results:
        reaction = getattr(item, "reaction", None)
        label = None
        if hasattr(reaction, "emoticon"):
            label = reaction.emoticon
        elif hasattr(reaction, "document_id"):
            label = f"custom_{reaction.document_id}"
        elif reaction is not None:
            label = str(reaction)
        if not label:
            label = "unknown"
        count = int(getattr(item, "count", 0) or 0)
        reaction_map[label] = count
        total += count
    return reaction_map, total


async def maybe_fetch_comments(
    client: TelegramClient,
    entity: Any,
    message: Any,
    should_fetch: bool,
    max_comments: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    if not should_fetch:
        return []
    comments: list[dict[str, Any]] = []
    try:
        async for reply in client.iter_messages(entity, reply_to=message.id, limit=max_comments):
            reply_text = (reply.text or "")[:max_chars]
            reply_dt = pd.Timestamp(reply.date)
            if reply_dt.tzinfo is None:
                reply_dt = reply_dt.tz_localize(UTC)
            reply_dt = reply_dt.tz_convert(MSK)
            comments.append(
                {
                    "comment_id": reply.id,
                    "datetime_msk": reply_dt.isoformat(),
                    "sender_id": getattr(reply, "sender_id", None),
                    "text": reply_text,
                }
            )
    except Exception as exc:  # pragma: no cover
        comments.append({"error": str(exc)})
    return comments


async def collect_posts(config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    if TelegramClient is None:
        raise RuntimeError("Telethon is not installed. Install it with: pip install telethon")
    if not config.api_id or not config.api_hash:
        raise RuntimeError("Telegram API credentials are missing. Set TELEGRAM_API_ID and TELEGRAM_API_HASH.")

    client = TelegramClient(str(config.session_path), config.api_id, config.api_hash)
    await client.connect()

    if not await client.is_user_authorized():
        qr_login = await client.qr_login()
        print("\nTelegram QR login required.\n")
        print("1. Open Telegram on your phone.")
        print("2. Go to Settings -> Devices -> Link Desktop Device.")
        print("3. Scan this QR with Telegram:\n")
        print_qr_to_console(qr_login.url)
        try:
            await qr_login.wait()
        except SessionPasswordNeededError:
            password = config.password or input("Telegram 2FA password: ").strip()
            try:
                await client.sign_in(password=password)
            except Exception as exc:
                raise RuntimeError("Telegram 2FA password was required, but sign-in with password failed.") from exc
        except TimeoutError:
            raise RuntimeError("QR login expired before confirmation. Please rerun the script to generate a new QR link.")
        except Exception as exc:
            raise RuntimeError(
                "QR login failed or expired. Please rerun the script and scan the new QR link."
            ) from exc

        if not await client.is_user_authorized():
            raise RuntimeError("QR login did not complete successfully. Please rerun the script and try again.")

    rows: list[dict[str, Any]] = []
    channel_meta_rows: list[dict[str, Any]] = []
    offset_date = config.end.tz_convert(UTC).to_pydatetime()

    for channel in CHANNELS:
        username = channel["username"]
        print(f"[channel] Starting {channel['title']} (@{username})")
        try:
            entity = await client.get_entity(username)
        except Exception as exc:
            print(f"[channel] Entity error for {channel['title']}: {exc}")
            channel_meta_rows.append(
                {
                    "slug": channel["slug"],
                    "title": channel["title"],
                    "username": username,
                    "status": "entity_error",
                    "notes": str(exc),
                }
            )
            continue

        channel_meta_rows.append(
            {
                "slug": channel["slug"],
                "title": channel["title"],
                "username": username,
                "status": "ok",
                "notes": "",
            }
        )

        channel_post_count = 0
        try:
            async for message in client.iter_messages(entity, offset_date=offset_date, reverse=False):
                if not getattr(message, "id", None):
                    continue
                dt_utc = pd.Timestamp(message.date)
                if dt_utc.tzinfo is None:
                    dt_utc = dt_utc.tz_localize(UTC)
                dt_msk = dt_utc.tz_convert(MSK)
                if dt_msk < config.start:
                    break
                if dt_msk > config.end:
                    continue

                text = message.text or ""
                matched_uav = match_keywords(text, UAV_KEYWORDS)
                matched_shutdown = match_keywords(text, SHUTDOWN_KEYWORDS)
                comments_count = int(getattr(getattr(message, "replies", None), "replies", 0) or 0)
                reaction_map, total_reactions = extract_reactions(message)
                should_fetch_comments = config.fetch_comment_text == "all" or (
                    config.fetch_comment_text == "matched" and (matched_uav or matched_shutdown)
                )
                comments_json = await maybe_fetch_comments(
                    client=client,
                    entity=entity,
                    message=message,
                    should_fetch=should_fetch_comments and comments_count > 0,
                    max_comments=config.max_comments_per_post,
                    max_chars=config.max_comment_chars,
                )

                rows.append(
                    {
                        "post_id": message.id,
                        "date": dt_msk.date().isoformat(),
                        "datetime_msk": dt_msk.isoformat(),
                        "datetime_utc": dt_utc.isoformat(),
                        "channel_slug": channel["slug"],
                        "channel_title": channel["title"],
                        "channel_username": username,
                        "text": text,
                        "views": getattr(message, "views", None),
                        "forwards": getattr(message, "forwards", None),
                        "comments_count": comments_count,
                        "reactions_total": total_reactions,
                        "reactions_json": json.dumps(reaction_map, ensure_ascii=False, sort_keys=True),
                        "matched_uav_keywords": json.dumps(matched_uav, ensure_ascii=False),
                        "matched_shutdown_keywords": json.dumps(matched_shutdown, ensure_ascii=False),
                        "has_uav_keywords": bool(matched_uav),
                        "has_shutdown_keywords": bool(matched_shutdown),
                        "comments_json": json.dumps(comments_json, ensure_ascii=False),
                        "post_url": f"https://t.me/{username}/{message.id}",
                    }
                )
                channel_post_count += 1
                if channel_post_count % 200 == 0:
                    print(f"[channel] {channel['title']}: {channel_post_count} posts collected")
            print(f"[channel] Finished {channel['title']}: {channel_post_count} posts")
        except FloodWaitError as exc:  # pragma: no cover
            print(f"[channel] Flood wait for {channel['title']}: {exc}")
            channel_meta_rows.append(
                {
                    "slug": channel["slug"],
                    "title": channel["title"],
                    "username": username,
                    "status": "flood_wait",
                    "notes": str(exc),
                }
            )
        except Exception as exc:  # pragma: no cover
            print(f"[channel] Iteration error for {channel['title']}: {exc}")
            channel_meta_rows.append(
                {
                    "slug": channel["slug"],
                    "title": channel["title"],
                    "username": username,
                    "status": "iter_error",
                    "notes": str(exc),
                }
            )

    await client.disconnect()
    return pd.DataFrame(rows), pd.DataFrame(channel_meta_rows)


def save_outputs(posts: pd.DataFrame, channel_meta: pd.DataFrame) -> None:
    posts = posts.sort_values(["datetime_msk", "channel_slug", "post_id"]).reset_index(drop=True)
    sort_col = "channel_slug" if "channel_slug" in channel_meta.columns else "slug"
    channel_meta = channel_meta.sort_values(["status", sort_col]).reset_index(drop=True)

    posts.to_csv(DATA_DIR / "telegram_posts.csv", index=False, encoding="utf-8-sig")
    posts[posts["has_uav_keywords"]].to_csv(DATA_DIR / "telegram_uav_posts.csv", index=False, encoding="utf-8-sig")
    posts[posts["has_shutdown_keywords"]].to_csv(DATA_DIR / "telegram_shutdown_posts.csv", index=False, encoding="utf-8-sig")
    channel_meta.to_csv(DATA_DIR / "telegram_channels_status.csv", index=False, encoding="utf-8-sig")


async def async_main() -> None:
    ensure_dirs()
    args = parse_args()
    config = build_config(args)
    posts, channel_meta = await collect_posts(config)
    if posts.empty:
        raise RuntimeError("Telegram corpus is empty. Check authentication, channel accessibility, and date range.")
    save_outputs(posts, channel_meta)
    print(f"Saved {len(posts)} posts to {DATA_DIR / 'telegram_posts.csv'}")


def main() -> None:
    import asyncio

    asyncio.run(async_main())


if __name__ == "__main__":
    main()
