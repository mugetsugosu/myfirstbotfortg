import json
import os
import re
import sqlite3
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

import requests
from bs4 import BeautifulSoup
from groq import Groq


def load_dotenv(dotenv_path: str = ".env") -> None:
    path = Path(dotenv_path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv(Path(__file__).with_name(".env"))

MODEL_NAME = os.getenv("WB_MODEL_NAME", "llama-3.3-70b-versatile")
DB_PATH = os.getenv("WB_DB_PATH", "wb_assistant.db")
FREE_DAILY_LIMIT = int(os.getenv("WB_FREE_DAILY_LIMIT", "30"))
REQUEST_TIMEOUT = int(os.getenv("WB_REQUEST_TIMEOUT", "30"))

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
ADMIN_ID_RAW = os.getenv("TELEGRAM_ADMIN_ID", "").strip()
ADMIN_ID = int(ADMIN_ID_RAW) if ADMIN_ID_RAW.isdigit() else None

UTC = timezone.utc
http = requests.Session()
http.headers.update({"User-Agent": "WB-Assistant/1.0"})
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

WB_PROXY_POOL = [x.strip() for x in os.getenv("WB_PROXY_POOL", "").split(",") if x.strip()]
WB_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.3 Safari/605.1.15",
]

user_mode = {}
startup_notice_sent = set()
photo_notice_sent = set()
last_wb_request_ts = 0.0
wb_session_cursor = 0
wb_sessions = []


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_day_bounds() -> Tuple[str, str]:
    start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)
    return start.strftime("%Y-%m-%dT%H:%M:%SZ"), end.strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_text(text: str) -> str:
    return " ".join((text or "").split()).strip()


def short_text(text: str, limit: int = 160) -> str:
    text = clean_text(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def is_short_question(text: str) -> bool:
    t = clean_text(text).lower()
    return len(t) <= 60 and (
        "?" in t
        or t in {
            "артикул подойдет",
            "артикул подойдет?",
            "подойдет",
            "подойдет?",
            "можно артикул",
            "можно артикул?",
            "ссылка подойдет",
            "ссылка подойдет?",
        }
    )


def is_only_link_or_id(text: str) -> bool:
    t = clean_text(text)
    return bool(re.fullmatch(r"\d{6,12}", t) or t.startswith(("http://", "https://")))


def needs_more_product_data(text: str) -> bool:
    t = clean_text(text)
    return len(t) < 30 or is_short_question(t) or is_only_link_or_id(t)


def normalize_for_intent(text: str) -> str:
    t = clean_text(text).lower().replace("ё", "е")
    replacements = {
        "  ": " ",
        "ыт ": "ты ",
        " ыт": " ты",
        "можеш": "можешь",
        "умееш": "умеешь",
        "помоч": "помочь",
        "пользоватся": "пользоваться",
        "пользоватса": "пользоваться",
        "начять": "начать",
        "начат": "начать",
        "шяс": "сейчас",
        "сичас": "сейчас",
        "канкурент": "конкурент",
        "канкуренты": "конкуренты",
        "риклама": "реклама",
        "реклма": "реклама",
        "рекламаа": "реклама",
        "карточька": "карточка",
        "канверсия": "конверсия",
        "конверсмя": "конверсия",
        "стратгеия": "стратегия",
        "стратегиа": "стратегия",
        "статегия": "стратегия",
        "нишша": "ниша",
        "нишуь": "нишу",
        "пачему": "почему",
        "почиму": "почему",
        "закозов": "заказов",
        "закозы": "заказы",
        "кликии": "клики",
        "ценаа": "цена",
        "скидкаа": "скидка",
    }
    for a, b in replacements.items():
        t = t.replace(a, b)
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


def fuzzy_match(text: str, variants: List[str], threshold: float = 0.78) -> bool:
    base = normalize_for_intent(text)
    if not base:
        return False
    for variant in variants:
        v = normalize_for_intent(variant)
        if base == v or SequenceMatcher(None, base, v).ratio() >= threshold or v in base or base in v:
            return True
    return False


def contains_fuzzy_token(text: str, variants: List[str], threshold: float = 0.82) -> bool:
    base = normalize_for_intent(text)
    if not base:
        return False
    words = base.split()
    for variant in variants:
        v = normalize_for_intent(variant)
        if not v:
            continue
        if v in base:
            return True
        for word in words:
            if SequenceMatcher(None, word, v).ratio() >= threshold:
                return True
    return False


def contains_any_semantic(text: str, phrases: List[str], word_variants: Optional[List[str]] = None) -> bool:
    base = normalize_for_intent(text)
    for phrase in phrases:
        if normalize_for_intent(phrase) in base:
            return True
    return bool(word_variants and contains_fuzzy_token(base, word_variants))


def detect_consult_chat_intent(text: str) -> Optional[str]:
    base = normalize_for_intent(text)
    if not base:
        return "empty"

    if fuzzy_match(base, ["как дела", "привет", "здравствуй", "добрый день", "добрый вечер", "хай", "ку"], threshold=0.72):
        return "small_talk"

    if contains_any_semantic(
        base,
        ["ты умный", "ты кто", "кто ты", "ты живой", "ты настоящий", "ты бот", "что ты такое", "ты нормальный"],
        ["умный", "бот", "живой", "настоящий", "нормальный"],
    ):
        return "bot_meta"

    if contains_any_semantic(
        base,
        ["какая погода", "что по погоде", "какая сейчас погода", "дождь будет", "холодно ли"],
        ["погода", "дождь", "снег", "солнечно", "ветер", "температура"],
    ):
        return "weather"

    if contains_any_semantic(
        base,
        ["мне скучно", "скучно", "развлеки", "пошути", "скажи шутку", "поболтаем", "давай поболтаем"],
        ["скучно", "шутка", "поболтаем", "развлеки"],
    ):
        return "bored"

    if contains_any_semantic(
        base,
        ["ты тупой", "ты дебил", "ты дурак", "иди нафиг", "пошел нафиг", "че за хрень", "что за хрень"],
        ["блин", "хрень", "фигня", "капец", "жесть", "тупой", "дебил", "дурак", "нафиг", "офигел"],
    ):
        return "rude"

    if contains_any_semantic(
        base,
        ["сука", "бля", "блин", "нахер", "на хер", "охренеть", "охренел", "пиздец", "ебать", "заебал"],
        ["сука", "бля", "блин", "нахер", "охрен", "пиздец", "еба", "заеб"],
    ):
        return "slang"

    return None


def is_wb_related_text(text: str) -> bool:
    return contains_any_semantic(
        text,
        [
            "wildberries",
            "карточка товара",
            "анализ конкурентов",
            "цена душит",
            "сливает бюджет",
            "мало заказов",
            "упали продажи",
            "реклама на wb",
        ],
        [
            "wb",
            "вайлдберриз",
            "карточка",
            "реклама",
            "ctr",
            "конверсия",
            "цена",
            "ниша",
            "ключи",
            "заказы",
            "продажи",
            "товар",
            "выдача",
            "отзывы",
        ],
    )


def build_consult_chat_reply(text: str) -> Optional[str]:
    if is_wb_related_text(text):
        return None
    chat_intent = detect_consult_chat_intent(text)
    if chat_intent == "empty":
        return "Напиши вопрос или ситуацию. Если это про Wildberries, разберу по делу."
    if chat_intent == "small_talk":
        return "Нормально. Если хочешь, можем сразу перейти к Wildberries: ниша, реклама, карточка, цена, конверсия."
    if chat_intent == "bot_meta":
        return "Соображаю нормально. Но полезнее проверять это на реальной задаче по WB, а не на самооценке."
    if chat_intent == "weather":
        return "С погодой я тут не самый надежный синоптик. Но если хочешь, можем вместо прогноза разобрать, почему у карточки штормит CTR."
    if chat_intent == "bored":
        return "Поболтать могу. Но полезнее будет, если кинешь любую ситуацию по WB, даже сырую, и я быстро разложу ее без занудства."
    if chat_intent == "rude":
        return "Понял настрой. Давай без рубки: если есть конкретная боль по WB, разберем спокойно и по делу."
    if chat_intent == "slang":
        return "Эмоция засчитана. Могу и без официоза, но в ответ не огрызаюсь. Если есть вопрос по WB, кидай как есть."
    if len(normalize_for_intent(text).split()) <= 8:
        return "Если это не про Wildberries, отвечу по-человечески коротко. Если про WB, сформулируй задачу, и я включу нужный сценарий."
    return None


def db_connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS users (chat_id INTEGER PRIMARY KEY, username TEXT, first_name TEXT, created_at TEXT, plan TEXT DEFAULT 'free')")
    cur.execute("CREATE TABLE IF NOT EXISTS usage_log (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER, feature TEXT, created_at TEXT)")
    cur.execute("CREATE TABLE IF NOT EXISTS user_memory (chat_id INTEGER PRIMARY KEY, last_mode TEXT, last_input TEXT, last_output TEXT, updated_at TEXT)")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS project_context ("
        "chat_id INTEGER PRIMARY KEY, product_name TEXT, niche TEXT, audience TEXT, segment TEXT, price TEXT, notes TEXT, updated_at TEXT)"
    )
    cur.execute(
        "CREATE TABLE IF NOT EXISTS project_profiles ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, profile_name TEXT NOT NULL, "
        "product_name TEXT, niche TEXT, audience TEXT, segment TEXT, price TEXT, notes TEXT, updated_at TEXT, "
        "UNIQUE(chat_id, profile_name))"
    )
    cur.execute(
        "CREATE TABLE IF NOT EXISTS seller_subscriptions ("
        "chat_id INTEGER PRIMARY KEY, tariff_code TEXT, price_rub INTEGER, expires_at TEXT, activated_at TEXT)"
    )
    cur.execute(
        "CREATE TABLE IF NOT EXISTS seller_tokens ("
        "chat_id INTEGER PRIMARY KEY, api_key TEXT, token_mask TEXT, capabilities TEXT, seller_name TEXT, "
        "seller_id TEXT, updated_at TEXT)"
    )
    cur.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER, mode TEXT, input TEXT, output TEXT, created_at TEXT)")
    cur.execute("CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER, message TEXT, created_at TEXT)")
    cur.execute("CREATE TABLE IF NOT EXISTS errors (id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, message TEXT, created_at TEXT)")
    cur.execute("CREATE TABLE IF NOT EXISTS bot_state (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
    cur.execute("CREATE TABLE IF NOT EXISTS wb_cache (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, expires_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
    conn.commit()
    conn.close()


def log_error(source: str, message: str):
    try:
        conn = db_connect()
        cur = conn.cursor()
        cur.execute("INSERT INTO errors (source, message, created_at) VALUES (?, ?, ?)", (source, str(message)[:3000], now_utc()))
        conn.commit()
        conn.close()
    except Exception:
        pass


def set_state(key: str, value: str):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO bot_state (key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        (key, value, now_utc()),
    )
    conn.commit()
    conn.close()


def get_state(key: str) -> Optional[str]:
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT value FROM bot_state WHERE key = ?", (key,))
    row = cur.fetchone()
    conn.close()
    return row["value"] if row else None


def get_wb_cache(cache_key: str) -> Optional[dict]:
    try:
        conn = db_connect()
        cur = conn.cursor()
        cur.execute("SELECT payload, expires_at FROM wb_cache WHERE cache_key = ?", (cache_key,))
        row = cur.fetchone()
        conn.close()
    except sqlite3.OperationalError:
        init_db()
        return None
    if not row:
        return None
    if row["expires_at"] <= now_utc():
        return None
    try:
        return json.loads(row["payload"])
    except Exception:
        return None


def set_wb_cache(cache_key: str, payload: dict, ttl_seconds: int = 21600):
    expires_at = (datetime.now(UTC) + timedelta(seconds=ttl_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        conn = db_connect()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO wb_cache (cache_key, payload, expires_at, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(cache_key) DO UPDATE SET payload = excluded.payload, expires_at = excluded.expires_at, updated_at = excluded.updated_at",
            (cache_key, json.dumps(payload, ensure_ascii=False), expires_at, now_utc()),
        )
        conn.commit()
        conn.close()
    except sqlite3.OperationalError:
        init_db()


def ensure_user(chat_id: int, username: str = "", first_name: str = ""):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT chat_id FROM users WHERE chat_id = ?", (chat_id,))
    row = cur.fetchone()
    if row is None:
        cur.execute(
            "INSERT INTO users (chat_id, username, first_name, created_at, plan) VALUES (?, ?, ?, ?, 'free')",
            (chat_id, username or "", first_name or "", now_utc()),
        )
    else:
        cur.execute("UPDATE users SET username = ?, first_name = ? WHERE chat_id = ?", (username or "", first_name or "", chat_id))
    conn.commit()
    conn.close()


def get_today_usage_count(chat_id: int) -> int:
    conn = db_connect()
    cur = conn.cursor()
    start_of_day, end_of_day = utc_day_bounds()
    cur.execute(
        "SELECT COUNT(*) FROM usage_log WHERE chat_id = ? AND created_at >= ? AND created_at < ?",
        (chat_id, start_of_day, end_of_day),
    )
    count = cur.fetchone()[0]
    conn.close()
    return count


def log_usage(chat_id: int, feature: str):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("INSERT INTO usage_log (chat_id, feature, created_at) VALUES (?, ?, ?)", (chat_id, feature, now_utc()))
    conn.commit()
    conn.close()


def can_use_feature(chat_id: int) -> Tuple[bool, Optional[int]]:
    used = get_today_usage_count(chat_id)
    return (used < FREE_DAILY_LIMIT, used)


def save_last_interaction(chat_id: int, mode: str, user_input: str, output_text: str):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO user_memory (chat_id, last_mode, last_input, last_output, updated_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(chat_id) DO UPDATE SET last_mode = excluded.last_mode, last_input = excluded.last_input, "
        "last_output = excluded.last_output, updated_at = excluded.updated_at",
        (chat_id, mode or "", user_input or "", output_text or "", now_utc()),
    )
    conn.commit()
    conn.close()


def save_project_context(chat_id: int, context: dict):
    profile_name = clean_text(context.get("profile_name") or context.get("product_name") or "Основной")
    conn = db_connect()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO project_profiles (chat_id, profile_name, product_name, niche, audience, segment, price, notes, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(chat_id, profile_name) DO UPDATE SET "
        "product_name = excluded.product_name, niche = excluded.niche, audience = excluded.audience, "
        "segment = excluded.segment, price = excluded.price, notes = excluded.notes, updated_at = excluded.updated_at",
        (
            chat_id,
            profile_name,
            context.get("product_name", ""),
            context.get("niche", ""),
            context.get("audience", ""),
            context.get("segment", ""),
            context.get("price", ""),
            context.get("notes", ""),
            now_utc(),
        ),
    )
    cur.execute(
        "INSERT INTO project_context (chat_id, product_name, niche, audience, segment, price, notes, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(chat_id) DO UPDATE SET "
        "product_name = excluded.product_name, niche = excluded.niche, audience = excluded.audience, "
        "segment = excluded.segment, price = excluded.price, notes = excluded.notes, updated_at = excluded.updated_at",
        (
            chat_id,
            context.get("product_name", ""),
            context.get("niche", ""),
            context.get("audience", ""),
            context.get("segment", ""),
            context.get("price", ""),
            context.get("notes", ""),
            now_utc(),
        ),
    )
    conn.commit()
    conn.close()
    set_state(f"active_project_profile:{chat_id}", profile_name)


def get_project_context(chat_id: int) -> Optional[dict]:
    migrate_legacy_project_context(chat_id)
    active_profile = get_active_project_profile(chat_id)
    if active_profile:
        profile = get_project_profile(chat_id, active_profile)
        if profile:
            return profile
    conn = db_connect()
    cur = conn.cursor()
    cur.execute(
        "SELECT product_name, niche, audience, segment, price, notes, updated_at FROM project_context WHERE chat_id = ?",
        (chat_id,),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def clear_project_context(chat_id: int):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("DELETE FROM project_context WHERE chat_id = ?", (chat_id,))
    cur.execute("DELETE FROM project_profiles WHERE chat_id = ?", (chat_id,))
    conn.commit()
    conn.close()
    set_state(f"active_project_profile:{chat_id}", "")


def migrate_legacy_project_context(chat_id: int):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT profile_name FROM project_profiles WHERE chat_id = ? LIMIT 1", (chat_id,))
    existing = cur.fetchone()
    if existing:
        conn.close()
        return
    cur.execute(
        "SELECT product_name, niche, audience, segment, price, notes, updated_at FROM project_context WHERE chat_id = ?",
        (chat_id,),
    )
    legacy = cur.fetchone()
    if not legacy:
        conn.close()
        return
    profile_name = clean_text(legacy["product_name"] or "Основной")
    cur.execute(
        "INSERT INTO project_profiles (chat_id, profile_name, product_name, niche, audience, segment, price, notes, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            chat_id,
            profile_name,
            legacy["product_name"] or "",
            legacy["niche"] or "",
            legacy["audience"] or "",
            legacy["segment"] or "",
            legacy["price"] or "",
            legacy["notes"] or "",
            legacy["updated_at"] or now_utc(),
        ),
    )
    conn.commit()
    conn.close()
    if not get_state(f"active_project_profile:{chat_id}"):
        set_state(f"active_project_profile:{chat_id}", profile_name)


def get_active_project_profile(chat_id: int) -> str:
    return clean_text(get_state(f"active_project_profile:{chat_id}") or "")


def set_active_project_profile(chat_id: int, profile_name: str):
    set_state(f"active_project_profile:{chat_id}", clean_text(profile_name))


def list_project_profiles(chat_id: int) -> List[dict]:
    migrate_legacy_project_context(chat_id)
    conn = db_connect()
    cur = conn.cursor()
    cur.execute(
        "SELECT profile_name, product_name, niche, audience, segment, price, notes, updated_at "
        "FROM project_profiles WHERE chat_id = ? ORDER BY updated_at DESC, id DESC",
        (chat_id,),
    )
    rows = [dict(row) for row in cur.fetchall()]
    conn.close()
    return rows


def get_project_profile(chat_id: int, profile_name: str) -> Optional[dict]:
    if not profile_name:
        return None
    migrate_legacy_project_context(chat_id)
    conn = db_connect()
    cur = conn.cursor()
    cur.execute(
        "SELECT profile_name, product_name, niche, audience, segment, price, notes, updated_at "
        "FROM project_profiles WHERE chat_id = ? AND profile_name = ?",
        (chat_id, profile_name),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def delete_project_profile(chat_id: int, profile_name: str) -> bool:
    if not profile_name:
        return False
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("DELETE FROM project_profiles WHERE chat_id = ? AND profile_name = ?", (chat_id, profile_name))
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    if deleted and get_active_project_profile(chat_id) == profile_name:
        profiles = list_project_profiles(chat_id)
        set_active_project_profile(chat_id, profiles[0]["profile_name"] if profiles else "")
        if not profiles:
            conn = db_connect()
            cur = conn.cursor()
            cur.execute("DELETE FROM project_context WHERE chat_id = ?", (chat_id,))
            conn.commit()
            conn.close()
    return deleted


def save_history(chat_id: int, mode: str, inp: str, out: str):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("INSERT INTO history (chat_id, mode, input, output, created_at) VALUES (?, ?, ?, ?, ?)", (chat_id, mode, inp, out, now_utc()))
    conn.commit()
    conn.close()


def get_last_history(chat_id: int, limit: int = 5):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT mode, input, output, created_at FROM history WHERE chat_id = ? ORDER BY id DESC LIMIT ?", (chat_id, limit))
    rows = cur.fetchall()
    conn.close()
    return rows


def get_feature_stats(chat_id: int):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT feature, COUNT(*) FROM usage_log WHERE chat_id = ? GROUP BY feature ORDER BY COUNT(*) DESC", (chat_id,))
    rows = cur.fetchall()
    conn.close()
    return rows


def get_history_count(chat_id: int) -> int:
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM history WHERE chat_id = ?", (chat_id,))
    count = cur.fetchone()[0]
    conn.close()
    return count


def get_last_active_at(chat_id: int) -> Optional[str]:
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT updated_at FROM user_memory WHERE chat_id = ?", (chat_id,))
    row = cur.fetchone()
    conn.close()
    return row["updated_at"] if row else None


def save_feedback(chat_id: int, text: str):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("INSERT INTO feedback (chat_id, message, created_at) VALUES (?, ?, ?)", (chat_id, text, now_utc()))
    conn.commit()
    conn.close()


def http_json(method, url: str, **kwargs) -> Optional[dict]:
    try:
        response = method(url, timeout=kwargs.pop("timeout", REQUEST_TIMEOUT), **kwargs)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        log_error("http_json", f"{url} | {exc}")
        return None


def build_wb_sessions() -> List[requests.Session]:
    sessions = []
    proxy_pool = WB_PROXY_POOL or [""]
    for idx, user_agent in enumerate(WB_USER_AGENTS):
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
                "Referer": "https://www.wildberries.ru/",
            }
        )
        proxy = proxy_pool[idx % len(proxy_pool)]
        if proxy:
            session.proxies.update({"http": proxy, "https": proxy})
        sessions.append(session)
    return sessions


def get_wb_session() -> requests.Session:
    global wb_session_cursor, wb_sessions
    if not wb_sessions:
        wb_sessions = build_wb_sessions()
    session = wb_sessions[wb_session_cursor % len(wb_sessions)]
    wb_session_cursor += 1
    return session


def wb_request(url: str, headers=None, timeout: int = 15, params=None, expect_json: bool = True):
    last_error = None
    for _ in range(max(2, len(WB_USER_AGENTS))):
        throttle_wb_requests()
        session = get_wb_session()
        merged_headers = dict(session.headers)
        if headers:
            merged_headers.update(headers)
        try:
            response = session.get(url, headers=merged_headers, timeout=timeout, params=params)
            if response.status_code in {429, 498}:
                last_error = f"{response.status_code}"
                time.sleep(1.5)
                continue
            response.raise_for_status()
            return response.json() if expect_json else response.text
        except Exception as exc:
            last_error = str(exc)
            continue
    log_error("wb_request", f"{url} | {last_error}")
    return None


def telegram_request(method: str, data=None, files=None):
    result = http_json(http.post, f"https://api.telegram.org/bot{TOKEN}/{method}", data=data or {}, files=files)
    return result or {"ok": False, "error": "telegram request failed"}


def send(chat_id: int, text: str, kb=None):
    parts = [text[i : i + 3800] for i in range(0, len(text), 3800)] or [""]
    for idx, part in enumerate(parts):
        payload = {"chat_id": chat_id, "text": part}
        if kb and idx == len(parts) - 1:
            payload["reply_markup"] = json.dumps(kb, ensure_ascii=False)
        telegram_request("sendMessage", payload)


def root_menu():
    return {"keyboard": [["🧩 Карточка и фото"], ["📊 Аналитика"], ["⚙️ Лимиты и связь"]], "resize_keyboard": True}


def menu_card():
    return {
        "keyboard": [["🔍 Разбор карточки", "✍️ Генерация карточки"], ["🛠 Улучшить карточку", "🏷 Переписать название"], ["📸 Фото", "📈 Поднять CTR"], ["🔑 Подобрать ключи"], ["⬅️ Назад"]],
        "resize_keyboard": True,
    }


def menu_analytics():
    return {
        "keyboard": [
            ["🎯 WB-консультант"],
            ["🧮 Разбор по цифрам", "🚨 Продажи упали"],
            ["🗣 Разбор отзывов", "📣 Анализ конкурентов"],
            ["🧠 Контекст товара"],
            ["📜 История", "📈 Аналитика"],
            ["⬅️ Назад"],
        ],
        "resize_keyboard": True,
    }


def menu_system():
    return {"keyboard": [["📊 Лимиты"], ["💬 Обратная связь"], ["⬅️ Назад"]], "resize_keyboard": True}


def start_text():
    return (
        "🔥 WB Assistant Pro\n\n"
        "🧩 Карточка и фото — текст, название, CTR, визуал\n"
        "📊 Аналитика — консультации, история, разбор ниши и конкурентов\n"
        "⚙️ Лимиты и связь — лимиты и обратная связь\n\n"
        "Выбери раздел 👇"
    )


def photo_soon_notice():
    return "Очень скоро добавится распознавание фото"


def hint_text(mode: str) -> str:
    hints = {
        "audit": "Пришли текст карточки одним сообщением.\n\nЛучше добавить:\n• название\n• описание\n• характеристики\n• цену",
        "generate": "Опиши товар одним сообщением.\n\nЧто прислать:\n• что это за товар\n• для кого он\n• преимущества\n• материал\n• ценовой сегмент",
        "improve": "Вставь текущий текст карточки.\n\nМожно просто скопировать:\n• название\n• буллеты\n• описание\n• характеристики",
        "title": "Пришли текущее название или короткое описание товара.",
        "photo": "Пока распознавание фото ещё не подключено.\n\nОпиши:\n• что сейчас на фото\n• фон\n• что не нравится\n• что хочешь улучшить",
        "ctr": "Пришли название, описание, цену и по возможности что стоит на первом фото.",
        "keywords": "Пришли название товара или короткое описание. По тексту это работает стабильнее, чем по ссылке или артикулу.",
        "product_lookup": "Пришли ссылку Wildberries, артикул или название. Если WB не отдаст данные, бот предупредит об этом.",
        "consult": "Задай вопрос по Wildberries.\n\nНапример:\n• сделай стратегию по шлепанцам\n• почему много кликов и мало заказов\n• как зайти в нишу\n• что делать с рекламой",
        "numbers": (
            "Пришли цифры одним сообщением.\n\n"
            "Можно так:\n"
            "• показы: 12000\n• клики: 320\n• CTR: 2.6%\n• в корзину: 41\n• заказы: 9\n• цена: 1890\n• бюджет: 5400"
        ),
        "crisis": (
            "Опиши ситуацию одним сообщением.\n\n"
            "Лучше добавить:\n"
            "• что именно просело\n• когда началось\n• что менял\n• есть ли реклама\n• что по цене и отзывам"
        ),
        "reviews": (
            "Вставь отзывы или вопросы покупателей одним сообщением.\n\n"
            "Лучше от 3 штук.\n"
            "Можно вперемешку: отзывы, жалобы, вопросы."
        ),
        "context_memory": (
            "Сохрани контекст товара или проекта одним сообщением.\n\n"
            "Пример:\n"
            "• профиль: шлепанцы лето\n"
            "• товар: женские шлепанцы\n"
            "• ниша: летняя обувь\n"
            "• аудитория: женщины 25-40\n"
            "• сегмент: средний\n"
            "• цена: 1890\n"
            "• заметки: нужен упор на комфорт и легкость\n\n"
            "Команды:\n"
            "• список — показать все профили\n"
            "• показать — показать сохраненный контекст\n"
            "• включи имя_профиля — переключить активный\n"
            "• удали имя_профиля — удалить профиль\n"
            "• очистить — удалить все профили"
        ),
        "competitor_pressure": "Введи поисковый запрос, как его вводит покупатель на WB.\n\nПримеры:\n• шлепанцы\n• духи том форд",
        "raw_search": "Пришли поисковый запрос, артикул или ссылку WB. Данные зависят от доступности WB и могут не вернуться.",
        "feedback": "Напиши, что не так 👇",
    }
    return hints.get(mode, "Пришли данные одним сообщением.")


def parse_manual_input(text: str) -> dict:
    lines = text.split("\n")
    title = ""
    brand = ""
    price = ""
    desc = []
    chars = []
    for raw_line in lines:
        line = clean_text(raw_line)
        if not line:
            continue
        low = line.lower()
        if not title and 4 <= len(line) <= 140:
            title = line
            continue
        if not brand and ("бренд" in low or "марка" in low):
            brand = line
            continue
        if not price and any(x in low for x in ["руб", "₽", "р.", "цена"]):
            price = line
            continue
        if ":" in line or len(line) <= 90:
            chars.append(line)
        else:
            desc.append(line)
    if not title:
        nonempty = [clean_text(x) for x in lines if clean_text(x)]
        if nonempty:
            title = nonempty[0][:140]
    return {"title": title, "brand": brand, "price": price, "description": " ".join(desc).strip(), "characteristics": chars[:15], "raw_text": text.strip()}


def has_card_data(data: dict) -> bool:
    title = clean_text(data.get("title", ""))
    desc = clean_text(data.get("description", ""))
    chars = [clean_text(x) for x in data.get("characteristics", []) if clean_text(x)]
    raw_text = clean_text(data.get("raw_text", ""))
    return len(title) >= 5 and (len(desc) >= 80 or len(chars) >= 4 or len(raw_text) >= 250)


def wb_search_urls(keyword: str, page: int = 1) -> List[str]:
    q = requests.utils.quote(keyword)
    common = (
        "?ab_testing=false&appType=1&curr=rub&dest=-1257786&hide_dtype=13&lang=ru&resultset=catalog"
        f"&sort=popular&spp=30&suppressSpellcheck=false&query={q}&page={page}"
    )
    return [
        f"https://search.wb.ru/exactmatch/ru/common/v13/search{common}",
        f"https://search.wb.ru/exactmatch/ru/common/v12/search{common}",
        f"https://search.wb.ru/exactmatch/ru/common/v11/search{common}",
    ]


def wb_search_v18(
    query: str,
    page: int = 1,
    currency: str = "rub",
    language: str = "ru",
    dest: int = 12358496,
) -> List[dict]:
    cache_key = f"wb_search_v18:{query}:{page}:{currency}:{language}:{dest}"
    cached = get_wb_cache(cache_key)
    if cached and isinstance(cached.get("products"), list):
        return cached["products"]

    url = "https://search.wb.ru/exactmatch/ru/common/v18/search"
    params = {
        "ab_testing": "false",
        "appType": 1,
        "curr": currency,
        "dest": dest,
        "inheritFilters": "false",
        "lang": language,
        "page": page,
        "query": query,
        "resultset": "catalog",
        "sort": "popular",
        "spp": 30,
        "suppressSpellcheck": "false",
    }
    data = wb_request(url, params=params, timeout=15, expect_json=True)
    products = extract_products_from_search_json(data)
    if products:
        set_wb_cache(cache_key, {"products": products}, ttl_seconds=3600)
        return products
    if isinstance(data, dict) and isinstance(data.get("products"), list):
        set_wb_cache(cache_key, {"products": data["products"]}, ttl_seconds=3600)
        return data["products"]
    return []


def extract_wb_nm_id(text: str) -> Optional[str]:
    raw = clean_text(text)
    if not raw:
        return None
    direct = re.fullmatch(r"\d{6,12}", raw)
    if direct:
        return direct.group(0)
    patterns = [
        r"/catalog/(\d{6,12})/",
        r"[?&]nm=(\d{6,12})",
        r"[?&]nm_id=(\d{6,12})",
        r"/detail\.aspx.*?[?&]nm=(\d{6,12})",
        r"\b(\d{6,12})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def fetch_wb_product_page_info(nm_id: str) -> dict:
    cache_key = f"wb_product_page:{nm_id}"
    cached = get_wb_cache(cache_key)
    if cached:
        if is_generic_wb_title(cached.get("title", "")):
            cached["title"] = ""
            cached["query"] = nm_id
        return cached

    url = f"https://www.wildberries.ru/catalog/{nm_id}/detail.aspx"
    result = {"nm_id": nm_id, "url": url, "title": "", "query": nm_id, "fetch_error": "", "http_status": None}
    try:
        throttle_wb_requests()
        response = get_wb_session().get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
                "Referer": "https://www.wildberries.ru/",
            },
            timeout=15,
        )
        result["http_status"] = response.status_code
        if response.status_code == 498:
            result["fetch_error"] = "wb_product_blocked"
            title = try_extract_title_from_search_context(f"site:wildberries.ru {nm_id}")
            if title:
                result["title"] = title
                result["query"] = title
            set_wb_cache(cache_key, result, ttl_seconds=1800)
            return result
        response.raise_for_status()
        title_match = re.search(r"<title>(.*?)</title>", response.text, re.IGNORECASE | re.DOTALL)
        if title_match:
            title = clean_text(title_match.group(1))
            title = re.sub(r"\s*[|]\s*Wildberries.*$", "", title, flags=re.IGNORECASE)
            if not is_generic_wb_title(title):
                result["title"] = title
                result["query"] = title or nm_id
    except Exception as exc:
        result["fetch_error"] = str(exc)
        title = try_extract_title_from_search_context(f"site:wildberries.ru {nm_id}")
        if title and not is_generic_wb_title(title):
            result["title"] = title
            result["query"] = title
        log_error("fetch_wb_product_page_info", f"{nm_id} | {exc}")
    set_wb_cache(cache_key, result, ttl_seconds=1800 if result.get("fetch_error") else 21600)
    return result


def resolve_wb_input(text: str) -> dict:
    raw = clean_text(text)
    nm_id = extract_wb_nm_id(raw)
    if nm_id:
        info = fetch_wb_product_page_info(nm_id)
        info["input_type"] = "product"
        info["original"] = raw
        return info
    return {"input_type": "query", "original": raw, "query": raw, "title": "", "nm_id": None, "url": ""}


def format_wb_product_line(product: dict) -> str:
    title = clean_text(str(product.get("name") or product.get("brand") or ""))
    subj = clean_text(str(product.get("subjectName") or product.get("subject") or ""))
    rating = product.get("reviewRating")
    feedbacks = product.get("feedbacks")
    price_u = (
        product.get("salePriceU")
        or product.get("priceU")
        or product.get("sizes", [{}])[0].get("price", {}).get("basic")
        or 0
    )
    price = int(price_u / 100) if price_u else 0
    ad_mark = "реклама" if is_ad_product(product) else "органика"
    return f"{title} | {subj} | {price}₽ | рейтинг {rating} | отзывов {feedbacks} | {ad_mark}"


def build_product_lookup_context(text: str) -> dict:
    resolved = resolve_wb_input(text)
    search_query = resolved["query"]
    products = wb_search_v18(search_query, page=1)
    if not products and resolved.get("title") and resolved["title"] != search_query:
        search_query = resolved["title"]
        products = wb_search_v18(search_query, page=1)
    top_product = products[0] if products else None
    return {
        "resolved": resolved,
        "search_query": search_query,
        "products": products[:10],
        "top_product": top_product,
        "snippets": [format_wb_product_line(p) for p in products[:10]] if products else get_search_page_snippets(search_query, max_pages=1)[:10],
    }


def analyze_product_reference(text: str) -> str:
    context = build_product_lookup_context(text)
    resolved = context["resolved"]
    top_product = context["top_product"] or {}
    snippets_text = "\n".join(f"- {x}" for x in context["snippets"]) if context["snippets"] else "Нет данных по выдаче"
    if not resolved.get("title") and not context["products"]:
        if resolved.get("fetch_error") == "wb_product_blocked" or resolved.get("http_status") == 498:
            return (
                "Ссылку я распознал, но Wildberries не отдал данные по карточке.\n\n"
                "Что произошло:\n"
                "• артикул из ссылки извлечен правильно\n"
                "• запрос к карточке получил блокировку WB `HTTP 498`\n"
                "• поиск по выдаче тоже не дал надежных данных по товару\n\n"
                "Что можно сделать:\n"
                "• повторить запрос позже\n"
                "• прислать название товара текстом\n"
                "• прислать текст карточки вручную для полноценного разбора"
            )
        return (
            "Ссылку или артикул я распознал, но не смог получить достаточно данных по товару из WB.\n\n"
            "Лучше пришли:\n"
            "• название товара\n"
            "• или текст карточки\n"
            "• или попробуй позже, если WB временно режет запросы"
        )
    prompt = f"""
Разбери товар Wildberries по артикулу, ссылке или названию.

Вход пользователя:
{text}

Нормализованный запрос:
{context["search_query"]}

Карточка:
Артикул: {resolved.get("nm_id") or "нет"}
URL: {resolved.get("url") or "нет"}
Title страницы: {resolved.get("title") or "нет"}

Топовый товар из выдачи:
Название: {top_product.get("name") or ""}
Бренд: {top_product.get("brand") or ""}
Категория: {top_product.get("subjectName") or top_product.get("subject") or ""}
Цена: {((top_product.get("salePriceU") or top_product.get("priceU") or 0) / 100) if (top_product.get("salePriceU") or top_product.get("priceU")) else ""}
Рейтинг: {top_product.get("reviewRating") or ""}
Отзывов: {top_product.get("feedbacks") or ""}

Сниппеты выдачи:
{snippets_text}

Верни:
1. Что это за товар и как он читается в выдаче
2. Что видно по позиционированию
3. Какие 3 риска у карточки
4. Какие 3 точки роста у карточки
5. Какие ключи тестировать первыми
6. Что сделать следующим шагом
    """.strip()
    return ask_llm(prompt, "Ты практик Wildberries. Пиши предметно, без воды.")


def build_competitor_query(text: str) -> str:
    resolved = resolve_wb_input(text)
    query = resolved["query"]
    if resolved.get("nm_id"):
        context = build_product_lookup_context(text)
        top_product = context.get("top_product") or {}
        candidate = clean_text(
            " ".join(
                [
                    str(top_product.get("subjectName") or top_product.get("subject") or ""),
                    str(top_product.get("name") or resolved.get("title") or ""),
                ]
            )
        )
        if candidate and not candidate.isdigit():
            return candidate[:120]
        if resolved.get("title") and not resolved["title"].isdigit():
            return resolved["title"]
    return query


def extract_products_from_search_json(data) -> List[dict]:
    if not isinstance(data, dict):
        return []
    for candidate in (data.get("data", {}).get("products"), data.get("data", {}).get("items"), data.get("products")):
        if isinstance(candidate, list):
            return candidate
    return []


def is_ad_product(product: dict) -> bool:
    if not isinstance(product, dict):
        return False
    ad_fields = [product.get("advertId"), product.get("advert"), product.get("isAdvert"), product.get("promoTextCard"), product.get("cpm"), product.get("adverts")]
    if any(x not in (None, False, "", 0, []) for x in ad_fields):
        return True
    log_obj = product.get("log", {})
    return isinstance(log_obj, dict) and bool(log_obj.get("advert") or log_obj.get("advertId"))


def get_json(url: str, headers=None, timeout: int = 15, params=None):
    return http_json(http.get, url, headers=headers, timeout=timeout, params=params)


def throttle_wb_requests(min_interval: float = 1.2):
    global last_wb_request_ts
    now_ts = time.time()
    delta = now_ts - last_wb_request_ts
    if delta < min_interval:
        time.sleep(min_interval - delta)
    last_wb_request_ts = time.time()


def try_extract_title_from_search_context(text: str) -> str:
    banned_fragments = [
        "wildberries цифровой",
        "wildberries",
        "покупка и продажа цифровых товаров",
        "интернет магазин",
    ]
    lines = [line.strip("- ").strip() for line in search_web_context(text, max_results=3).splitlines() if line.strip()]
    for line in lines:
        parts = [clean_text(part) for part in line.split("|") if clean_text(part)]
        for part in parts:
            if "wildberries" in part.lower():
                candidate = re.sub(r"\s*[|]\s*wildberries.*$", "", part, flags=re.IGNORECASE).strip()
                candidate_low = candidate.lower()
                if candidate and not candidate.isdigit() and not any(fragment in candidate_low for fragment in banned_fragments):
                    return candidate
        if parts:
            candidate = re.sub(r"\s*[|]\s*wildberries.*$", "", parts[0], flags=re.IGNORECASE).strip()
            candidate_low = candidate.lower()
            if candidate and not candidate.isdigit() and not any(fragment in candidate_low for fragment in banned_fragments):
                return candidate
    return ""


def is_generic_wb_title(title: str) -> bool:
    title_low = clean_text(title).lower()
    if not title_low:
        return False
    return any(
        fragment in title_low
        for fragment in [
            "wildberries цифровой",
            "покупка и продажа цифровых товаров",
            "интернет магазин wildberries",
        ]
    )


def get_search_page_snippets(query: str, max_pages: int = 2) -> List[str]:
    snippets: List[str] = []
    resolved = resolve_wb_input(query)
    search_query = resolved["query"]
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.wildberries.ru/", "Accept": "application/json, text/plain, */*"}
    for page in range(1, max_pages + 1):
        products = wb_search_v18(search_query, page=page)
        if products:
            for p in products[:20]:
                snippets.append(format_wb_product_line(p))
            if snippets:
                return snippets
        for url in wb_search_urls(search_query, page):
            data = wb_request(url, headers=headers, expect_json=True)
            products = extract_products_from_search_json(data)
            if not products:
                continue
            for p in products[:20]:
                snippets.append(format_wb_product_line(p))
            if snippets:
                return snippets
    return snippets


def get_raw_search_dump(text: str, max_items: int = 10) -> str:
    resolved = resolve_wb_input(text)
    search_query = resolved["query"]
    products = wb_search_v18(search_query, page=1)
    if not products:
        for url in wb_search_urls(search_query, 1):
            data = wb_request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.wildberries.ru/", "Accept": "application/json, text/plain, */*"}, expect_json=True)
            products = extract_products_from_search_json(data)
            if products:
                break
    if not products:
        return "Не удалось получить сырую выдачу WB."

    sample = products[:max_items]
    prices = []
    ratings = []
    feedbacks = []
    ads = 0
    lines = []
    for idx, product in enumerate(sample, 1):
        lines.append(f"{idx}. {format_wb_product_line(product)}")
        price_u = product.get("salePriceU") or product.get("priceU") or product.get("sizes", [{}])[0].get("price", {}).get("basic") or 0
        if price_u:
            prices.append(price_u / 100)
        if product.get("reviewRating"):
            ratings.append(product["reviewRating"])
        if product.get("feedbacks"):
            feedbacks.append(product["feedbacks"])
        if is_ad_product(product):
            ads += 1

    header = [f"Запрос: {search_query}"]
    if resolved.get("nm_id"):
        header.append(f"Артикул: {resolved['nm_id']}")
    if resolved.get("title"):
        header.append(f"Товар: {resolved['title']}")
    stats = []
    if prices:
        stats.append(f"Средняя цена: {sum(prices) / len(prices):.0f}₽")
    if ratings:
        stats.append(f"Средний рейтинг: {sum(ratings) / len(ratings):.2f}")
    if feedbacks:
        stats.append(f"Среднее отзывов: {sum(feedbacks) / len(feedbacks):.0f}")
    stats.append(f"Рекламных карточек в топ-{len(sample)}: {ads}")
    return "\n".join(header + ["", "Сводка: " + " | ".join(stats), "", "Сырая выдача:"] + lines)


def search_web_context(query: str, max_results: int = 5) -> str:
    try:
        response = http.post("https://html.duckduckgo.com/html/", data={"q": query}, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        results = []
        for block in soup.select(".result")[:max_results]:
            title_el = block.select_one(".result__title")
            snippet_el = block.select_one(".result__snippet")
            title = clean_text(title_el.get_text(" ", strip=True)) if title_el else ""
            snippet = clean_text(snippet_el.get_text(" ", strip=True)) if snippet_el else ""
            row = " | ".join([x for x in [title, snippet] if x])
            if row:
                results.append(row)
        return "\n".join(f"- {x}" for x in results)
    except Exception as exc:
        log_error("search_web_context", str(exc))
        return ""


def ask_llm(user_prompt: str, system_prompt: Optional[str] = None) -> str:
    if not client:
        return "LLM не настроен. Укажи переменную окружения GROQ_API_KEY."
    messages = [{
        "role": "system",
        "content": (
            "WB в этом диалоге всегда означает Wildberries marketplace, а не Warner Bros. "
            "Не описывай ход мысли и не давай meta-объяснения. "
            "Сразу давай конечный полезный ответ для пользователя. "
            "Пиши по делу, структурно и практично, без воды. "
            "Если запрос нетривиальный, сначала пойми реальную задачу пользователя, а не тащи ответ в ближайший шаблон. "
            "Если данных мало, не выдумывай факты: коротко скажи, чего не хватает, и дай временную рабочую гипотезу."
        ),
    }]
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    try:
        res = client.chat.completions.create(model=MODEL_NAME, messages=messages)
        return res.choices[0].message.content.strip()
    except Exception as exc:
        log_error("ask_llm", str(exc))
        return "Ошибка генерации ответа. Попробуй ещё раз."

def service_capabilities_text() -> str:
    return (
        "Вот чем я могу помочь по Wildberries:\n\n"
        "• разобрать карточку и показать, что мешает продажам\n"
        "• придумать сильное название и описание\n"
        "• подсказать, как поднять CTR\n"
        "• подобрать ключи по описанию товара\n"
        "• разобрать нишу и конкурентов\n"
        "• помочь со стратегией входа в нишу\n"
        "• подсказать по цене, рекламе и конверсии\n"
        "• помочь с идеями по фото по твоему описанию"
    )


def service_how_to_use_text() -> str:
    return (
        "Пользоваться просто:\n\n"
        "• в «Карточка и фото» — работаешь с названием, описанием, CTR и фото\n"
        "• в «Аналитика» — вопросы по стратегии, рекламе, цене, нише и конкурентам\n"
        "• в «Лимиты и связь» — смотришь лимиты и отправляешь фидбек"
    )


def service_start_text() -> str:
    return (
        "Начать лучше так:\n\n"
        "• стратегия или разбор ниши — «Аналитика» → «WB-консультант»\n"
        "• улучшение карточки — «Карточка и фото»\n"
        "• ключи — «Подобрать ключи» и пришли описание товара текстом\n"
        "• идеи по фото — «Фото» и опиши кадр"
    )


def detect_service_question(text: str) -> Optional[str]:
    if fuzzy_match(text, ["что ты можешь", "что ты умеешь", "чем можешь помочь", "что умееш", "что ыт можешь", "чем можеш помочь", "какие функции", "что делаешь"], threshold=0.72):
        return "capabilities"
    if fuzzy_match(text, ["как пользоваться", "как пользоватся", "как пользоваться ботом", "как работат", "как работать", "как это работает"], threshold=0.74):
        return "how_to_use"
    if fuzzy_match(text, ["с чего начать", "с чего начять", "что мне сюда писать", "что сюда писать", "как начать"], threshold=0.74):
        return "start"
    return None


def detect_consult_intent(text: str) -> str:
    service_q = detect_service_question(text)
    if service_q == "capabilities":
        return "consult_capabilities"
    if service_q == "how_to_use":
        return "consult_how_to_use"
    if service_q == "start":
        return "consult_start"

    base = normalize_for_intent(text)
    if contains_any_semantic(base, ["сделай стратегию", "стратегия по", "как зайти в нишу", "как войти в нишу", "с чего начать", "план запуска", "как продавать", "куда заходить", "какой сегмент"], ["стратегия", "ниша", "сегмент", "план"]):
        return "consult_strategy"
    if contains_any_semantic(base, ["цена душит", "дорого стоит", "слишком дешево", "как ставить цену"], ["цена", "дорого", "дешево", "скидка", "демпинг", "маржа"]):
        return "consult_price"
    if contains_any_semantic(base, ["что с рекламой", "сливает бюджет", "что делать с рекламой"], ["реклама", "ставка", "открут", "показы", "бюджет", "рк"]):
        return "consult_ads"
    if contains_any_semantic(base, ["мало заказов", "есть клики но нет заказов", "не покупают", "низкая конверсия"], ["конверсия", "заказы", "заказов", "выкуп", "корзина", "клики"]):
        return "consult_conversion"
    if contains_any_semantic(base, ["новый товар", "выхожу на wb", "как запускать", "запуск товара"], ["запуск", "старт", "новый"]):
        return "consult_launch"
    if contains_any_semantic(base, ["как масштабировать", "как расти дальше", "как увеличить продажи"], ["масштаб", "масштабировать", "рост", "расширение"]):
        return "consult_scale"
    if contains_any_semantic(base, ["что делать", "упали продажи", "просели продажи", "нет продаж"], ["почему", "упали", "просели", "падает", "проблема"]):
        return "consult_problem"
    return "consult_general"

def detect_competitor_intent(text: str) -> str:
    base = normalize_for_intent(text)
    if contains_any_semantic(base, ["что режет ctr", "как улучшить ctr", "первое фото"], ["ctr", "кликабельность", "фото"]):
        return "comp_ctr"
    if contains_any_semantic(base, ["что по цене", "какая цена", "ценовой коридор"], ["цена", "дорого", "дешево", "скидка", "демпинг"]):
        return "comp_price"
    if contains_any_semantic(base, ["что по рекламе", "рекламное давление", "что со ставками"], ["реклама", "ставка", "реклам", "продвижение"]):
        return "comp_ads"
    if contains_any_semantic(base, ["стоит ли заходить", "насколько агрессивна ниша", "что за ниша"], ["ниша", "агрессив", "конкуренц", "стратегия"]):
        return "comp_niche"
    return "comp_general"


def audit_card(data: dict) -> str:
    prompt = (
        "Разбери карточку Wildberries как сильный практик.\n\n"
        "Дай сразу готовый ответ в формате:\n🔍 Что видно\n❌ Что мешает продавать\n💡 Что исправить сначала\n📈 Где лежит рост\n🧠 Итог\n\n"
        f"Данные:\nНазвание: {data.get('title', '')}\nБренд: {data.get('brand', '')}\nЦена: {data.get('price', '')}\n"
        f"Описание: {data.get('description', '')}\nХарактеристики:\n{chr(10).join(data.get('characteristics', []))}\n"
        f"Сырой текст:\n{data.get('raw_text', '')[:5000]}"
    )
    return ask_llm(prompt, "Не пиши банальности и не пересказывай входные данные.")


def generate_card_text(user_text: str) -> str:
    web_context = search_web_context(user_text, max_results=5)
    prompt = (
        "Создай сильную карточку товара для Wildberries.\n\n"
        "Верни сразу готовый результат:\n1. 3 варианта названия\n2. Ключевое УТП\n3. 5 преимуществ\n4. Описание карточки\n"
        "5. SEO-ключи\n6. Позиционирование\n7. Что показать на 1–5 фото\n8. Ошибки, которых нельзя допустить\n\n"
        f"Данные пользователя:\n{user_text}\n\nКонтекст из сети:\n{web_context if web_context else 'Нет дополнительного веб-контекста'}"
    )
    return ask_llm(prompt, "Пиши как практик маркетплейсов. Без воды.")


def improve_card_text(text: str) -> str:
    prompt = (
        "Переработай карточку товара так, чтобы она продавала лучше.\n\n"
        "Верни:\n1. Улучшенное название\n2. Улучшенные буллеты\n3. Улучшенное описание\n4. Что было слабо\n5. Что стало сильнее\n\n"
        f"Исходный текст:\n{text}"
    )
    return ask_llm(prompt, "Не переписывай косметически. Усили оффер и выгоды.")


def rewrite_title(text: str) -> str:
    prompt = f"Придумай 10 сильных названий карточки Wildberries.\n\nПосле вариантов коротко выдели 3 лучших и скажи, почему именно они сильнее.\n\nДанные:\n{text}"
    return ask_llm(prompt, "Пиши названия, которые реально работают на CTR и поиск.")


def photo_ideas(text: str) -> str:
    prompt = (
        "Пользователь описал фото или задачу по фото.\n\n"
        "Дай сразу практический ответ:\n1. Что в фото сейчас слабо\n2. Что можно улучшить прямо на этом фото\n3. Как переработать кадр в более продающий\n"
        "4. Какую новую идею можно сделать на базе текущей сцены\n5. Какие подписи или акценты можно вынести на изображение\n\n"
        f"Описание:\n{text}"
    )
    return ask_llm(prompt, "Не давай абстрактных советов. Работай только в контексте описания.")


def boost_ctr(text: str) -> str:
    prompt = (
        "Разбери, что душит CTR карточки Wildberries и как его поднять.\n\n"
        "Верни сразу полезный ответ:\n1. Что режет CTR\n2. Что изменить в названии\n3. Что изменить на 1-м фото\n4. Что изменить в оффере\n5. 3 быстрых действия\n6. Что нельзя делать\n\n"
        f"Данные:\n{text}"
    )
    return ask_llm(prompt, "Ты понимаешь поведение покупателя в выдаче Wildberries.")


def parse_metric_value(patterns: List[str], text: str, percent: bool = False) -> Optional[float]:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1).replace(" ", "").replace(",", ".")
        try:
            value = float(raw)
        except ValueError:
            continue
        return value / 100 if percent else value
    return None


def extract_metrics(text: str) -> dict:
    source = text.lower()
    metrics = {
        "impressions": parse_metric_value([r"(?:показы|показов|impressions?)\D{0,12}(\d+(?:[.,]\d+)?)"], source),
        "clicks": parse_metric_value([r"(?:клики|кликов|clicks?)\D{0,12}(\d+(?:[.,]\d+)?)"], source),
        "ctr": parse_metric_value([r"(?:ctr|цтр)\D{0,12}(\d+(?:[.,]\d+)?)\s*%?", r"(?:кликабельность)\D{0,12}(\d+(?:[.,]\d+)?)\s*%?"], source, percent=True),
        "cart_adds": parse_metric_value([r"(?:в корзину|добавлен[аоы]? в корзину|корзин[ауы]?)\D{0,12}(\d+(?:[.,]\d+)?)"], source),
        "orders": parse_metric_value([r"(?:заказы|заказов|orders?)\D{0,12}(\d+(?:[.,]\d+)?)"], source),
        "price": parse_metric_value([r"(?:цена|price)\D{0,12}(\d+(?:[.,]\d+)?)"], source),
        "budget": parse_metric_value([r"(?:бюджет|расход|спен[дт]|затраты)\D{0,12}(\d+(?:[.,]\d+)?)"], source),
        "cpc": parse_metric_value([r"(?:cpc|цпц|цена клика)\D{0,12}(\d+(?:[.,]\d+)?)"], source),
        "cpa": parse_metric_value([r"(?:cpa|цпа|цена заказа)\D{0,12}(\d+(?:[.,]\d+)?)"], source),
        "conversion": parse_metric_value([r"(?:конверсия|conversion)\D{0,12}(\d+(?:[.,]\d+)?)\s*%?"], source, percent=True),
    }

    if metrics["ctr"] is None and metrics["impressions"] and metrics["clicks"] and metrics["impressions"] > 0:
        metrics["ctr"] = metrics["clicks"] / metrics["impressions"]
    if metrics["conversion"] is None and metrics["clicks"] and metrics["orders"] and metrics["clicks"] > 0:
        metrics["conversion"] = metrics["orders"] / metrics["clicks"]
    if metrics["cpc"] is None and metrics["budget"] and metrics["clicks"] and metrics["clicks"] > 0:
        metrics["cpc"] = metrics["budget"] / metrics["clicks"]
    if metrics["cpa"] is None and metrics["budget"] and metrics["orders"] and metrics["orders"] > 0:
        metrics["cpa"] = metrics["budget"] / metrics["orders"]
    return metrics


def format_metrics_summary(metrics: dict) -> str:
    rows = []
    labels = {
        "impressions": "Показы",
        "clicks": "Клики",
        "ctr": "CTR",
        "cart_adds": "В корзину",
        "orders": "Заказы",
        "price": "Цена",
        "budget": "Бюджет",
        "cpc": "CPC",
        "cpa": "CPA",
        "conversion": "Конверсия",
    }
    for key, label in labels.items():
        value = metrics.get(key)
        if value is None:
            continue
        if key in {"ctr", "conversion"}:
            rows.append(f"• {label}: {value * 100:.2f}%")
        elif key in {"price", "budget", "cpc", "cpa"}:
            rows.append(f"• {label}: {value:.2f}")
        else:
            rows.append(f"• {label}: {value:.0f}")
    return "\n".join(rows) if rows else "Нет распознанных метрик"


def parse_project_context_input(text: str) -> dict:
    context = {"profile_name": "", "product_name": "", "niche": "", "audience": "", "segment": "", "price": "", "notes": ""}
    key_map = {
        "профиль": "profile_name",
        "имя": "profile_name",
        "проект": "profile_name",
        "товар": "product_name",
        "продукт": "product_name",
        "название": "product_name",
        "ниша": "niche",
        "категория": "niche",
        "аудитория": "audience",
        "целевая аудитория": "audience",
        "сегмент": "segment",
        "цена": "price",
        "прайс": "price",
        "заметки": "notes",
        "комментарий": "notes",
        "контекст": "notes",
    }
    lines = [clean_text(line) for line in text.splitlines() if clean_text(line)]
    for line in lines:
        if ":" not in line:
            continue
        left, right = line.split(":", 1)
        field = key_map.get(normalize_for_intent(left))
        if field and right.strip():
            context[field] = right.strip()
    if not any(value for key, value in context.items() if key != "profile_name"):
        context["notes"] = clean_text(text)
    return context


def format_project_context(context: Optional[dict]) -> str:
    if not context:
        return "Контекст пока не сохранен."
    lines = []
    profile_name = clean_text(str(context.get("profile_name", "")))
    if profile_name:
        lines.append(f"• Профиль: {profile_name}")
    labels = {
        "product_name": "Товар",
        "niche": "Ниша",
        "audience": "Аудитория",
        "segment": "Сегмент",
        "price": "Цена",
        "notes": "Заметки",
    }
    for key, label in labels.items():
        value = clean_text(str(context.get(key, "")))
        if value:
            lines.append(f"• {label}: {value}")
    if context.get("updated_at"):
        lines.append(f"• Обновлено: {str(context['updated_at']).replace('T', ' ').replace('Z', '')}")
    return "\n".join(lines) if lines else "Контекст пока не сохранен."


def enrich_with_project_context(chat_id: int, text: str) -> str:
    context = get_project_context(chat_id)
    if not context:
        return text
    context_text = format_project_context(context)
    return f"{text}\n\nКонтекст проекта:\n{context_text}"


def get_project_context_prompt(chat_id: int) -> str:
    context = get_project_context(chat_id)
    return format_project_context(context) if context else ""


def sync_active_project_context(chat_id: int):
    active = get_project_context(chat_id)
    conn = db_connect()
    cur = conn.cursor()
    if not active:
        cur.execute("DELETE FROM project_context WHERE chat_id = ?", (chat_id,))
    else:
        cur.execute(
            "INSERT INTO project_context (chat_id, product_name, niche, audience, segment, price, notes, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(chat_id) DO UPDATE SET "
            "product_name = excluded.product_name, niche = excluded.niche, audience = excluded.audience, "
            "segment = excluded.segment, price = excluded.price, notes = excluded.notes, updated_at = excluded.updated_at",
            (
                chat_id,
                active.get("product_name", ""),
                active.get("niche", ""),
                active.get("audience", ""),
                active.get("segment", ""),
                active.get("price", ""),
                active.get("notes", ""),
                active.get("updated_at", now_utc()),
            ),
        )
    conn.commit()
    conn.close()


def format_project_profiles_list(chat_id: int) -> str:
    profiles = list_project_profiles(chat_id)
    if not profiles:
        return "Профили пока не сохранены."
    active = get_active_project_profile(chat_id)
    rows = ["🧠 Профили контекста:\n"]
    for idx, profile in enumerate(profiles, 1):
        marker = " [активный]" if profile["profile_name"] == active else ""
        subtitle = clean_text(profile.get("product_name") or profile.get("niche") or profile.get("notes") or "")
        rows.append(f"{idx}. {profile['profile_name']}{marker}")
        if subtitle:
            rows.append(f"   {short_text(subtitle, 90)}")
    return "\n".join(rows)


def handle_context_memory(chat_id: int, text: str) -> str:
    normalized = normalize_for_intent(text)
    if normalized in {"список", "список профилей", "профили", "показать профили"}:
        return format_project_profiles_list(chat_id)
    if normalized in {"показать", "что сохранено", "посмотреть", "покажи контекст"}:
        return format_project_context(get_project_context(chat_id))
    if normalized in {"очистить", "сброс", "сбросить", "удалить", "удали контекст"}:
        clear_project_context(chat_id)
        return "Контекст очищен."
    if normalized.startswith("включи ") or normalized.startswith("выбери ") or normalized.startswith("переключи "):
        profile_name = clean_text(text.split(" ", 1)[1] if " " in text else "")
        profile = get_project_profile(chat_id, profile_name)
        if not profile:
            return "Такой профиль не найден. Напиши `список`, чтобы увидеть доступные профили."
        set_active_project_profile(chat_id, profile_name)
        sync_active_project_context(chat_id)
        return "Активный профиль переключен.\n\n" + format_project_context(get_project_context(chat_id))
    if normalized.startswith("удали "):
        profile_name = clean_text(text.split(" ", 1)[1] if " " in text else "")
        if not profile_name:
            return "Напиши `удали имя_профиля`."
        deleted = delete_project_profile(chat_id, profile_name)
        if not deleted:
            return "Такой профиль не найден."
        sync_active_project_context(chat_id)
        return "Профиль удален.\n\n" + format_project_profiles_list(chat_id)
    context = parse_project_context_input(text)
    save_project_context(chat_id, context)
    sync_active_project_context(chat_id)
    return "Контекст сохранен.\n\n" + format_project_context(get_project_context(chat_id))


def analyze_numbers_input(text: str, project_context_text: str = "") -> str:
    metrics = extract_metrics(text)
    filled = sum(value is not None for value in metrics.values())
    if filled < 3:
        return (
            "Пока цифр маловато для нормального разбора.\n\n"
            "Пришли хотя бы 3-4 метрики, лучше так:\n"
            "• показы\n• клики\n• CTR\n• в корзину\n• заказы\n• цена\n• бюджет"
        )

    prompt = f"""
Разбери цифры по карточке или рекламе на Wildberries.

Данные пользователя:
{text}

Нормализованные метрики:
{format_metrics_summary(metrics)}

Контекст проекта:
{project_context_text or "Нет сохраненного контекста"}

Верни:
1. Где узкое место в воронке
2. Что вероятнее всего режет результат
3. Что проверить в первую очередь
4. Какие 3 действия сделать прямо сейчас
5. Что не трогать, чтобы не ухудшить ситуацию
""".strip()
    return ask_llm(prompt, "Ты очень сильный аналитик WB. Не пересказывай цифры, а ставь диагноз и давай приоритет действий.")


def analyze_crisis_input(text: str) -> str:
    normalized = normalize_for_intent(text)
    if len(normalized) < 25:
        return (
            "Опиши ситуацию чуть подробнее.\n\n"
            "Минимум нужно понять:\n"
            "• что просело\n• когда началось\n• что менял\n• есть ли реклама\n• что с ценой, отзывами и остатками"
        )

    prompt = f"""
Пользователь описывает просадку или кризис на Wildberries.

Ситуация:
{text}

Верни антикризисный разбор:
1. Что вероятнее всего произошло
2. Какие 3 причины наиболее вероятны
3. Что проверить за ближайшие 30 минут
4. Что сделать за ближайшие 24 часа
5. Что не нужно делать в панике
6. По каким сигналам понять, что ситуация выправляется
""".strip()
    return ask_llm(prompt, "Ты антикризисный консультант по WB. Дай четкий план без воды и без общих фраз.")


def analyze_reviews_input(text: str) -> str:
    lines = [clean_text(line) for line in text.splitlines() if clean_text(line)]
    review_like_count = len(lines) if len(lines) > 1 else text.count("•") + text.count("- ")
    if len(clean_text(text)) < 80 or review_like_count < 2:
        return (
            "Для разбора отзывов пришли побольше фактуры.\n\n"
            "Лучше вставить:\n"
            "• 3-10 отзывов\n• вопросы покупателей\n• жалобы или возражения"
        )

    prompt = f"""
Разбери отзывы и вопросы покупателей по товару на Wildberries.

Текст:
{text}

Верни:
1. Главные боли и ожидания покупателей
2. Какие возражения повторяются
3. Что нужно добавить или переписать в карточке
4. Что вынести в первое фото или инфографику
5. Что доработать в товаре или комплектации
6. Какие формулировки использовать в описании и буллетах
""".strip()
    return ask_llm(prompt, "Ты умеешь извлекать потребительские боли из отзывов и превращать их в улучшения карточки.")


def consult_wb_router(question: str, project_context_text: str = "") -> str:
    chat_reply = build_consult_chat_reply(question)
    if chat_reply:
        return chat_reply

    service_q = detect_service_question(question)
    if not is_wb_related_text(question) and service_q is None:
        return "Это не похоже на вопрос по Wildberries. Если хочешь просто поболтать, могу ответить коротко. Если нужен разбор по WB, опиши задачу или проблему."

    intent = detect_consult_intent(question)
    if intent == "consult_capabilities":
        return service_capabilities_text()
    if intent == "consult_how_to_use":
        return service_how_to_use_text()
    if intent == "consult_start":
        return service_start_text()

    if intent == "consult_general":
        prompt = f"""
Разбери запрос пользователя по Wildberries без шаблонности.

Запрос:
{question}

Контекст проекта:
{project_context_text or "Нет сохраненного контекста"}

Что нужно сделать:
1. Сначала коротко покажи, как ты понял суть вопроса пользователя в контексте WB.
2. Потом дай прямой ответ по делу, даже если запрос нестандартный.
3. Если вопрос слишком широкий или туманный, не уходи в воду: сузь его до самой вероятной практической задачи.
4. Если данных мало, коротко скажи, чего не хватает, но все равно дай рабочую гипотезу и следующий шаг.
5. Не превращай ответ в скрипт ради скрипта.

Формат ответа:
- суть проблемы
- что вероятнее всего происходит
- что делать дальше
- что проверить, если ответ нужно уточнить
""".strip()
        return ask_llm(
            prompt,
            "Ты сильный консультант по Wildberries. Умеешь работать с нестандартными, расплывчатыми и неидеально сформулированными запросами без шаблонной ахинеи.",
        )

    prompts = {
        "consult_strategy": "1. Насколько ниша опасна\n2. Куда лучше не лезть\n3. В какой сегмент заходить\n4. Какой оффер делать\n5. Какой должна быть карточка\n6. Какой ценовой вход нужен\n7. Как запускать рекламу\n8. План действий на 7 дней\n9. Главные ошибки",
        "consult_price": "1. Что вероятно не так с ценой\n2. Как понять, что цена душит продажи\n3. Когда нельзя демпинговать\n4. Как тестировать цену\n5. Что делать прямо сейчас",
        "consult_ads": "1. Что вероятно происходит\n2. Где сливается бюджет\n3. Что проверить в ставках и ключах\n4. Как быстро стабилизировать рекламу\n5. Какие ошибки нельзя допускать",
        "consult_conversion": "1. Что режет конверсию\n2. Где вероятнее всего проблема\n3. Что проверить сначала\n4. Что делать прямо сейчас\n5. Самый вероятный корень проблемы",
        "consult_launch": "1. Что подготовить до запуска\n2. Какая карточка нужна на старте\n3. Какие ключи нужны\n4. Какой ценовой вход разумен\n5. Как запускать первые продажи\n6. Чего нельзя делать в первые 7 дней",
        "consult_scale": "1. Что ограничивает рост\n2. Где искать рычаг роста\n3. Как масштабировать без слива экономики\n4. Что смотреть в рекламе и карточке\n5. План следующих действий",
        "consult_problem": "1. Что вероятно происходит\n2. Главные причины\n3. Что проверить в цифрах\n4. Что делать прямо сейчас\n5. Каких ошибок избегать",
    }

    if intent in prompts:
        return ask_llm(
            "Запрос:\n" + question + "\n\nКонтекст проекта:\n" + (project_context_text or "Нет сохраненного контекста") + "\n\nВерни:\n" + prompts[intent],
            "Ты очень сильный консультант по Wildberries. Пиши без воды.",
        )

    return ask_llm(
        "Дай прямой полезный ответ по Wildberries.\n\nЗапрос:\n"
        + question
        + "\n\nКонтекст проекта:\n"
        + (project_context_text or "Нет сохраненного контекста")
        + "\n\nСразу ответь по делу:\n- что делать\n- на что смотреть\n- какой следующий шаг",
        "Ты очень сильный консультант по Wildberries. Пиши без воды.",
    )

def generate_keywords(input_text: str) -> str:
    resolved = resolve_wb_input(input_text)
    raw = resolved["query"]
    context = []
    if resolved.get("title"):
        context.append(resolved["title"])
    if resolved.get("url"):
        context.append(resolved["url"])
    context.extend(get_search_page_snippets(raw, max_pages=2))
    context_text = "\n".join(f"- {x}" for x in context[:15]) if context else "Нет дополнительных данных"
    prompt = f"Подбери ключи для Wildberries.\n\nВерни:\n1. 5 самых сильных базовых ключей\n2. 5 более длинных ключей\n3. Какие 3 ключа тестировать первыми\n\nДанные:\n{input_text}\n\nНормализованный запрос для поиска:\n{raw}\n\nДополнительный контекст:\n{context_text}"
    return ask_llm(prompt, "Ты собираешь ключи именно под поиск на Wildberries.")


def analyze_competitor_pressure(keyword: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.wildberries.ru/", "Accept": "application/json, text/plain, */*"}
    resolved = resolve_wb_input(keyword)
    search_query = resolved["query"]
    products = wb_search_v18(search_query, page=1)
    for url in wb_search_urls(search_query, 1):
        if products:
            break
        data = wb_request(url, headers=headers, expect_json=True)
        products = extract_products_from_search_json(data)
        if products:
            break
    if not products:
        return ask_llm(f"Разбери нишу Wildberries по запросу: {search_query}\n\nВерни:\n1. Насколько ниша агрессивна\n2. Что обычно мешает зайти в нее\n3. Что делать по карточке\n4. Что делать по цене\n5. Что делать по рекламе", "Отвечай как практик Wildberries, коротко и по делу.")
    sample = products[:20]
    prices, sale_prices, ratings, feedback_counts = [], [], [], []
    with_discount = 0
    ads_count = 0
    for p in sample:
        price_u = p.get("priceU") or 0
        sale_u = p.get("salePriceU") or 0
        if not price_u:
            price_u = p.get("sizes", [{}])[0].get("price", {}).get("product") or p.get("sizes", [{}])[0].get("price", {}).get("basic") or 0
        if not sale_u:
            sale_u = p.get("sizes", [{}])[0].get("price", {}).get("total") or p.get("sizes", [{}])[0].get("price", {}).get("basic") or 0
        if price_u:
            prices.append(price_u / 100)
        if sale_u:
            sale_prices.append(sale_u / 100)
        if p.get("reviewRating"):
            ratings.append(p["reviewRating"])
        if p.get("feedbacks"):
            feedback_counts.append(p["feedbacks"])
        if price_u and sale_u and sale_u < price_u:
            with_discount += 1
        if is_ad_product(p):
            ads_count += 1
    if not prices:
        return "Не удалось собрать достаточно данных по конкурентам."
    avg_price = sum(prices) / len(prices)
    min_price = min(prices)
    max_price = max(prices)
    avg_sale = sum(sale_prices) / len(sale_prices) if sale_prices else avg_price
    avg_rating = sum(ratings) / len(ratings) if ratings else 0
    avg_feedbacks = sum(feedback_counts) / len(feedback_counts) if feedback_counts else 0
    discount_share = round((with_discount / len(sample)) * 100)
    ads_share = round((ads_count / len(sample)) * 100)
    pressure_score = 0
    reasons = []
    if ads_share >= 40:
        pressure_score += 3
        reasons.append("в выдаче много рекламного давления")
    elif ads_share >= 20:
        pressure_score += 2
        reasons.append("заметная доля рекламных карточек в топе")
    if discount_share >= 70:
        pressure_score += 3
        reasons.append("в выдаче много товаров со скидками")
    elif discount_share >= 40:
        pressure_score += 2
        reasons.append("заметная доля конкурентов использует скидки")
    if avg_rating >= 4.7:
        pressure_score += 2
        reasons.append("у конкурентов высокий средний рейтинг")
    elif avg_rating >= 4.5:
        pressure_score += 1
        reasons.append("рейтинг конкурентов в целом сильный")
    if avg_feedbacks >= 1000:
        pressure_score += 3
        reasons.append("в топе много карточек с большим числом отзывов")
    elif avg_feedbacks >= 300:
        pressure_score += 2
        reasons.append("в топе много карточек с заметной социальной доказательностью")
    if max_price - min_price <= avg_price * 0.2:
        pressure_score += 1
        reasons.append("цены в выдаче плотные, тяжело выделяться одной только ценой")
    level = "очень высокое" if pressure_score >= 8 else "среднее/высокое" if pressure_score >= 5 else "умеренное"
    prompt = (
        f'Разбери конкурентную среду Wildberries по ключу "{search_query}".\n\nДанные:\nСредняя цена: {avg_price:.0f}\n'
        f"Средняя цена со скидкой: {avg_sale:.0f}\nМин цена: {min_price:.0f}\nМакс цена: {max_price:.0f}\n"
        f"Средний рейтинг: {avg_rating:.2f}\nСреднее число отзывов: {avg_feedbacks:.0f}\nДоля товаров со скидками: {discount_share}%\n"
        f"Доля рекламных карточек в топе: {ads_share}%\nОценка давления конкурентов: {level}\nПричины:\n- {'; '.join(reasons) if reasons else 'данных мало'}\n\n"
        "Верни готовый практический вывод:\n1. Что это говорит о нише\n2. Насколько агрессивна выдача\n3. Что делать по цене\n4. Что делать по карточке\n5. Что делать по рекламе\n6. Что сильнее всего влияет на CTR"
    )
    return ask_llm(prompt, "Отвечай как практик Wildberries, коротко и по делу.")


def analyze_competitor_router(text: str) -> str:
    intent = detect_competitor_intent(text)
    snippets = get_search_page_snippets(text, max_pages=2)
    snippets_text = "\n".join(f"- {x}" for x in snippets[:20]) if snippets else "Нет данных по выдаче"
    if intent == "comp_ctr":
        return ask_llm(f"Разбери конкурентную выдачу Wildberries с фокусом на CTR.\n\nЗапрос:\n{text}\n\nСниппеты выдачи:\n{snippets_text}\n\nВерни:\n1. Что сильнее всего влияет на CTR\n2. Какие карточки вероятно забирают клик\n3. Что нужно сделать в первом фото\n4. Что нужно сделать в названии\n5. Какие ошибки убьют CTR", "Ты эксперт по CTR и визуальной конкуренции в выдаче Wildberries.")
    if intent == "comp_price":
        return ask_llm(f"Разбери конкурентную среду Wildberries с фокусом на цену.\n\nЗапрос:\n{text}\n\nСниппеты выдачи:\n{snippets_text}\n\nВерни:\n1. Как выглядит ценовой коридор\n2. Где опасно демпинговать\n3. Какой вход по цене разумен\n4. Когда цена режет продажи\n5. Что делать по скидкам", "Ты эксперт по ценовой стратегии на Wildberries.")
    if intent == "comp_ads":
        return ask_llm(f"Разбери конкурентную среду Wildberries с фокусом на рекламу.\n\nЗапрос:\n{text}\n\nСниппеты выдачи:\n{snippets_text}\n\nВерни:\n1. Насколько сильное рекламное давление\n2. Что это значит для входа в нишу\n3. Когда реклама будет сливать деньги\n4. Как запускать рекламу умнее\n5. С чего начать", "Ты эксперт по рекламной конкуренции на Wildberries.")
    if intent == "comp_niche":
        return ask_llm(f"Разбери нишу Wildberries как стратег по входу.\n\nЗапрос:\n{text}\n\nСниппеты выдачи:\n{snippets_text}\n\nВерни:\n1. Насколько ниша опасна\n2. Куда не стоит заходить\n3. В каком сегменте еще можно выстрелить\n4. Какая карточка нужна\n5. Какой оффер нужен\n6. Что делать на старте", "Ты эксперт по стратегии входа в нишу на Wildberries.")
    return analyze_competitor_pressure(text)


def build_history_text(chat_id: int) -> str:
    rows = get_last_history(chat_id, limit=5)
    if not rows:
        return "История пока пустая."
    text = "📜 Последние запросы:\n\n"
    for i, row in enumerate(rows, 1):
        text += (
            f"{i}. {row['mode']}\n"
            f"Вход: {short_text(row['input'], 100)}\n"
            f"Ответ: {short_text(row['output'], 140)}\n"
            f"Когда: {row['created_at'].replace('T', ' ').replace('Z', '')}\n\n"
        )
    return text.strip()


def build_analytics_text(chat_id: int) -> str:
    used_today = get_today_usage_count(chat_id)
    total_history = get_history_count(chat_id)
    stats = get_feature_stats(chat_id)
    last_active = get_last_active_at(chat_id)
    profiles = list_project_profiles(chat_id)
    active_profile = get_active_project_profile(chat_id)
    text = "📈 Аналитика по использованию\n\n"
    text += f"Использовано сегодня: {used_today}/{FREE_DAILY_LIMIT}\n"
    text += f"Всего сохраненных ответов: {total_history}\n"
    text += f"Профили контекста: {len(profiles)}\n"
    text += f"Активный профиль: {active_profile or 'нет'}\n"
    text += f"Последняя активность: {last_active.replace('T', ' ').replace('Z', '') if last_active else 'нет данных'}\n\n"
    if stats:
        text += "Топ сценариев:\n"
        for feature, count in stats[:6]:
            text += f"• {feature}: {count}\n"
    return text.strip()


def reject_weak_input(chat_id: int, mode: str, text: str) -> bool:
    if mode not in {"audit", "generate", "improve", "ctr", "photo", "numbers", "crisis", "reviews"}:
        return False
    if is_short_question(text):
        send(chat_id, "Так не сработает.\n\nЗдесь нужны данные по товару, а не короткий вопрос.\nПришли нормальное описание, текст карточки или контекст.", root_menu())
        return True
    return False


def maybe_send_photo_notice(chat_id: int):
    if chat_id not in photo_notice_sent:
        send(chat_id, photo_soon_notice())
        photo_notice_sent.add(chat_id)


def reply_menu_for_mode(mode: str):
    if mode in {"consult", "context_memory", "numbers", "crisis", "reviews", "competitor_pressure", "raw_search"}:
        return menu_analytics()
    if mode == "feedback":
        return menu_system()
    return root_menu()


def run_feature(chat_id: int, mode: str, message: str):
    allowed, _ = can_use_feature(chat_id)
    if not allowed:
        send(chat_id, f"Дневной лимит исчерпан.\n\nСегодня использовано: {FREE_DAILY_LIMIT}/{FREE_DAILY_LIMIT} запросов.\nПопробуй завтра.", root_menu())
        return
    if reject_weak_input(chat_id, mode, message):
        return
    result = None
    if mode == "audit":
        if extract_wb_nm_id(message):
            send(chat_id, "⚡ Собираю карточку...")
            result = analyze_product_reference(message)
            log_usage(chat_id, mode)
            save_last_interaction(chat_id, mode, message, result)
            save_history(chat_id, mode, message, result)
            send(chat_id, result, root_menu())
            return
        if needs_more_product_data(message):
            send(chat_id, "Для разбора карточки пришли название, описание, характеристики и цену одним сообщением.", root_menu())
            return
        parsed = parse_manual_input(message)
        if not has_card_data(parsed):
            send(chat_id, "Данных все еще маловато. Добавь нормальное описание, 3–5 характеристик и цену.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        result = audit_card(parsed)
    elif mode == "generate":
        if needs_more_product_data(message):
            send(chat_id, "Чтобы сделать сильную генерацию, мне нужно больше вводных о товаре.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        result = generate_card_text(enrich_with_project_context(chat_id, message))
    elif mode == "improve":
        if needs_more_product_data(message):
            send(chat_id, "Чтобы улучшить карточку, пришли ее текст, а не короткий вопрос.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        result = improve_card_text(enrich_with_project_context(chat_id, message))
    elif mode == "title":
        if len(clean_text(message)) < 8:
            send(chat_id, "Пришли текущее название или короткое описание товара.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        result = rewrite_title(enrich_with_project_context(chat_id, message))
    elif mode == "photo":
        if len(clean_text(message)) < 20:
            send(chat_id, "Опиши фото чуть подробнее: что на нем, что не нравится и что хочешь улучшить.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        result = photo_ideas(enrich_with_project_context(chat_id, message))
    elif mode == "ctr":
        if needs_more_product_data(message):
            send(chat_id, "Для разбора CTR пришли название товара, описание/текст карточки, цену и по возможности что стоит на первом фото.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        result = boost_ctr(enrich_with_project_context(chat_id, message))
    elif mode == "keywords":
        if len(clean_text(message)) < 3:
            send(chat_id, "Пришли артикул, название товара или короткое описание.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        result = generate_keywords(message)
    elif mode == "product_lookup":
        if len(clean_text(message)) < 3:
            send(chat_id, "Пришли ссылку WB, артикул или название товара.", root_menu())
            return
        send(chat_id, "⚡ Собираю карточный контекст...")
        result = analyze_product_reference(message)
    elif mode == "consult":
        if len(clean_text(message)) < 2:
            send(chat_id, "Сформулируй запрос чуть подробнее.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        result = consult_wb_router(message, get_project_context_prompt(chat_id))
    elif mode == "numbers":
        if len(clean_text(message)) < 8:
            send(chat_id, hint_text("numbers"), menu_analytics())
            return
        send(chat_id, "⚡ Разбираю цифры...")
        result = analyze_numbers_input(message, get_project_context_prompt(chat_id))
    elif mode == "crisis":
        if len(clean_text(message)) < 8:
            send(chat_id, hint_text("crisis"), menu_analytics())
            return
        send(chat_id, "⚡ Собираю антикризисный разбор...")
        result = analyze_crisis_input(enrich_with_project_context(chat_id, message))
    elif mode == "reviews":
        if len(clean_text(message)) < 8:
            send(chat_id, hint_text("reviews"), menu_analytics())
            return
        send(chat_id, "⚡ Разбираю отзывы...")
        result = analyze_reviews_input(enrich_with_project_context(chat_id, message))
    elif mode == "context_memory":
        result = handle_context_memory(chat_id, message)
    elif mode == "competitor_pressure":
        if len(clean_text(message)) < 3:
            send(chat_id, "Пришли поисковый запрос или задачу по конкурентам.", root_menu())
            return
        send(chat_id, "⚡ Обрабатываю...")
        competitor_input = build_competitor_query(message)
        result = analyze_competitor_router(competitor_input)
    elif mode == "raw_search":
        if len(clean_text(message)) < 3:
            send(chat_id, "Пришли поисковый запрос, артикул или ссылку WB.", root_menu())
            return
        send(chat_id, "⚡ Собираю выдачу...")
        result = get_raw_search_dump(message)
    elif mode == "feedback":
        save_feedback(chat_id, message)
        if ADMIN_ID is not None:
            send(ADMIN_ID, f"💬 Фидбек от пользователя\n\nChat ID: {chat_id}\nСообщение:\n{message}")
        send(chat_id, "Принял.\nСпасибо за обратную связь.", root_menu())
        user_mode[chat_id] = None
        return
    else:
        send(chat_id, "Не понял режим. Нажми /start", root_menu())
        return
    log_usage(chat_id, mode)
    save_last_interaction(chat_id, mode, message, result)
    save_history(chat_id, mode, message, result)
    send(chat_id, result, reply_menu_for_mode(mode))


def show_limits(chat_id: int):
    used = get_today_usage_count(chat_id)
    send(chat_id, f"Твои лимиты:\n\nИспользовано сегодня: {used}/{FREE_DAILY_LIMIT}\nОсталось сегодня: {max(0, FREE_DAILY_LIMIT - used)}", root_menu())


def handle_message(message_obj):
    chat = message_obj.get("chat", {})
    chat_id = chat.get("id")
    if not chat_id:
        return
    username = message_obj.get("from", {}).get("username", "")
    first_name = message_obj.get("from", {}).get("first_name", "")
    ensure_user(chat_id, username, first_name)
    if "photo" in message_obj:
        maybe_send_photo_notice(chat_id)
        user_mode[chat_id] = "photo"
        send(chat_id, hint_text("photo"), root_menu())
        return
    text = clean_text(message_obj.get("text", ""))
    if not text:
        send(chat_id, "Я понимаю только текст.", root_menu())
        return
    mode = user_mode.get(chat_id)
    if text in ["/start", "/menu"]:
        user_mode[chat_id] = None
        send(chat_id, start_text(), root_menu())
        if chat_id not in startup_notice_sent:
            send(chat_id, photo_soon_notice())
            startup_notice_sent.add(chat_id)
        return
    if text == "⬅️ Назад":
        user_mode[chat_id] = None
        send(chat_id, start_text(), root_menu())
        return
    if text == "🧩 Карточка и фото":
        user_mode[chat_id] = None
        send(chat_id, "Выбери действие 👇", menu_card())
        return
    if text == "📊 Аналитика":
        user_mode[chat_id] = None
        send(chat_id, "Выбери действие 👇", menu_analytics())
        return
    if text == "⚙️ Лимиты и связь":
        user_mode[chat_id] = None
        send(chat_id, "Выбери действие 👇", menu_system())
        return
    if text == "🔍 Разбор карточки":
        user_mode[chat_id] = "audit"
        send(chat_id, hint_text("audit"), menu_card())
        return
    if text == "✍️ Генерация карточки":
        user_mode[chat_id] = "generate"
        send(chat_id, hint_text("generate"), menu_card())
        return
    if text == "🛠 Улучшить карточку":
        user_mode[chat_id] = "improve"
        send(chat_id, hint_text("improve"), menu_card())
        return
    if text == "🏷 Переписать название":
        user_mode[chat_id] = "title"
        send(chat_id, hint_text("title"), menu_card())
        return
    if text == "📸 Фото":
        user_mode[chat_id] = "photo"
        maybe_send_photo_notice(chat_id)
        send(chat_id, hint_text("photo"), menu_card())
        return
    if text == "📈 Поднять CTR":
        user_mode[chat_id] = "ctr"
        send(chat_id, hint_text("ctr"), menu_card())
        return
    if text == "🔑 Подобрать ключи":
        user_mode[chat_id] = "keywords"
        send(chat_id, hint_text("keywords"), menu_card())
        return
    if text == "🔗 По ссылке/артикулу" or text == "/wbitem":
        user_mode[chat_id] = "product_lookup"
        send(chat_id, hint_text("product_lookup"), menu_card())
        return
    if text == "🎯 WB-консультант":
        user_mode[chat_id] = "consult"
        send(chat_id, hint_text("consult"), menu_analytics())
        return
    if text == "🧠 Контекст товара":
        user_mode[chat_id] = "context_memory"
        send(chat_id, hint_text("context_memory"), menu_analytics())
        return
    if text == "🧮 Разбор по цифрам":
        user_mode[chat_id] = "numbers"
        send(chat_id, hint_text("numbers"), menu_analytics())
        return
    if text == "🚨 Продажи упали":
        user_mode[chat_id] = "crisis"
        send(chat_id, hint_text("crisis"), menu_analytics())
        return
    if text == "🗣 Разбор отзывов":
        user_mode[chat_id] = "reviews"
        send(chat_id, hint_text("reviews"), menu_analytics())
        return
    if text == "📣 Анализ конкурентов":
        user_mode[chat_id] = "competitor_pressure"
        send(chat_id, hint_text("competitor_pressure"), menu_analytics())
        return
    if text == "🧪 Сырая выдача" or text == "/rawwb":
        user_mode[chat_id] = "raw_search"
        send(chat_id, hint_text("raw_search"), menu_analytics())
        return
    if text == "📜 История":
        send(chat_id, build_history_text(chat_id), menu_analytics())
        return
    if text == "📈 Аналитика":
        send(chat_id, build_analytics_text(chat_id), menu_analytics())
        return
    if text == "📊 Лимиты":
        show_limits(chat_id)
        return
    if text == "💬 Обратная связь":
        user_mode[chat_id] = "feedback"
        send(chat_id, hint_text("feedback"), menu_system())
        return
    if mode in {"audit", "generate", "improve", "title", "photo", "ctr", "keywords", "product_lookup", "consult", "context_memory", "numbers", "crisis", "reviews", "competitor_pressure", "raw_search", "feedback"}:
        run_feature(chat_id, mode, text)
        return
    service_q = detect_service_question(text)
    if service_q == "capabilities":
        send(chat_id, service_capabilities_text(), root_menu())
        return
    if service_q == "how_to_use":
        send(chat_id, service_how_to_use_text(), root_menu())
        return
    if service_q == "start":
        send(chat_id, service_start_text(), root_menu())
        return
    if extract_wb_nm_id(text):
        send(
            chat_id,
            "Ссылки и артикулы WB сейчас работают нестабильно из-за ограничений WB.\n\n"
            "Лучше пришли:\n"
            "• название товара\n"
            "• описание карточки\n"
            "• или описание товара своими словами.",
            root_menu(),
        )
        return
    send(chat_id, "Нажми /start, чтобы открыть меню.", root_menu())


def get_last_update_id() -> Optional[int]:
    raw = get_state("last_update_id")
    return int(raw) if raw and raw.isdigit() else None


def set_last_update_id(update_id: int):
    set_state("last_update_id", str(update_id))


def validate_config():
    missing = []
    if not TOKEN:
        missing.append("TELEGRAM_BOT_TOKEN")
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if missing:
        raise RuntimeError(f"Не заданы переменные окружения: {', '.join(missing)}")


def main():
    validate_config()
    init_db()
    last_update_id = get_last_update_id()
    print("BOT STARTED")
    while True:
        try:
            params = {"timeout": 25}
            if last_update_id is not None:
                params["offset"] = last_update_id + 1
            response = get_json(f"https://api.telegram.org/bot{TOKEN}/getUpdates", params=params, timeout=35)
            if not response or not response.get("ok"):
                log_error("telegram_getUpdates", str(response))
                time.sleep(2)
                continue
            for upd in response.get("result", []):
                update_id = upd.get("update_id")
                try:
                    if "message" in upd:
                        handle_message(upd["message"])
                except Exception as exc:
                    log_error("handle_update", f"update_id={update_id} | {exc}")
                if update_id is not None:
                    last_update_id = update_id
                    set_last_update_id(update_id)
        except Exception as exc:
            log_error("main_loop", str(exc))
            time.sleep(2)
        time.sleep(1)


if __name__ == "__main__":
    main()

