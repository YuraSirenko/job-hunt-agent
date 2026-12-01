import json
import re
from datetime import date
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data" / "users"


def user_id(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name.strip().lower()).strip("_")


def _path(uid: str) -> Path:
    return DATA_DIR / f"{uid}.json"


def load(uid: str) -> dict:
    if _path(uid).exists():
        return json.loads(_path(uid).read_text(encoding="utf-8"))
    return {
        "name": uid,
        "created": date.today().isoformat(),
        "profile": {"summary": "", "skills": [], "preferences": ""},
        "jobs": [],
        "notes": [],
    }


def save(uid: str, user: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _path(uid).write_text(json.dumps(user, ensure_ascii=False, indent=1), encoding="utf-8")
