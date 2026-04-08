"""Local watch history — read/write data/history.json."""
import json
from datetime import datetime, timezone
from pathlib import Path

HISTORY_FILE = Path("data/history.json")


def log_video(video_id: str, title: str, channel: str) -> None:
    """Append a video entry to the local history file."""
    HISTORY_FILE.parent.mkdir(exist_ok=True)
    history = _load_raw()
    history.append({
        "videoId": video_id,
        "title": title,
        "channel": channel,
        "opened_at": datetime.now(timezone.utc).isoformat(),
    })
    HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False, indent=2))


def load_history(limit: int = 200) -> list[dict]:
    """Return the last `limit` history entries, or [] if none."""
    data = _load_raw()
    return data[-limit:] if data else []


def _load_raw() -> list:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
