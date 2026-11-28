"""Structured audit log lines written to stdout (captured by Vercel's log view).

Never pass audio content, file paths or passwords to log_event. Only small,
non-sensitive fields such as the username, timestamp, emotion and confidence.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any


def log_event(event: str, **fields: Any) -> None:
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **fields}
    sys.stdout.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    sys.stdout.flush()
