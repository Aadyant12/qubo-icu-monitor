"""Session and authentication helpers wrapping qubopy's saved session file."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from qubopy import QuboAuth, QuboClient
import qubopy.client as _qubopy_client
import qubopy.const as _qubopy_const

DEFAULT_SESSION_PATH = Path.home() / ".qubopy_session.json"


def patch_qubopy_stop_stream() -> None:
    """Fix qubopy's stop_live_stream endpoint (v2 returns HTTP 500; v1 cleanly closes the session)."""
    v1_path = _qubopy_const.PATH_START_STREAM
    _qubopy_const.PATH_STOP_STREAM = v1_path
    _qubopy_client.PATH_STOP_STREAM = v1_path


patch_qubopy_stop_stream()


class SessionNotFoundError(RuntimeError):
    """Raised when ~/.qubopy_session.json is missing or invalid."""


def load_session_dict(session_path: Path = DEFAULT_SESSION_PATH) -> dict[str, Any]:
    """Read raw session JSON created by `python -m qubopy login` / `login-phone`."""
    if not session_path.exists():
        raise SessionNotFoundError(
            f"No Qubo session found at {session_path}.\n"
            "Authenticate first from your terminal:\n"
            "  • Email account: .venv/bin/python -m qubopy login --email <your-email> --device-name ICU-Monitor\n"
            "  • Phone account: .venv/bin/python -m qubopy login-phone --phone <10-digit-number> --isd +91 --device-name ICU-Monitor"
        )

    try:
        data = json.loads(session_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SessionNotFoundError(f"Corrupt session file at {session_path}: {exc}") from exc

    if not data.get("accessToken"):
        raise SessionNotFoundError(
            f"Session file at {session_path} does not contain an accessToken. Please log in again."
        )
    return data


def save_session_dict(data: dict[str, Any], session_path: Path = DEFAULT_SESSION_PATH) -> None:
    """Persist updated session tokens with owner-only permissions (0o600)."""
    session_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.chmod(session_path, 0o600)


def build_authenticated_client(session_path: Path = DEFAULT_SESSION_PATH) -> QuboClient:
    """Construct a QuboClient initialized with cached tokens from disk."""
    cached = load_session_dict(session_path)
    auth = QuboAuth()
    auth.set_tokens(
        access_token=cached["accessToken"],
        refresh_token=cached.get("refreshToken"),
        user_uuid=cached.get("uuid", ""),
        expires_at=cached.get("expiresAt"),
    )
    return QuboClient(auth)
