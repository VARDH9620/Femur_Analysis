#!/usr/bin/env python3
"""
Owner-Only Advanced Morphometry & Password Access Control.

Access control note:
This provides UI/export access control for NSA/CCD angle and DEXA neck-box
features. Anyone with read access to the source repository can inspect this
module; for public repositories, uncomment ``owner_features.py`` in
``.gitignore`` so the app falls back cleanly via ``try/except ImportError``.
"""

import hmac
import os
import time
from typing import Any, Dict, Mapping, Optional, Tuple


MAX_FAILED_ATTEMPTS: int = 5
LOCKOUT_SECONDS: float = 30.0


def get_configured_owner_password(
    secrets_mapping: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """
    Resolve ``OWNER_PASSWORD`` from Streamlit secrets or environment variable.
    Returns ``None`` if no non-empty password is configured.
    """
    if secrets_mapping is not None:
        try:
            val = secrets_mapping.get("OWNER_PASSWORD")  # type: ignore[attr-defined]
            if isinstance(val, str) and val:
                return val
        except Exception:
            pass

    env_val = os.environ.get("OWNER_PASSWORD", "")
    return env_val if env_val else None


def is_owner_unlocked(state: Mapping[str, Any]) -> bool:
    """Return True if the owner session has been unlocked."""
    return bool(state.get("owner_unlocked", False))


def verify_owner_password(
    candidate: str,
    state: Dict[str, Any],
    secrets_mapping: Optional[Mapping[str, Any]] = None,
    now_ts: Optional[float] = None,
    max_failures: int = MAX_FAILED_ATTEMPTS,
    lockout_seconds: float = LOCKOUT_SECONDS,
) -> Tuple[bool, str]:
    """
    Constant-time verification of ``candidate`` against ``OWNER_PASSWORD`` with
    per-session rate limiting (30s lockout after 5 consecutive failures).
    """
    now = time.monotonic() if now_ts is None else float(now_ts)
    locked_until = float(state.get("owner_locked_until", 0.0))
    if now < locked_until:
        wait_s = int(max(1.0, round(locked_until - now)))
        return False, f"Too many failed attempts. Locked for {wait_s}s."

    expected = get_configured_owner_password(secrets_mapping)
    if not expected:
        return False, "OWNER_PASSWORD is not configured on this host."

    if candidate and hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8")):
        state["owner_unlocked"] = True
        state["owner_failed_attempts"] = 0
        state["owner_locked_until"] = 0.0
        return True, "Unlocked."

    fails = int(state.get("owner_failed_attempts", 0)) + 1
    state["owner_failed_attempts"] = fails
    if fails >= max_failures:
        state["owner_locked_until"] = now + lockout_seconds
        return False, f"Invalid password. Input locked for {int(lockout_seconds)}s."
    remaining = max_failures - fails
    return False, f"Invalid password ({remaining} attempts remaining)."


def lock_owner_session(state: Dict[str, Any]) -> None:
    """Lock the owner session in ``state``."""
    state["owner_unlocked"] = False


def extract_owner_metrics(roi_side: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return owner-only morphometry values (NSA/CCD angle, DEXA box, cortical ratio)
    for one femur side dict.
    """
    if not roi_side or not roi_side.get("present"):
        return {}
    return {
        "nsa_deg": roi_side.get("nsa_deg"),
        "nsa_status": roi_side.get("nsa_status"),
        "dexa_box_w_mm": roi_side.get("dexa_box_w_mm"),
        "dexa_box_h_mm": roi_side.get("dexa_box_h_mm"),
        "cortical_ratio": roi_side.get("cortical_ratio"),
    }
