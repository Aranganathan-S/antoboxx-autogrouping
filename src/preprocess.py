"""Email text preparation for embedding and labeling.

Phase 1 keeps preprocessing intentionally minimal and deterministic.
Phase 2 will expand this with quoted-reply stripping, signature removal,
and richer HTML/boilerplate cleanup.
"""

from __future__ import annotations

import re
from typing import Optional

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and trim edges."""
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", text).strip()


def format_email(
    body: str,
    subject: Optional[str] = None,
    sender: Optional[str] = None,
) -> str:
    """Format an email record into a single text string for embedding.

    Accepts raw body text (matching `train.jsonl`'s `input` field) and
    optionally includes `subject` and `sender` domain when available.
    """
    parts: list[str] = []
    if subject:
        parts.append(f"Subject: {normalize_whitespace(subject)}")
    if sender:
        domain = sender.split("@")[-1].strip().lower() if "@" in sender else sender.strip().lower()
        if domain:
            parts.append(f"From: {domain}")
    clean_body = normalize_whitespace(body)
    if clean_body:
        parts.append(f"Body: {clean_body}" if parts else clean_body)
    return "\n".join(parts)
