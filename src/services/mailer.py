"""Outbound email: real SMTP when configured, otherwise a local outbox (development)."""

from __future__ import annotations

import asyncio
import json
import smtplib
import uuid
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path

from src.core.config import Settings
from src.core.exceptions import ToolExecutionError
from src.core.logging import get_logger

log = get_logger(__name__)


def _smtp_send(s: Settings, msg: EmailMessage) -> None:
    with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=15) as smtp:
        if s.smtp_starttls:
            smtp.starttls()
        if s.smtp_user:
            smtp.login(s.smtp_user, s.smtp_password)
        smtp.send_message(msg)


def _outbox_write(s: Settings, to: str, subject: str, body: str, sent_by: str | None) -> str:
    outbox = Path(s.workspace_dir) / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    mail_id = uuid.uuid4().hex[:12]
    (outbox / f"{mail_id}.json").write_text(
        json.dumps({"to": to, "subject": subject, "body": body, "sent_by": sent_by,
                    "at": datetime.now(UTC).isoformat()}),
        encoding="utf-8",
    )  # fmt: skip
    return mail_id


async def send_email(
    settings: Settings, to: str, subject: str, body: str, *, sent_by: str | None = None
) -> str:
    """Returns a short delivery description. SMTP failures raise ToolExecutionError."""
    if not settings.smtp_host:
        mail_id = await asyncio.to_thread(_outbox_write, settings, to, subject, body, sent_by)
        return f"Email queued in outbox (id={mail_id}); SMTP is not configured"
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = settings.smtp_from, to, subject
    msg.set_content(body)
    try:
        await asyncio.to_thread(_smtp_send, settings, msg)
    except (OSError, smtplib.SMTPException) as exc:
        log.error("smtp_failed", error=type(exc).__name__)
        raise ToolExecutionError("Email could not be delivered") from exc
    return f"Email sent to {to} via SMTP"
