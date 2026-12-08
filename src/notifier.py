"""Multi-channel alerting: ntfy (iOS/Android app + snapshot photos), WhatsApp (CallMeBot), macOS."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from typing import Sequence

import httpx


@dataclass(frozen=True)
class WhatsAppRecipient:
    phone: str
    apikey: str


def parse_whatsapp_recipients(raw: str) -> list[WhatsAppRecipient]:
    """Parse comma-separated `phone:apikey` entries from WHATSAPP_RECIPIENTS."""
    recipients: list[WhatsAppRecipient] = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        phone, apikey = item.split(":", 1)
        phone = phone.strip()
        apikey = apikey.strip()
        if phone and apikey:
            recipients.append(WhatsAppRecipient(phone=phone, apikey=apikey))
    return recipients


class AlertNotifier:
    """Dispatches alerts concurrently to ntfy, WhatsApp (CallMeBot), and macOS desktop."""

    def __init__(
        self,
        *,
        ntfy_enabled: bool = True,
        whatsapp_enabled: bool = True,
        macos_desktop_enabled: bool = True,
        ntfy_server: str | None = None,
        ntfy_topic: str | None = None,
        whatsapp_recipients: Sequence[WhatsAppRecipient] | None = None,
        dry_run: bool = False,
    ) -> None:
        self.ntfy_enabled = ntfy_enabled
        self.whatsapp_enabled = whatsapp_enabled
        self.macos_desktop_enabled = macos_desktop_enabled
        self.ntfy_server = (ntfy_server or os.getenv("NTFY_SERVER") or "https://ntfy.sh").rstrip("/")
        self.ntfy_topic = (ntfy_topic or os.getenv("NTFY_TOPIC") or "").strip()
        self.whatsapp_recipients = (
            list(whatsapp_recipients)
            if whatsapp_recipients is not None
            else parse_whatsapp_recipients(os.getenv("WHATSAPP_RECIPIENTS", ""))
        )
        self.dry_run = dry_run

    async def send(
        self,
        *,
        title: str,
        message: str,
        priority: str = "high",  # "urgent" | "high" | "default" | "low"
        tags: str = "warning",
        image_jpeg: bytes | None = None,
        image_filename: str = "snapshot.jpg",
        channels: Sequence[str] | None = None,
    ) -> dict[str, str]:
        """Send an alert across enabled channels (or a subset when `channels` is specified)."""
        if self.dry_run:
            img_note = f" (+ {len(image_jpeg)}B photo)" if image_jpeg else ""
            ch_note = f" [{','.join(channels)}]" if channels is not None else ""
            print(f"[DRY-RUN ALERT][{priority.upper()}]{ch_note} {title}: {message}{img_note}")
            return {"dry_run": "ok"}

        allowed = set(channels) if channels is not None else None
        tasks: dict[str, asyncio.Future[str] | asyncio.Task[str]] = {}
        if (allowed is None or "ntfy" in allowed) and self.ntfy_enabled and self.ntfy_topic:
            tasks["ntfy"] = asyncio.create_task(
                self._send_ntfy(
                    title=title,
                    message=message,
                    priority=priority,
                    tags=tags,
                    image_jpeg=image_jpeg,
                    image_filename=image_filename,
                )
            )
        if (allowed is None or "whatsapp" in allowed) and self.whatsapp_enabled and self.whatsapp_recipients:
            tasks["whatsapp"] = asyncio.create_task(
                self._send_whatsapp_all(title=title, message=message, priority=priority)
            )
        if (allowed is None or "macos" in allowed) and self.macos_desktop_enabled and sys.platform == "darwin":
            tasks["macos"] = asyncio.create_task(
                asyncio.to_thread(self._send_macos, title, message, priority)
            )

        if not tasks:
            print(f"[ALERT (no channels configured)][{priority.upper()}] {title}: {message}")
            return {"console": "ok"}

        results: dict[str, str] = {}
        for name, task in tasks.items():
            try:
                results[name] = await task
            except Exception as exc:
                print(f"[WARN] Notification channel '{name}' failed: {exc}")
                results[name] = f"error: {exc}"
        return results

    async def _send_ntfy(
        self,
        *,
        title: str,
        message: str,
        priority: str,
        tags: str,
        image_jpeg: bytes | None,
        image_filename: str,
    ) -> str:
        url = f"{self.ntfy_server}/{self.ntfy_topic}"
        ntfy_priority = {
            "urgent": "urgent",
            "high": "high",
            "default": "default",
            "low": "low",
        }.get(priority, "high")

        # HTTP headers must be ASCII/Latin-1 safe.
        safe_title = title.encode("ascii", "ignore").decode("ascii").strip() or "ICU Monitor Alert"
        safe_message = message.encode("ascii", "ignore").decode("ascii").strip()

        async with httpx.AsyncClient(timeout=15.0) as client:
            if image_jpeg:
                # Attach snapshot photo directly via PUT (ntfy renders inline image on iOS/Android).
                # Put concise text in Title + Message header (single-line) when body holds binary JPEG.
                headers = {
                    "Title": safe_title,
                    "Priority": ntfy_priority,
                    "Tags": tags,
                    "Filename": image_filename,
                    "Message": " ".join(safe_message.splitlines())[:500],
                }
                resp = await client.put(url, content=image_jpeg, headers=headers)
            else:
                headers = {
                    "Title": safe_title,
                    "Priority": ntfy_priority,
                    "Tags": tags,
                }
                resp = await client.post(url, content=message.encode("utf-8"), headers=headers)
            resp.raise_for_status()
            return "ok"

    async def _send_whatsapp_all(self, *, title: str, message: str, priority: str) -> str:
        prefix = "URGENT " if priority == "urgent" else ""
        full_text = f"[{prefix}ICU Backup] {title}\n{message}"
        encoded = urllib.parse.quote_plus(full_text)
        ok_count = 0
        async with httpx.AsyncClient(timeout=15.0) as client:
            for rec in self.whatsapp_recipients:
                url = (
                    "https://api.callmebot.com/whatsapp.php"
                    f"?phone={urllib.parse.quote_plus(rec.phone)}"
                    f"&text={encoded}"
                    f"&apikey={urllib.parse.quote_plus(rec.apikey)}"
                )
                resp = await client.get(url)
                resp.raise_for_status()
                ok_count += 1
        return f"sent:{ok_count}"

    @staticmethod
    def _send_macos(title: str, message: str, priority: str) -> str:
        safe_title = title.replace('"', "'")
        safe_msg = " ".join(message.splitlines()).replace('"', "'")[:240]
        sound = "Sosumi" if priority in ("urgent", "high") else "Glass"
        script = f'display notification "{safe_msg}" with title "{safe_title}" sound name "{sound}"'
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True)
        return "ok"
