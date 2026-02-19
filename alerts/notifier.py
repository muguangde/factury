import os
import cv2
import requests
from datetime import datetime
from config import SNAPSHOT_DIR, ALERT_WEBHOOK_URL

# ANSI colour codes for terminal output
_COLOURS = {
    "CRITICAL": "\033[91m",
    "HIGH"    : "\033[93m",
    "MEDIUM"  : "\033[94m",
    "LOW"     : "\033[96m",
}
_RESET = "\033[0m"


class AlertNotifier:
    def __init__(self):
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)

    # ── snapshot ──────────────────────────────────────────────────────────────

    def save_snapshot(self, frame, zone_id: str) -> str:
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        path     = os.path.join(SNAPSHOT_DIR, f"alert_{zone_id}_{ts}.jpg")
        cv2.imwrite(path, frame)
        return path

    # ── console ───────────────────────────────────────────────────────────────

    def console_alert(self, message: str, severity: str):
        colour = _COLOURS.get(severity, "")
        ts     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{colour}{'='*62}")
        print(f"  ⚠  SECURITY ALERT  [{severity}]")
        print(f"  {message}")
        print(f"  {ts}")
        print(f"{'='*62}{_RESET}\n")

    # ── webhook (Slack / Teams / custom) ──────────────────────────────────────

    def webhook_alert(self, message: str, zone_name: str,
                      severity: str, snapshot_path: str = None):
        if not ALERT_WEBHOOK_URL:
            return
        payload = {
            "text"     : f"🚨 [{severity}] {message}",
            "zone"     : zone_name,
            "snapshot" : snapshot_path,
            "timestamp": datetime.now().isoformat(),
        }
        try:
            requests.post(ALERT_WEBHOOK_URL, json=payload, timeout=5)
        except Exception as exc:
            print(f"[Webhook] Failed: {exc}")

    # ── combined ──────────────────────────────────────────────────────────────

    def send(self, message: str, zone_name: str, severity: str,
             frame=None, zone_id: str = None) -> str:
        snapshot_path = None
        if frame is not None and zone_id:
            snapshot_path = self.save_snapshot(frame, zone_id)
        self.console_alert(message, severity)
        self.webhook_alert(message, zone_name, severity, snapshot_path)
        return snapshot_path
