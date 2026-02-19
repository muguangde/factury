"""
CrewAI tools used by the factory-security agents.
Dependencies (db, notifier, zone_manager) are injected at runtime via
`set_dependencies()` before the first crew is kicked off.
"""

import json
from typing import Optional, Type
from pydantic import BaseModel, Field
from crewai.tools import BaseTool

# ── runtime singletons ────────────────────────────────────────────────────────
_db           = None
_notifier     = None
_zone_manager = None


def set_dependencies(db, notifier, zone_manager):
    global _db, _notifier, _zone_manager
    _db           = db
    _notifier     = notifier
    _zone_manager = zone_manager


# ─────────────────────────────────────────────────────────────────────────────
# 1. Zone info
# ─────────────────────────────────────────────────────────────────────────────

class _ZoneInfoIn(BaseModel):
    zone_id: str = Field(description="Zone identifier, e.g. 'zone_server'")


class GetZoneInfoTool(BaseTool):
    name: str        = "get_zone_info"
    description: str = "Return metadata (name, severity, access rules) for a restricted zone."
    args_schema: Type[BaseModel] = _ZoneInfoIn

    def _run(self, zone_id: str) -> str:
        from config import RESTRICTED_ZONES, AUTHORIZED_ZONES
        zone = RESTRICTED_ZONES.get(zone_id, {})
        auth = AUTHORIZED_ZONES.get(zone_id, {})
        info = {
            "zone_id"         : zone_id,
            "name"            : zone.get("name", "Unknown"),
            "severity"        : zone.get("severity", "Unknown"),
            "authorized_hours": auth.get("authorized_hours", "Never"),
            "authorized_days" : auth.get("authorized_days", []),
        }
        return json.dumps(info, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Authorization check
# ─────────────────────────────────────────────────────────────────────────────

class _AuthIn(BaseModel):
    zone_id: str = Field(description="Zone ID to check current access authorization for")


class CheckAuthorizationTool(BaseTool):
    name: str        = "check_zone_authorization"
    description: str = "Check whether access to a zone is currently authorized based on time/day rules."
    args_schema: Type[BaseModel] = _AuthIn

    def _run(self, zone_id: str) -> str:
        if _zone_manager:
            authorized = _zone_manager.is_authorized(zone_id)
            status     = "AUTHORIZED" if authorized else "UNAUTHORIZED"
            return f"Zone '{zone_id}' is currently {status}."
        return "Zone manager unavailable."


# ─────────────────────────────────────────────────────────────────────────────
# 3. Send alert
# ─────────────────────────────────────────────────────────────────────────────

class _AlertIn(BaseModel):
    message  : str = Field(description="Clear, actionable alert message for security staff")
    zone_name: str = Field(description="Human-readable zone name")
    severity : str = Field(description="Severity: LOW | MEDIUM | HIGH | CRITICAL")


class SendAlertTool(BaseTool):
    name: str        = "send_security_alert"
    description: str = "Dispatch a security alert to all configured channels (console, webhook)."
    args_schema: Type[BaseModel] = _AlertIn

    def _run(self, message: str, zone_name: str, severity: str) -> str:
        if _notifier:
            _notifier.console_alert(message, severity)
            _notifier.webhook_alert(message, zone_name, severity)
            return f"Alert dispatched — [{severity}] {message}"
        return "Notifier unavailable."


# ─────────────────────────────────────────────────────────────────────────────
# 4. Log event to database
# ─────────────────────────────────────────────────────────────────────────────

class _LogIn(BaseModel):
    zone_id       : str            = Field(description="Zone identifier")
    zone_name     : str            = Field(description="Human-readable zone name")
    severity      : str            = Field(description="Severity level")
    confidence    : float          = Field(description="YOLO detection confidence 0–1")
    alert_message : str            = Field(description="The alert message that was sent")
    mode          : str            = Field(default="camera", description="'camera' or 'robot'")
    robot_position: Optional[str]  = Field(default=None, description="Robot coordinates if applicable")
    snapshot_path : Optional[str]  = Field(default=None, description="Path to saved snapshot")


class LogEventTool(BaseTool):
    name: str        = "log_security_event"
    description: str = "Persist a security detection event to the SQLite database."
    args_schema: Type[BaseModel] = _LogIn

    def _run(self, zone_id: str, zone_name: str, severity: str, confidence: float,
             alert_message: str, mode: str = "camera",
             robot_position: str = None, snapshot_path: str = None) -> str:
        if _db:
            ts = _db.log_event(
                zone_id        = zone_id,
                zone_name      = zone_name,
                severity       = severity,
                confidence     = confidence,
                alert_message  = alert_message,
                mode           = mode,
                robot_position = robot_position,
                snapshot_path  = snapshot_path,
            )
            return f"Event logged at {ts}."
        return "Database unavailable."
