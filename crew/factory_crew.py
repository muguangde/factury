"""
Factory Security Crew
─────────────────────
Agents:
  • Vision Analyst      — interprets the YOLO detection in context
  • Access Control      — determines if entry is authorized
  • Alert Dispatcher    — composes + sends alert, logs to DB
  • Patrol Coordinator  — (robot mode only) re-prioritises patrol route

The crew is instantiated per detection event and runs asynchronously in
a background thread so the video loop is never blocked.
"""

from crewai import Agent, Task, Crew, LLM
from crew.tools import (
    GetZoneInfoTool,
    CheckAuthorizationTool,
    SendAlertTool,
    LogEventTool,
)
from config import QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL


def _make_llm():
    return LLM(
        model    = f"openai/{QWEN_MODEL}",
        base_url = QWEN_BASE_URL,
        api_key  = QWEN_API_KEY,
    )


def create_security_crew(event: dict, mode: str = "camera") -> Crew:
    """
    Build and return a Crew for one intrusion event.

    event keys:
        zone_id, zone_name, severity, confidence,
        snapshot_path, timestamp, robot_position (robot mode)
    """
    llm = _make_llm()

    # ── tools ─────────────────────────────────────────────────────────────────
    zone_info_tool  = GetZoneInfoTool()
    auth_tool       = CheckAuthorizationTool()
    alert_tool      = SendAlertTool()
    log_tool        = LogEventTool()

    # ── shared event context string ───────────────────────────────────────────
    zone_id    = event.get("zone_id",        "unknown")
    zone_name  = event.get("zone_name",      "Unknown Zone")
    severity   = event.get("severity",       "HIGH")
    confidence = event.get("confidence",     0.0)
    timestamp  = event.get("timestamp",      "N/A")
    snapshot   = event.get("snapshot_path",  "N/A")
    robot_pos  = event.get("robot_position", "N/A")

    ctx = (
        f"Zone: {zone_name} (ID: {zone_id}) | Severity: {severity} | "
        f"Confidence: {confidence:.1%} | Time: {timestamp} | "
        f"Mode: {mode} | Robot pos: {robot_pos} | Snapshot: {snapshot}"
    )

    # ── agents ────────────────────────────────────────────────────────────────
    vision_agent = Agent(
        role      = "Security Vision Analyst",
        goal      = "Evaluate YOLO detection events and assess their security risk.",
        backstory  = (
            "You are a senior industrial security analyst specialised in computer-vision "
            "surveillance. You interpret detection metadata, understand zone criticality, "
            "and deliver concise risk assessments."
        ),
        llm       = llm,
        tools     = [zone_info_tool],
        verbose   = True,
    )

    auth_agent = Agent(
        role      = "Access Control Officer",
        goal      = "Determine whether a detected person is authorised in the zone.",
        backstory  = (
            "You enforce factory access-control policies. You cross-reference detection "
            "events against time-based and zone-based access rules to deliver a clear "
            "AUTHORIZED / UNAUTHORIZED verdict."
        ),
        llm       = llm,
        tools     = [auth_tool, zone_info_tool],
        verbose   = True,
    )

    alert_agent = Agent(
        role      = "Security Alert Dispatcher",
        goal      = "Compose a clear alert, send it via all channels, and log the event.",
        backstory  = (
            "You are the last line of defence in the security pipeline. You receive "
            "risk assessments and authorization verdicts, then craft actionable alerts "
            "for security staff and ensure every event is permanently recorded."
        ),
        llm       = llm,
        tools     = [alert_tool, log_tool],
        verbose   = True,
    )

    # ── tasks ─────────────────────────────────────────────────────────────────
    analysis_task = Task(
        description=(
            f"Analyse this intrusion-detection event and provide a 2–3 sentence "
            f"risk assessment.\nEvent: {ctx}\n"
            f"Use get_zone_info for zone '{zone_id}' to understand its importance."
        ),
        expected_output=(
            "A concise risk assessment including zone context, detection confidence "
            "interpretation, and overall risk level (Low / Medium / High / Critical)."
        ),
        agent=vision_agent,
    )

    auth_task = Task(
        description=(
            f"Using the risk assessment above, verify whether the detection in zone "
            f"'{zone_id}' represents unauthorised access.\n"
            "Use check_zone_authorization to confirm current access rules, then "
            "deliver a verdict: AUTHORIZED or UNAUTHORIZED with a one-sentence reason."
        ),
        expected_output="AUTHORIZED or UNAUTHORIZED verdict with a brief justification.",
        agent=auth_agent,
        context=[analysis_task],
    )

    alert_task = Task(
        description=(
            f"Based on the analysis and authorization verdict for zone '{zone_id}':\n"
            "1. If UNAUTHORIZED — call send_security_alert with a clear, actionable "
            f"   message, zone_name='{zone_name}', severity='{severity}'.\n"
            "2. Always call log_security_event with: "
            f"   zone_id='{zone_id}', zone_name='{zone_name}', severity='{severity}', "
            f"   confidence={confidence:.4f}, mode='{mode}', "
            f"   robot_position='{robot_pos}', snapshot_path='{snapshot}', "
            "   and the alert message (or 'AUTHORIZED — no alert' if authorised)."
        ),
        expected_output=(
            "Confirmation that the alert was dispatched (or skipped as authorised) "
            "and the event was logged, including the exact alert text used."
        ),
        agent=alert_agent,
        context=[analysis_task, auth_task],
    )

    all_agents = [vision_agent, auth_agent, alert_agent]
    all_tasks  = [analysis_task, auth_task, alert_task]

    # ── robot-only patrol task ────────────────────────────────────────────────
    if mode == "robot":
        patrol_agent = Agent(
            role      = "Robot Patrol Coordinator",
            goal      = "Dynamically re-prioritise the patrol route after a security incident.",
            backstory  = (
                "You manage the autonomous patrol robot's navigation strategy. "
                "When an incident is detected, you analyse zone adjacency and severity "
                "to recommend the next waypoints that maximise surveillance coverage."
            ),
            llm       = llm,
            tools     = [zone_info_tool],
            verbose   = True,
        )

        patrol_task = Task(
            description=(
                f"An incident occurred at '{zone_name}' while the robot was at "
                f"position {robot_pos}. Available waypoints: "
                "WP1→zone_server, WP2→open area, WP3→zone_chem, WP4→zone_equip.\n"
                "Recommend the next 3 waypoints (by ID) to prioritise, explain "
                "why each increases coverage, and flag any adjacent high-risk zones."
            ),
            expected_output=(
                "Ordered list of next 3 waypoint IDs with a one-sentence rationale "
                "for each selection."
            ),
            agent=patrol_agent,
            context=[auth_task],
        )

        all_agents.append(patrol_agent)
        all_tasks.append(patrol_task)

    return Crew(agents=all_agents, tasks=all_tasks, verbose=True)
