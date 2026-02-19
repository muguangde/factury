"""
Headless robot-mode test.
Same pipeline as test_camera but with robot position tracking,
the robot-only Patrol Coordinator agent, and Scenario 4.
"""

import io, os, sys, time, contextlib, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from datetime import datetime

import crew.tools as tools_module
from alerts.notifier import AlertNotifier
from core.database import SecurityDatabase
from core.zone_manager import ZoneManager
from crew.factory_crew import create_security_crew
from tests.mock_detector import MockDetector
from config import ALERT_COOLDOWN, PATROL_WAYPOINTS

VIDEO_IN  = os.path.join(os.path.dirname(__file__), "videos", "robot_test.mp4")
VIDEO_OUT = os.path.join(os.path.dirname(__file__), "outputs", "output_robot.mp4")
os.makedirs(os.path.dirname(VIDEO_OUT), exist_ok=True)


def run_robot_test(db: SecurityDatabase):
    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {VIDEO_IN}")

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS) or 20

    writer   = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"),
                               FPS, (W, H))
    detector = MockDetector(W, H, extra=True)   # includes Scenario 4
    zm       = ZoneManager(W, H)
    notifier = AlertNotifier()
    tools_module.set_dependencies(db, notifier, zm)

    # Robot patrol state
    wps      = PATROL_WAYPOINTS
    wp_idx   = 0
    robot_x  = float(wps[0]["x"] * W)
    robot_y  = float(wps[0]["y"] * H)
    speed    = 3.5

    last_alert_frame = {}
    FRAME_GAP        = 150
    events           = []
    frame_idx        = 0

    print(f"\n{'─'*60}")
    print(f"  ROBOT MODE TEST  |  input: {os.path.basename(VIDEO_IN)}")
    print(f"{'─'*60}\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # ── advance robot ─────────────────────────────────────────────────────
        tx = wps[wp_idx]["x"] * W
        ty = wps[wp_idx]["y"] * H
        dx, dy = tx - robot_x, ty - robot_y
        dist   = math.hypot(dx, dy)
        if dist < 6:
            wp_idx  = (wp_idx + 1) % len(wps)
        else:
            robot_x += (dx / dist) * speed
            robot_y += (dy / dist) * speed

        robot_pos_str = f"({robot_x/W:.3f}, {robot_y/H:.3f})"

        # ── detect ────────────────────────────────────────────────────────────
        detections     = detector.detect(frame)
        violations_map = {}

        for i, det in enumerate(detections):
            viols = zm.get_violations(det["center"])
            violations_map[i] = viols

            for v in viols:
                zid = v["zone_id"]
                if (frame_idx - last_alert_frame.get(zid, -9999)) > FRAME_GAP:
                    last_alert_frame[zid] = frame_idx
                    snap = notifier.save_snapshot(frame.copy(), zid)
                    ts   = datetime.now().isoformat()
                    event = {
                        "frame"          : frame_idx,
                        "time_sec"       : round(frame_idx / FPS, 1),
                        "zone_id"        : zid,
                        "zone_name"      : v["zone_name"],
                        "severity"       : v["severity"],
                        "confidence"     : det["confidence"],
                        "snapshot_path"  : snap,
                        "timestamp"      : ts,
                        "robot_position" : robot_pos_str,
                        "crew_output"    : None,
                    }

                    print(f"[t={event['time_sec']}s] Intrusion in {v['zone_name']} "
                          f"| robot @ {robot_pos_str} "
                          f"(conf={det['confidence']:.0%}, sev={v['severity']})")
                    print("  → Launching CrewAI crew (robot mode) …")

                    buf = io.StringIO()
                    try:
                        with contextlib.redirect_stdout(buf):
                            result = create_security_crew(event, mode="robot").kickoff()
                        event["crew_output"] = str(result)
                    except Exception as exc:
                        event["crew_output"] = f"[Crew error] {exc}"

                    print(f"  ✓ Crew finished for {v['zone_name']}")
                    events.append(event)

        # ── annotate frame ────────────────────────────────────────────────────
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            viols  = violations_map.get(i, [])
            colour = (0, 0, 255) if viols else (0, 220, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(frame, f"Person {det['confidence']:.0%}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
            if viols:
                cv2.putText(frame, f"ALERT: {viols[0]['zone_name']}",
                            (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 0, 255), 2)

        # draw robot overlay
        rx, ry = int(robot_x), int(robot_y)
        cv2.circle(frame, (rx, ry), 16, (255, 200, 0), -1)
        cv2.circle(frame, (rx, ry), 16, (255, 255, 255), 2)
        cv2.circle(frame, (rx, ry - 5), 4, (30, 30, 30), -1)
        cv2.putText(frame, "ROBOT", (rx - 22, ry + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 200, 0), 1)

        alert_active = any(violations_map.values())
        cv2.putText(frame,
                    "!! INTRUSION DETECTED !!" if alert_active else "PATROLLING",
                    (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                    (0, 0, 255) if alert_active else (0, 220, 0), 2)
        cv2.putText(frame,
                    f"[ROBOT TEST]  WP {wps[wp_idx]['id']}  |  "
                    f"robot {robot_pos_str}  |  frame {frame_idx}",
                    (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 0), 1)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"\n[Robot Test] Annotated video saved → {VIDEO_OUT}")
    return events
