"""
Generates synthetic factory floor test videos for camera and robot modes.
Each video has an animated "person" following a scripted path through
restricted zones so the mock detector knows exactly where detections occur.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from config import RESTRICTED_ZONES, PATROL_WAYPOINTS

FPS          = 20
DURATION_SEC = 35
TOTAL_FRAMES = FPS * DURATION_SEC
W, H         = 1280, 720

OUT_DIR = os.path.join(os.path.dirname(__file__), "videos")
os.makedirs(OUT_DIR, exist_ok=True)

# ── scripted person path ──────────────────────────────────────────────────────
# Each entry: (frame, cx_pct, cy_pct)
# Positions chosen to land clearly inside each zone polygon.
PERSON_KEYFRAMES = [
    (0,   0.50, 0.50),   # start — centre safe area
    (40,  0.22, 0.28),   # enter zone_server
    (110, 0.22, 0.28),   # linger in zone_server
    (150, 0.50, 0.50),   # exit to centre
    (190, 0.78, 0.48),   # enter zone_chem
    (260, 0.78, 0.48),   # linger in zone_chem
    (300, 0.50, 0.50),   # exit to centre
    (340, 0.50, 0.78),   # enter zone_equip
    (400, 0.50, 0.78),   # linger in zone_equip
    (440, 0.50, 0.50),   # exit back to centre
    (TOTAL_FRAMES - 1, 0.50, 0.50),
]

# Scenario label shown in video
SCENARIO_LABELS = {
    (40,  110): "Scenario 1 — Server Room Intrusion [HIGH]",
    (190, 260): "Scenario 2 — Chemical Storage Intrusion [CRITICAL]",
    (340, 400): "Scenario 3 — Equipment Zone (Authorized Hours?)",
}


def _interpolate_path(keyframes, total_frames):
    """Linear interpolation between keyframe positions."""
    path = []
    for i in range(len(keyframes) - 1):
        f0, x0, y0 = keyframes[i]
        f1, x1, y1 = keyframes[i + 1]
        for f in range(f0, f1):
            t  = (f - f0) / max(f1 - f0, 1)
            path.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    path.append((keyframes[-1][1], keyframes[-1][2]))
    # pad if needed
    while len(path) < total_frames:
        path.append(path[-1])
    return path[:total_frames]


def _draw_factory_background(frame):
    """Dark factory floor with tile grid."""
    frame[:] = (38, 38, 38)
    grid_col = (55, 55, 55)
    for x in range(0, W, 80):
        cv2.line(frame, (x, 0), (x, H), grid_col, 1)
    for y in range(0, H, 80):
        cv2.line(frame, (0, y), (W, y), grid_col, 1)
    return frame


def _draw_zones(frame):
    overlay = frame.copy()
    for zid, zone in RESTRICTED_ZONES.items():
        pts = np.array(
            [(int(px * W), int(py * H)) for px, py in zone["polygon"]],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [pts], zone["color"])
        cv2.polylines(frame, [pts], True, zone["color"], 2)
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        cv2.putText(frame, zone["name"], (cx - 70, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, zone["color"], 2)
        cv2.putText(frame, f"[{zone['severity']}]", (cx - 35, cy + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, zone["color"], 1)
        # warning hatching border
        for i in range(0, 200, 20):
            start = (pts[0][0] + i, pts[0][1])
            end   = (pts[0][0] + i + 10, pts[0][1] + 10)
    cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, frame)
    return frame


def _draw_person(frame, cx_px, cy_px, in_zone: bool, label: str = ""):
    """Draw a person silhouette (oval body + circle head)."""
    colour = (0, 30, 220) if in_zone else (30, 180, 30)
    # body
    cv2.ellipse(frame, (cx_px, cy_px + 20), (22, 40), 0, 0, 360, colour, -1)
    cv2.ellipse(frame, (cx_px, cy_px + 20), (22, 40), 0, 0, 360, (255,255,255), 1)
    # head
    cv2.circle(frame, (cx_px, cy_px - 22), 18, colour, -1)
    cv2.circle(frame, (cx_px, cy_px - 22), 18, (255,255,255), 1)
    # bounding box
    x1, y1 = cx_px - 30, cy_px - 45
    x2, y2 = cx_px + 30, cy_px + 65
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(frame, "PERSON", (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    if label:
        cv2.putText(frame, label, (x1, y2 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 1)
    return frame


def _get_scenario_label(frame_idx):
    for (start, end), label in SCENARIO_LABELS.items():
        if start <= frame_idx <= end:
            return label
    return ""


def _person_in_any_zone(cx_pct, cy_pct):
    from core.zone_manager import ZoneManager
    zm = ZoneManager(W, H)
    viols = zm.get_violations((cx_pct * W, cy_pct * H))
    return len(viols) > 0, viols


def generate_camera_video():
    path = os.path.join(OUT_DIR, "camera_test.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    person_path = _interpolate_path(PERSON_KEYFRAMES, TOTAL_FRAMES)

    for f_idx in range(TOTAL_FRAMES):
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame = _draw_factory_background(frame)
        frame = _draw_zones(frame)

        cx_pct, cy_pct = person_path[f_idx]
        cx_px  = int(cx_pct * W)
        cy_px  = int(cy_pct * H)
        in_zone, viols = _person_in_any_zone(cx_pct, cy_pct)
        scenario_lbl   = _get_scenario_label(f_idx)
        viol_lbl       = viols[0]["zone_name"] if viols else ""

        frame = _draw_person(frame, cx_px, cy_px, in_zone, viol_lbl)

        # HUD
        status_txt = "!! INTRUSION !!" if in_zone else "ALL CLEAR"
        status_col = (0, 0, 255) if in_zone else (0, 220, 0)
        cv2.putText(frame, "CAMERA MODE — FACTORY SECURITY TEST", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)
        cv2.putText(frame, status_txt, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_col, 2)
        cv2.putText(frame, f"Frame {f_idx}/{TOTAL_FRAMES}  |  t={f_idx/FPS:.1f}s",
                    (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180,180,180), 1)
        if scenario_lbl:
            cv2.rectangle(frame, (0, H - 40), (W, H), (20, 20, 80), -1)
            cv2.putText(frame, scenario_lbl, (10, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 220, 80), 2)

        writer.write(frame)

    writer.release()
    print(f"[Generate] Camera test video saved → {path}")
    return path, person_path


def generate_robot_video():
    path = cv2.VideoWriter(
        os.path.join(OUT_DIR, "robot_test.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H)
    )
    person_path  = _interpolate_path(PERSON_KEYFRAMES, TOTAL_FRAMES)
    robot_wps    = [(int(wp["x"] * W), int(wp["y"] * H)) for wp in PATROL_WAYPOINTS]
    robot_speed  = 3.5   # pixels per frame
    robot_x, robot_y = float(robot_wps[0][0]), float(robot_wps[0][1])
    wp_idx       = 0
    import math

    for f_idx in range(TOTAL_FRAMES):
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame = _draw_factory_background(frame)
        frame = _draw_zones(frame)

        # advance robot
        tx, ty = robot_wps[wp_idx]
        dx, dy = tx - robot_x, ty - robot_y
        dist   = math.hypot(dx, dy)
        if dist < 5:
            wp_idx = (wp_idx + 1) % len(robot_wps)
        else:
            robot_x += (dx / dist) * robot_speed
            robot_y += (dy / dist) * robot_speed

        # draw patrol route
        for i in range(len(robot_wps)):
            col = (255, 200, 0) if i == wp_idx else (100, 100, 100)
            cv2.circle(frame, robot_wps[i], 8, col, -1)
            cv2.putText(frame, f"WP{i+1}", (robot_wps[i][0]+10, robot_wps[i][1]+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            cv2.line(frame, robot_wps[i], robot_wps[(i+1) % len(robot_wps)], (70,70,70), 1)

        # draw robot
        rx, ry = int(robot_x), int(robot_y)
        cv2.circle(frame, (rx, ry), 16, (255, 200, 0), -1)
        cv2.circle(frame, (rx, ry), 16, (255, 255, 255), 2)
        cv2.circle(frame, (rx, ry - 5), 4, (30, 30, 30), -1)
        cv2.putText(frame, "ROBOT", (rx - 22, ry + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 200, 0), 1)

        # draw person
        cx_pct, cy_pct = person_path[f_idx]
        cx_px  = int(cx_pct * W)
        cy_px  = int(cy_pct * H)
        in_zone, viols = _person_in_any_zone(cx_pct, cy_pct)
        viol_lbl       = viols[0]["zone_name"] if viols else ""
        scenario_lbl   = _get_scenario_label(f_idx)
        frame = _draw_person(frame, cx_px, cy_px, in_zone, viol_lbl)

        # HUD
        status_txt = "!! INTRUSION !!" if in_zone else "PATROLLING"
        status_col = (0, 0, 255) if in_zone else (0, 220, 0)
        cv2.putText(frame, "ROBOT MODE — FACTORY SECURITY TEST", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)
        cv2.putText(frame, status_txt, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_col, 2)
        cv2.putText(frame, f"WP {PATROL_WAYPOINTS[wp_idx]['id']}/{len(PATROL_WAYPOINTS)}  "
                    f"|  Robot: ({robot_x/W:.2f}, {robot_y/H:.2f})", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 0), 1)
        cv2.putText(frame, f"Frame {f_idx}  |  t={f_idx/FPS:.1f}s",
                    (10, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)
        if scenario_lbl:
            cv2.rectangle(frame, (0, H - 40), (W, H), (20, 20, 80), -1)
            cv2.putText(frame, scenario_lbl, (10, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 220, 80), 2)

        path.write(frame)

    path.release()
    out_path = os.path.join(OUT_DIR, "robot_test.mp4")
    print(f"[Generate] Robot test video saved → {out_path}")
    return out_path, person_path


if __name__ == "__main__":
    generate_camera_video()
    generate_robot_video()
