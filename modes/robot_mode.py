"""
Mobile robot patrol deployment mode.
──────────────────────────────────────
• Simulates an autonomous robot navigating pre-defined waypoints
• Camera feed represents the robot's onboard camera
• Runs YOLO detection from the robot's perspective
• CrewAI Patrol Coordinator agent re-prioritises the route on alerts
• Press P to pause / resume patrol, Q to quit
"""

import math
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import crew.tools as tools_module
from alerts.notifier import AlertNotifier
from config import (ALERT_COOLDOWN, CAMERA_INDEX, FRAME_HEIGHT,
                    FRAME_WIDTH, PATROL_WAYPOINTS)
from core.database import SecurityDatabase
from core.detector import PersonDetector
from core.zone_manager import ZoneManager
from crew.factory_crew import create_security_crew


class RobotPatroller:
    def __init__(self):
        self.detector     = PersonDetector()
        self.db           = SecurityDatabase()
        self.notifier     = AlertNotifier()
        self.zone_manager = None

        self.last_alert   = {}
        self._crew_busy   = False
        self._crew_lock   = threading.Lock()

        # Robot navigation state
        self.waypoints    = list(PATROL_WAYPOINTS)   # mutable copy
        self.wp_idx       = 0
        self.robot_x      = self.waypoints[0]["x"]
        self.robot_y      = self.waypoints[0]["y"]
        self.speed        = 0.0035                   # fraction of frame per tick
        self.patrol_on    = True

    # ── helpers ───────────────────────────────────────────────────────────────

    def _cooldown_ok(self, zone_id: str) -> bool:
        return time.time() - self.last_alert.get(zone_id, 0) > ALERT_COOLDOWN

    def _run_crew(self, event: dict):
        with self._crew_lock:
            self._crew_busy = True
        try:
            create_security_crew(event, mode="robot").kickoff()
        except Exception as exc:
            print(f"[Crew] Error: {exc}")
        finally:
            with self._crew_lock:
                self._crew_busy = False

    # ── robot navigation ──────────────────────────────────────────────────────

    def _step_robot(self):
        """Move robot one tick toward the current target waypoint."""
        if not self.patrol_on:
            return
        target = self.waypoints[self.wp_idx]
        dx = target["x"] - self.robot_x
        dy = target["y"] - self.robot_y
        dist = math.hypot(dx, dy)
        if dist < 0.012:
            self.wp_idx = (self.wp_idx + 1) % len(self.waypoints)
        else:
            self.robot_x += (dx / dist) * self.speed
            self.robot_y += (dy / dist) * self.speed

    def _robot_position_str(self) -> str:
        return f"({self.robot_x:.3f}, {self.robot_y:.3f})"

    # ── drawing ───────────────────────────────────────────────────────────────

    @staticmethod
    def _draw_zones(frame, zone_polygons: dict):
        overlay = frame.copy()
        for zone in zone_polygons.values():
            pts = np.array(zone["pixels"], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], zone["color"])
            cv2.polylines(frame, [pts], True, zone["color"], 2)
            cx = int(np.mean([p[0] for p in zone["pixels"]]))
            cy = int(np.mean([p[1] for p in zone["pixels"]]))
            cv2.putText(frame, zone["name"],     (cx - 60, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, zone["color"], 2)
            cv2.putText(frame, f"[{zone['severity']}]", (cx - 30, cy + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, zone["color"], 1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        return frame

    def _draw_patrol_route(self, frame):
        h, w = frame.shape[:2]
        pts  = [(int(wp["x"] * w), int(wp["y"] * h)) for wp in self.waypoints]
        # connecting lines
        for i in range(len(pts)):
            cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], (80, 80, 80), 1)
        # waypoint circles
        for i, (px, py) in enumerate(pts):
            col = (255, 200, 0) if i == self.wp_idx else (160, 160, 160)
            cv2.circle(frame, (px, py), 8, col, -1)
            cv2.putText(frame, f"WP{self.waypoints[i]['id']}",
                        (px + 10, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
        return frame

    def _draw_robot(self, frame):
        h, w = frame.shape[:2]
        cx   = int(self.robot_x * w)
        cy   = int(self.robot_y * h)
        # body
        cv2.circle(frame, (cx, cy), 16, (255, 200, 0), -1)
        cv2.circle(frame, (cx, cy), 16, (255, 255, 255), 2)
        # "camera lens"
        cv2.circle(frame, (cx, cy - 5), 4, (30, 30, 30), -1)
        # arrow toward next waypoint
        tgt = self.waypoints[self.wp_idx]
        tx  = int(tgt["x"] * w)
        ty  = int(tgt["y"] * h)
        cv2.arrowedLine(frame, (cx, cy), (tx, ty), (255, 200, 0), 1, tipLength=0.3)
        cv2.putText(frame, "ROBOT", (cx - 22, cy + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 200, 0), 1)
        return frame

    @staticmethod
    def _draw_detections(frame, detections, violations_map: dict):
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            viols  = violations_map.get(i, [])
            colour = (0, 0, 255) if viols else (0, 220, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(frame, f"Person {det['confidence']:.0%}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
            if viols:
                cv2.putText(frame, f"! {viols[0]['zone_name']}",
                            (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 0, 255), 2)
        return frame

    # ── main loop ─────────────────────────────────────────────────────────────

    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        print("[Robot Mode] Patrol started — Q quit | P pause/resume patrol.")

        while True:
            ok, frame = cap.read()
            if not ok:
                print("[Robot] Cannot read frame.")
                break

            h, w = frame.shape[:2]

            if self.zone_manager is None:
                self.zone_manager = ZoneManager(w, h)
                tools_module.set_dependencies(self.db, self.notifier, self.zone_manager)

            self._step_robot()

            # ── detect ────────────────────────────────────────────────────────
            detections    = self.detector.detect(frame)
            violations_map = {}

            for i, det in enumerate(detections):
                viols = self.zone_manager.get_violations(det["center"])
                violations_map[i] = viols

                for v in viols:
                    zid = v["zone_id"]
                    if self._cooldown_ok(zid) and not self._crew_busy:
                        self.last_alert[zid] = time.time()
                        snap = self.notifier.save_snapshot(frame.copy(), zid)
                        event = {
                            "zone_id"        : zid,
                            "zone_name"      : v["zone_name"],
                            "severity"       : v["severity"],
                            "confidence"     : det["confidence"],
                            "snapshot_path"  : snap,
                            "timestamp"      : datetime.now().isoformat(),
                            "robot_position" : self._robot_position_str(),
                        }
                        threading.Thread(target=self._run_crew,
                                         args=(event,), daemon=True).start()

            # ── draw ──────────────────────────────────────────────────────────
            frame = self._draw_zones(frame, self.zone_manager.zone_polygons_px())
            frame = self._draw_patrol_route(frame)
            frame = self._draw_detections(frame, detections, violations_map)
            frame = self._draw_robot(frame)

            alert_active  = any(violations_map.values())
            status_txt    = "!! INTRUSION DETECTED !!" if alert_active else "PATROLLING"
            status_col    = (0, 0, 255) if alert_active else (0, 220, 0)
            wp            = self.waypoints[self.wp_idx]
            patrol_status = "PATROL: ACTIVE" if self.patrol_on else "PATROL: PAUSED"
            crew_txt      = "AI: Analysing..." if self._crew_busy else "AI: Ready"

            cv2.putText(frame, status_txt, (10, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_col, 2)
            cv2.putText(frame, f"Waypoint: {wp['id']}/{len(self.waypoints)}", (10, 64),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
            cv2.putText(frame, f"Robot pos: {self._robot_position_str()}", (10, 92),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
            cv2.putText(frame, patrol_status, (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(frame, crew_txt, (10, 148),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)

            cv2.imshow("Factory Security — Robot Patrol Mode", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('p'):
                self.patrol_on = not self.patrol_on

        cap.release()
        cv2.destroyAllWindows()
        self.db.close()
