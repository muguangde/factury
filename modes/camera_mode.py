"""
Fixed-camera deployment mode.
─────────────────────────────
• Reads from webcam / IP camera
• Runs YOLO person detection every frame
• Draws zone overlays and bounding boxes
• Triggers CrewAI crew in a background thread on first intrusion per zone
  (respects ALERT_COOLDOWN to suppress duplicates)
"""

import threading
import time
from datetime import datetime

import cv2
import numpy as np

import crew.tools as tools_module
from alerts.notifier import AlertNotifier
from config import ALERT_COOLDOWN, CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH
from core.database import SecurityDatabase
from core.detector import PersonDetector
from core.zone_manager import ZoneManager
from crew.factory_crew import create_security_crew


class CameraMode:
    def __init__(self):
        self.detector     = PersonDetector()
        self.db           = SecurityDatabase()
        self.notifier     = AlertNotifier()
        self.zone_manager = None          # set once frame size is known
        self.last_alert   = {}            # zone_id → epoch of last alert
        self._crew_busy   = False
        self._crew_lock   = threading.Lock()

    # ── helpers ───────────────────────────────────────────────────────────────

    def _cooldown_ok(self, zone_id: str) -> bool:
        return time.time() - self.last_alert.get(zone_id, 0) > ALERT_COOLDOWN

    def _run_crew(self, event: dict):
        with self._crew_lock:
            self._crew_busy = True
        try:
            create_security_crew(event, mode="camera").kickoff()
        except Exception as exc:
            print(f"[Crew] Error: {exc}")
        finally:
            with self._crew_lock:
                self._crew_busy = False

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

        print("[Camera Mode] Running — press Q to quit.")

        while True:
            ok, frame = cap.read()
            if not ok:
                print("[Camera] Cannot read frame.")
                break

            h, w = frame.shape[:2]

            # One-time zone manager init
            if self.zone_manager is None:
                self.zone_manager = ZoneManager(w, h)
                tools_module.set_dependencies(self.db, self.notifier, self.zone_manager)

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
                            "zone_id"      : zid,
                            "zone_name"    : v["zone_name"],
                            "severity"     : v["severity"],
                            "confidence"   : det["confidence"],
                            "snapshot_path": snap,
                            "timestamp"    : datetime.now().isoformat(),
                        }
                        threading.Thread(target=self._run_crew,
                                         args=(event,), daemon=True).start()

            # ── draw ──────────────────────────────────────────────────────────
            frame = self._draw_zones(frame, self.zone_manager.zone_polygons_px())
            frame = self._draw_detections(frame, detections, violations_map)

            alert_active = any(violations_map.values())
            status_txt   = "!! INTRUSION DETECTED !!" if alert_active else "ALL CLEAR"
            status_col   = (0, 0, 255) if alert_active else (0, 220, 0)
            crew_txt     = "AI: Analysing..." if self._crew_busy else "AI: Ready"

            cv2.putText(frame, status_txt, (10, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_col, 2)
            cv2.putText(frame, f"Persons detected: {len(detections)}", (10, 64),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, crew_txt, (10, 92),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)

            cv2.imshow("Factory Security — Camera Mode", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.db.close()
