"""
MockDetector — replaces YOLOv8 with scripted person detections.

Detections are defined as frame ranges with percentage-coordinate centroids
that match the animated person's position in the generated test videos.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Each entry: (frame_start, frame_end, cx_pct, cy_pct, confidence)
# Positions match PERSON_KEYFRAMES in generate_test_video.py
SCRIPTED_DETECTIONS = [
    # ── Scenario 1: Server Room (HIGH) — frames 40–110 ───────────────────────
    (40,  110, 0.22, 0.28, 0.91),

    # ── Scenario 2: Chemical Storage (CRITICAL) — frames 190–260 ─────────────
    (190, 260, 0.78, 0.48, 0.88),

    # ── Scenario 3: Equipment Zone (MEDIUM / may be AUTHORIZED) — 340–400 ────
    (340, 400, 0.50, 0.78, 0.85),
]

# Extra robot-mode scenario: person near server zone while robot is at WP3
ROBOT_EXTRA_DETECTIONS = [
    (450, 490, 0.22, 0.28, 0.79),   # Scenario 4: second server room breach
]


class MockDetector:
    """
    Drop-in replacement for core.detector.PersonDetector.
    Ignores the actual frame content and returns scripted detections.
    """

    def __init__(self, frame_width: int, frame_height: int,
                 extra: bool = False):
        self.w           = frame_width
        self.h           = frame_height
        self.frame_count = 0
        detections       = list(SCRIPTED_DETECTIONS)
        if extra:
            detections += ROBOT_EXTRA_DETECTIONS
        self._detections = detections
        print(f"[MockDetector] Loaded {len(self._detections)} scripted scenarios.")

    def detect(self, frame):
        f = self.frame_count
        self.frame_count += 1
        results = []
        for (fs, fe, cx_pct, cy_pct, conf) in self._detections:
            if fs <= f <= fe:
                cx = cx_pct * self.w
                cy = cy_pct * self.h
                bw, bh = 60, 130      # realistic bounding-box size
                x1 = int(cx - bw / 2)
                y1 = int(cy - bh / 2)
                x2 = int(cx + bw / 2)
                y2 = int(cy + bh / 2)
                results.append({
                    "bbox"      : (x1, y1, x2, y2),
                    "center"    : (cx, cy),
                    "confidence": conf,
                })
        return results
