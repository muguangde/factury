from ultralytics import YOLO
from config import YOLO_MODEL, CONFIDENCE_THRESHOLD, PERSON_CLASS_ID


class PersonDetector:
    """Wraps YOLOv8 to return only 'person' detections."""

    def __init__(self):
        print(f"[Detector] Loading {YOLO_MODEL} …")
        self.model = YOLO(YOLO_MODEL)
        print("[Detector] Model ready.")

    def detect(self, frame):
        """
        Run inference on a BGR frame.

        Returns a list of dicts:
            bbox       : (x1, y1, x2, y2) in pixels
            center     : (cx, cy) centroid in pixels
            confidence : float 0–1
        """
        results = self.model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])

            if cls != PERSON_CLASS_ID or conf < CONFIDENCE_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({
                "bbox"      : (x1, y1, x2, y2),
                "center"    : ((x1 + x2) / 2, (y1 + y2) / 2),
                "confidence": conf,
            })

        return detections
