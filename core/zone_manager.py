from datetime import datetime
from config import RESTRICTED_ZONES, AUTHORIZED_ZONES


class ZoneManager:
    """Manages restricted zone geometry and access-control rules."""

    def __init__(self, frame_width: int, frame_height: int):
        self.w = frame_width
        self.h = frame_height

    # ── coordinate helpers ────────────────────────────────────────────────────

    def _pct_to_px(self, px: float, py: float):
        return int(px * self.w), int(py * self.h)

    def _px_to_pct(self, x: float, y: float):
        return x / self.w, y / self.h

    # ── geometry ──────────────────────────────────────────────────────────────

    @staticmethod
    def _point_in_polygon(point, polygon):
        """Ray-casting algorithm (works on percentage coordinates)."""
        x, y   = point
        n      = len(polygon)
        inside = False
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if min(p1y, p2y) < y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    # ── public API ────────────────────────────────────────────────────────────

    def get_violations(self, center_px):
        """
        Given a pixel centroid (cx, cy), return all restricted zones
        that contain the point and where access is NOT authorized.
        """
        cx, cy   = center_px
        px, py   = self._px_to_pct(cx, cy)
        violations = []

        for zone_id, zone in RESTRICTED_ZONES.items():
            if self._point_in_polygon((px, py), zone["polygon"]):
                if not self.is_authorized(zone_id):
                    violations.append({
                        "zone_id"  : zone_id,
                        "zone_name": zone["name"],
                        "severity" : zone["severity"],
                    })
        return violations

    def is_authorized(self, zone_id: str) -> bool:
        """True if current time falls within the zone's authorized window."""
        rule = AUTHORIZED_ZONES.get(zone_id)
        if not rule:
            return False
        now    = datetime.now()
        start, end = rule["authorized_hours"]
        return (now.weekday() in rule["authorized_days"]
                and start <= now.hour < end)

    def zone_polygons_px(self):
        """Return zone polygons converted to pixel coordinates for drawing."""
        result = {}
        for zone_id, zone in RESTRICTED_ZONES.items():
            result[zone_id] = {
                **zone,
                "pixels": [self._pct_to_px(px, py) for px, py in zone["polygon"]],
            }
        return result
