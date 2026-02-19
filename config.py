# ─── Alibaba Cloud Model Studio (US Virginia) ─────────────────────────────────
QWEN_API_KEY  = "sk-61dfae115e174214a427725d7b04abcf"
QWEN_BASE_URL = "https://dashscope-us.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL    = "qwen-plus"          # qwen-turbo (faster) | qwen-max (smarter)

# ─── YOLO ─────────────────────────────────────────────────────────────────────
YOLO_MODEL           = "yolov8n.pt"  # nano=fastest; yolov8s/m.pt = more accurate
CONFIDENCE_THRESHOLD = 0.50
PERSON_CLASS_ID      = 0             # COCO class index for "person"

# ─── Camera ───────────────────────────────────────────────────────────────────
CAMERA_INDEX  = 0
FRAME_WIDTH   = 1280
FRAME_HEIGHT  = 720

# ─── Alert cooldown (seconds) — prevents duplicate alerts per zone ─────────────
ALERT_COOLDOWN = 30

# ─── Database & snapshots ─────────────────────────────────────────────────────
DB_PATH      = "security_events.db"
SNAPSHOT_DIR = "snapshots"

# ─── Webhook (optional) ───────────────────────────────────────────────────────
ALERT_WEBHOOK_URL = ""   # e.g. Slack/Teams incoming webhook URL

# ─── Restricted zones ─────────────────────────────────────────────────────────
# Polygons defined as (x%, y%) fractions of the frame (0.0 – 1.0).
# color is BGR for OpenCV drawing.
RESTRICTED_ZONES = {
    "zone_server": {
        "name"    : "Server Room Entrance",
        "polygon" : [(0.05, 0.05), (0.38, 0.05), (0.38, 0.50), (0.05, 0.50)],
        "severity": "HIGH",
        "color"   : (0, 60, 255),
    },
    "zone_chem": {
        "name"    : "Chemical Storage",
        "polygon" : [(0.62, 0.15), (0.95, 0.15), (0.95, 0.82), (0.62, 0.82)],
        "severity": "CRITICAL",
        "color"   : (0, 0, 180),
    },
    "zone_equip": {
        "name"    : "Heavy Equipment Zone",
        "polygon" : [(0.28, 0.60), (0.72, 0.60), (0.72, 0.97), (0.28, 0.97)],
        "severity": "MEDIUM",
        "color"   : (0, 140, 255),
    },
}

# ─── Access control rules ─────────────────────────────────────────────────────
# Zones listed here allow access during the specified hours/weekdays.
# Zones NOT listed here are NEVER authorized.
AUTHORIZED_ZONES = {
    "zone_equip": {
        "authorized_hours": (8, 18),          # 08:00–18:00
        "authorized_days" : [0, 1, 2, 3, 4],  # Mon–Fri
    },
}

# ─── Robot patrol waypoints ───────────────────────────────────────────────────
# Expressed as (x%, y%) fractions of the frame/map.
PATROL_WAYPOINTS = [
    {"id": 1, "x": 0.10, "y": 0.50, "covers": ["zone_server"]},
    {"id": 2, "x": 0.50, "y": 0.25, "covers": []},
    {"id": 3, "x": 0.80, "y": 0.50, "covers": ["zone_chem"]},
    {"id": 4, "x": 0.50, "y": 0.80, "covers": ["zone_equip"]},
]
