import sqlite3
from datetime import datetime
from config import DB_PATH


class SecurityDatabase:
    """Thread-safe SQLite store for security events."""

    def __init__(self):
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self._create_tables()

    def _create_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp      TEXT    NOT NULL,
                zone_id        TEXT    NOT NULL,
                zone_name      TEXT    NOT NULL,
                severity       TEXT    NOT NULL,
                confidence     REAL    NOT NULL,
                snapshot_path  TEXT,
                robot_position TEXT,
                alert_message  TEXT,
                mode           TEXT    NOT NULL DEFAULT 'camera'
            )
        """)
        self.conn.commit()

    def log_event(self, zone_id, zone_name, severity, confidence,
                  snapshot_path=None, robot_position=None,
                  alert_message=None, mode="camera"):
        ts = datetime.now().isoformat()
        self.conn.execute("""
            INSERT INTO events
                (timestamp, zone_id, zone_name, severity, confidence,
                 snapshot_path, robot_position, alert_message, mode)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (ts, zone_id, zone_name, severity, confidence,
              snapshot_path, robot_position, alert_message, mode))
        self.conn.commit()
        return ts

    def recent_events(self, limit=10):
        cur = self.conn.execute(
            "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (limit,))
        return cur.fetchall()

    def close(self):
        self.conn.close()
