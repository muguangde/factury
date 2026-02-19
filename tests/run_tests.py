"""
Master test runner.
────────────────────
1. Generate test videos (camera + robot)
2. Run camera-mode test  → collect events + crew outputs
3. Run robot-mode test   → collect events + crew outputs
4. Print structured analysis report
5. Show summary from SQLite DB
"""

import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.generate_test_video import generate_camera_video, generate_robot_video
from tests.test_camera import run_camera_test
from tests.test_robot import run_robot_test
from core.database import SecurityDatabase


# ── helpers ───────────────────────────────────────────────────────────────────

SEV_EMOJI = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}

def _divider(title="", width=62):
    if title:
        pad = (width - len(title) - 2) // 2
        print("─" * pad + f" {title} " + "─" * pad)
    else:
        print("─" * width)

def _extract_verdict(crew_output: str) -> str:
    if not crew_output:
        return "N/A"
    if "UNAUTHORIZED" in crew_output.upper():
        return "UNAUTHORIZED ⛔"
    if "AUTHORIZED" in crew_output.upper():
        return "AUTHORIZED ✅"
    return "UNKNOWN"

def _extract_patrol_recommendation(crew_output: str) -> str:
    """Pull waypoint recommendation lines from crew output."""
    if not crew_output:
        return "N/A"
    lines = crew_output.split("\n")
    wp_lines = [l.strip() for l in lines if "WP" in l or "waypoint" in l.lower()]
    return " | ".join(wp_lines[:3]) if wp_lines else crew_output[:120] + "…"


def print_report(mode: str, events: list, db_events: list):
    print()
    _divider(f" {mode.upper()} MODE — ANALYSIS REPORT ", width=66)

    if not events:
        print("  No intrusion events detected.")
        _divider()
        return

    total_alerts = len(events)
    zones_hit    = {}
    for e in events:
        zones_hit.setdefault(e["zone_id"], []).append(e)

    print(f"\n  Total intrusion events detected : {total_alerts}")
    print(f"  Unique zones breached           : {len(zones_hit)}")
    print()

    for zone_id, zone_events in zones_hit.items():
        e        = zone_events[0]
        sev_icon = SEV_EMOJI.get(e["severity"], "•")
        verdict  = _extract_verdict(e.get("crew_output", ""))

        _divider(f"Zone: {e['zone_name']}")
        print(f"  Zone ID       : {zone_id}")
        print(f"  Severity      : {sev_icon} {e['severity']}")
        print(f"  Detected at   : t = {e['time_sec']}s  (frame {e['frame']})")
        print(f"  Confidence    : {e['confidence']:.0%}")
        print(f"  Auth verdict  : {verdict}")
        if mode == "robot":
            print(f"  Robot position: {e.get('robot_position', 'N/A')}")

        # Crew output summary
        crew_out = e.get("crew_output") or ""
        if crew_out and "[Crew error]" not in crew_out:
            # Show first 300 chars of final crew output
            summary = crew_out.strip()[:300].replace("\n", " ")
            print(f"\n  AI Analysis (summary):")
            print(f"  {summary}…")

        if mode == "robot":
            patrol_rec = _extract_patrol_recommendation(crew_out)
            print(f"\n  Patrol recommendation: {patrol_rec}")

        print(f"  Snapshot      : {e.get('snapshot_path', 'N/A')}")
        print()

    # DB summary
    _divider("Database Log")
    print(f"  {'ID':<4} {'Timestamp':<22} {'Zone':<28} {'Sev':<10} {'Conf':<6} Mode")
    print(f"  {'─'*4} {'─'*22} {'─'*28} {'─'*10} {'─'*6} {'─'*6}")
    for row in db_events:
        row_id, ts, zid, zname, sev, conf, snap, rpos, msg, mode_db = row
        print(f"  {row_id:<4} {ts[:19]:<22} {zname:<28} {sev:<10} {conf:<6.0%} {mode_db}")
    print()
    _divider()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║        Factory Security — Full Test Suite                    ║
║        YOLO (mocked)  +  CrewAI  +  Qwen LLM                ║
╚══════════════════════════════════════════════════════════════╝
""")

    db = SecurityDatabase()

    # ── Step 1: generate videos ───────────────────────────────────────────────
    _divider("Step 1 — Generating test videos")
    t0 = time.time()
    generate_camera_video()
    generate_robot_video()
    print(f"Videos generated in {time.time()-t0:.1f}s\n")

    # ── Step 2: camera mode test ──────────────────────────────────────────────
    _divider("Step 2 — Running camera mode test")
    t1 = time.time()
    camera_events = run_camera_test(db)
    cam_duration  = time.time() - t1
    print(f"\nCamera test completed in {cam_duration:.1f}s")

    # ── Step 3: robot mode test ───────────────────────────────────────────────
    _divider("Step 3 — Running robot mode test")
    t2 = time.time()
    robot_events  = run_robot_test(db)
    robot_duration = time.time() - t2
    print(f"\nRobot test completed in {robot_duration:.1f}s")

    # ── Step 4: reports ───────────────────────────────────────────────────────
    cam_db_rows   = [r for r in db.recent_events(50) if r[9] == "camera"]
    robot_db_rows = [r for r in db.recent_events(50) if r[9] == "robot"]

    print_report("camera", camera_events, cam_db_rows)
    print_report("robot",  robot_events,  robot_db_rows)

    # ── Step 5: final summary ─────────────────────────────────────────────────
    _divider("FINAL SUMMARY", width=66)
    print(f"  Camera mode : {len(camera_events)} alert(s)  |  "
          f"output → tests/outputs/output_camera.mp4")
    print(f"  Robot mode  : {len(robot_events)} alert(s)  |  "
          f"output → tests/outputs/output_robot.mp4")
    print(f"  Total time  : {time.time()-t0:.1f}s")
    print(f"  DB path     : security_events.db")
    _divider(width=66)

    db.close()


if __name__ == "__main__":
    main()
