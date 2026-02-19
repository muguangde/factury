"""
Factory Security System — YOLO + CrewAI
========================================
Usage:
    python main.py --mode camera    # fixed camera (default)
    python main.py --mode robot     # autonomous patrol robot
"""

import argparse


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║          Factory Security System  •  YOLO + CrewAI           ║
║──────────────────────────────────────────────────────────────║
║  Agents:  Vision Analyst | Access Control |                  ║
║           Alert Dispatcher | Patrol Coordinator (robot)      ║
║  LLM:     Qwen via Alibaba Cloud Model Studio (US Virginia)  ║
╚══════════════════════════════════════════════════════════════╝
"""


def main():
    parser = argparse.ArgumentParser(
        description="Factory Security System — YOLO + CrewAI"
    )
    parser.add_argument(
        "--mode",
        choices=["camera", "robot"],
        default="camera",
        help="camera = fixed mount  |  robot = autonomous patrol (default: camera)",
    )
    args = parser.parse_args()

    print(BANNER)
    print(f"  Mode: {args.mode.upper()}\n")

    if args.mode == "camera":
        from modes.camera_mode import CameraMode
        CameraMode().run()
    else:
        from modes.robot_mode import RobotPatroller
        RobotPatroller().run()


if __name__ == "__main__":
    main()
