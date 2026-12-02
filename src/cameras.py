"""
Find the webcams this PC can open and choose which one the attendance
scanner uses (cameras.bat).

Each working camera is shown in a preview window labelled with its number, so
you can tell which physical camera is which, then you type the number the
scanner should use. The choice is saved in data/scanner_camera.txt (ignored by
git) and used by attendance.bat / app_scanner.py. DCCP_CAMERA_INDEX and
--camera still override it.

The dashboard's enrollment camera is chosen in the web browser instead (the
camera icon in the address bar), because the browser opens that camera.

Windows usually lets only one program use a camera at a time, so close the
scanner (and other apps using a camera) before running this.

Command line:
    python -m src.cameras              list, preview each camera, then choose
    python -m src.cameras --list       list only (no windows, no question)
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")  # no errors printed for camera numbers that do not exist

import cv2  # noqa: E402

CHOICE_FILE = Path(__file__).resolve().parent.parent / "data" / "scanner_camera.txt"
MAX_INDEX = 6  # camera numbers 0-5 are checked
PREVIEW_SECONDS = 20


def open_camera(index: int):
    """
    On Windows, Media Foundation only: that is how the scanner numbers real
    webcams. Other backends also list virtual cameras (for example OBS Virtual
    Camera) under extra numbers, which would only show an empty picture.
    """
    if os.name == "nt":
        return cv2.VideoCapture(index, cv2.CAP_MSMF)
    return cv2.VideoCapture(index)


def probe(index: int, opener: Callable = open_camera) -> Optional[dict]:
    """Opens camera `index` the same way the scanner does; returns its details if it gives a picture."""
    cap = opener(index)
    try:
        if not cap.isOpened():
            return None
        for _ in range(5):  # some cameras return a few empty frames first
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "size", 0):
                try:
                    backend = str(cap.getBackendName())
                except Exception:
                    backend = "unknown"
                return {"index": index, "width": frame.shape[1], "height": frame.shape[0], "backend": backend}
        return None
    finally:
        cap.release()


def find_cameras(max_index: int = MAX_INDEX, opener: Callable = open_camera) -> List[dict]:
    return [c for c in (probe(i, opener) for i in range(max_index)) if c]


def windows_camera_names() -> List[str]:
    """Names of the cameras Windows has connected (for reference; their order may differ from the numbers)."""
    if os.name != "nt":
        return []
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-PnpDevice -PresentOnly -Class Camera,Image -ErrorAction SilentlyContinue | "
             "ForEach-Object { $_.FriendlyName }"],
            capture_output=True, text=True, timeout=15)
        return [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def read_choice(path: Optional[Path] = None) -> Optional[str]:
    """The saved camera number as text, or None."""
    try:
        text = Path(path or CHOICE_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text if text.isdigit() else None


def save_choice(index: int, path: Optional[Path] = None) -> None:
    path = Path(path or CHOICE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{int(index)}\n", encoding="utf-8")


def preview(index: int, seconds: float = PREVIEW_SECONDS) -> None:
    """Shows camera `index` with its number until a key is pressed (or `seconds` pass)."""
    cap = open_camera(index)
    title = f"Camera {index} - press any key for the next one"
    try:
        end = time.time() + seconds
        while time.time() < end:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            for color, width in (((0, 0, 0), 6), ((0, 255, 255), 2)):
                cv2.putText(frame, f"Camera {index}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, width)
            cv2.imshow(title, frame)
            if cv2.waitKey(30) != -1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _print_tips() -> None:
    print("  - Close the attendance scanner and any other app using a camera, then try again.")
    print("  - Check Device Manager > Cameras: each webcam should be listed there.")
    print("  - Two USB webcams on the same port group or hub may not both work; use ports on")
    print("    different sides of the PC (for example one at the back, one at the front).")
    print("  - Windows Settings > Privacy & security > Camera: allow desktop apps to use the camera.")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Find webcams and choose the attendance scanner's camera.")
    parser.add_argument("--list", action="store_true", help="List cameras only; no preview and no question.")
    args = parser.parse_args(argv)

    names = windows_camera_names()
    if names:
        print("Cameras connected to Windows:")
        for name in names:
            print(f"  - {name}")
        print()
    print("Checking camera numbers 0-%d (this can take up to a minute)..." % (MAX_INDEX - 1))
    cameras = find_cameras()
    current = os.getenv("DCCP_CAMERA_INDEX") or read_choice() or "0"
    if not cameras:
        print("No camera could be opened.")
        _print_tips()
        return 1
    for c in cameras:
        mark = "  <- scanner uses this now" if str(c["index"]) == current else ""
        print(f"  Camera {c['index']}: {c['width']}x{c['height']} ({c['backend']}){mark}")
    if len(names) > len(cameras):
        print(f"\nWindows has {len(names)} camera(s) but only {len(cameras)} could be opened:")
        _print_tips()
    if args.list:
        return 0

    print("\nA window shows each camera with its number. Press any key in it to go to the next one.")
    for c in cameras:
        preview(c["index"])

    valid = {str(c["index"]) for c in cameras}
    while True:
        answer = input(f"\nCamera number for the attendance scanner (Enter keeps {current}): ").strip()
        if answer == "":
            print(f"Kept camera {current}.")
            break
        if answer in valid:
            save_choice(int(answer))
            print(f"Saved. attendance.bat will use camera {answer}.")
            break
        print(f"Type one of: {', '.join(sorted(valid))}")
    if os.getenv("DCCP_CAMERA_INDEX"):
        print("Note: DCCP_CAMERA_INDEX is set in this window and overrides the saved choice.")
    print("\nFor the dashboard (enrolling faces), choose the other camera in the browser:")
    print("click the camera icon in the address bar on the Enroll page, pick the camera, then reload.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
