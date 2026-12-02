"""Camera picker (src/cameras.py) and the scanner using the saved camera. No real camera is opened."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import app_scanner
from src import cameras
from tests.test_scanner_safety import ScannerHarness

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class FakeCamera:
    def __init__(self, works, frames=None):
        self.works, self.frames, self.released = works, list(frames or []), False

    def isOpened(self):
        return self.works

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (True, FRAME)

    def getBackendName(self):
        return "MSMF"

    def release(self):
        self.released = True


class TestFindCameras(unittest.TestCase):
    def test_lists_only_cameras_that_give_a_picture(self):
        opened = {}

        def opener(i):
            # 0 works, 1 is missing, 2 opens but only gives empty frames, 3 needs a few frames to warm up.
            cam = {0: FakeCamera(True), 2: FakeCamera(True, [None] * 10),
                   3: FakeCamera(True, [None, None])}.get(i, FakeCamera(False))
            if i == 2:
                cam.read = lambda: (False, None)
            opened[i] = cam
            return cam

        found = cameras.find_cameras(max_index=5, opener=opener)
        self.assertEqual([c["index"] for c in found], [0, 3])
        self.assertEqual((found[0]["width"], found[0]["height"], found[0]["backend"]), (640, 480, "MSMF"))
        self.assertTrue(all(c.released for c in opened.values()), "every camera is released again")


class TestSavedChoice(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file = Path(self.temp_dir.name) / "data" / "scanner_camera.txt"
        patcher = mock.patch.object(cameras, "CHOICE_FILE", self.file)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def test_save_and_read(self):
        self.assertIsNone(cameras.read_choice())
        cameras.save_choice(1)
        self.assertEqual(cameras.read_choice(), "1")
        self.file.write_text("not a number", encoding="utf-8")
        self.assertIsNone(cameras.read_choice(), "a damaged file is ignored")

    def run_scanner(self, env):
        h = ScannerHarness([ord("q")])
        video_capture = mock.Mock(return_value=h.capture)
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(app_scanner.cv2, "VideoCapture", video_capture):
            if "DCCP_CAMERA_INDEX" not in env:
                os.environ.pop("DCCP_CAMERA_INDEX", None)
            with mock.patch.object(app_scanner, "AttendanceDatabase", return_value=h.db), \
                    mock.patch.object(app_scanner, "PassiveLivenessEngine", return_value=h.liveness), \
                    mock.patch.object(app_scanner, "FaceRecognitionEngine", return_value=h.recognition), \
                    mock.patch.object(app_scanner.cv2, "imshow"), \
                    mock.patch.object(app_scanner.cv2, "destroyAllWindows"), \
                    mock.patch.object(app_scanner.cv2, "waitKey", side_effect=h._wait_key):
                app_scanner.run_attendance_scanner(process_interval=float("inf"))
        return video_capture.call_args[0][0]

    def test_scanner_uses_saved_camera_unless_overridden(self):
        self.assertEqual(self.run_scanner({}), 0, "nothing saved: camera 0")
        cameras.save_choice(1)
        self.assertEqual(self.run_scanner({}), 1, "the camera chosen in cameras.bat")
        self.assertEqual(self.run_scanner({"DCCP_CAMERA_INDEX": "2"}), 2, "DCCP_CAMERA_INDEX still wins")


class TestMain(unittest.TestCase):
    def test_list_only_and_no_cameras(self):
        with mock.patch.object(cameras, "windows_camera_names", return_value=["Webcam A"]), \
                mock.patch.object(cameras, "find_cameras", return_value=[]), \
                mock.patch("builtins.print"):
            self.assertEqual(cameras.main(["--list"]), 1)
        with mock.patch.object(cameras, "windows_camera_names", return_value=[]), \
                mock.patch.object(cameras, "find_cameras",
                                  return_value=[{"index": 0, "width": 640, "height": 480, "backend": "MSMF"}]), \
                mock.patch.object(cameras, "preview") as preview, \
                mock.patch("builtins.input") as ask, mock.patch("builtins.print"):
            self.assertEqual(cameras.main(["--list"]), 0)
        preview.assert_not_called()
        ask.assert_not_called()

    def test_choose_saves_only_a_listed_camera(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(cameras, "CHOICE_FILE", Path(d) / "c.txt"), \
                mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(cameras, "windows_camera_names", return_value=[]), \
                mock.patch.object(cameras, "find_cameras", return_value=[
                    {"index": 0, "width": 640, "height": 480, "backend": "MSMF"},
                    {"index": 1, "width": 640, "height": 480, "backend": "MSMF"}]), \
                mock.patch.object(cameras, "preview"), \
                mock.patch("builtins.input", side_effect=["7", "1"]), mock.patch("builtins.print"):
            os.environ.pop("DCCP_CAMERA_INDEX", None)
            self.assertEqual(cameras.main([]), 0)
            self.assertEqual(cameras.read_choice(), "1")


if __name__ == "__main__":
    unittest.main()
