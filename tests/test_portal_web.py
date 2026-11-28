"""
Tests for the employee portal website (src/portal/app.py): sign-in, first-login
password change, sessions, sign-out and security rules. Runs the real app on
a local port with a temporary database.
"""

import gc
import re
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

import numpy as np
import uvicorn

from src.database import portal_accounts as pa
from src.database.db_manager import AttendanceDatabase
from src.portal.app import COOKIE, create_app


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Browser:
    """Minimal browser: keeps cookies, does not follow redirects."""

    def __init__(self, base):
        self.base = base
        self.jar = CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar), _NoRedirect)

    def request(self, path, data=None, headers=None):
        body = urllib.parse.urlencode(data).encode() if data is not None else None
        req = urllib.request.Request(self.base + path, data=body, headers=headers or {})
        try:
            with self.opener.open(req, timeout=10) as resp:
                return resp.status, dict(resp.headers), resp.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read().decode()

    def get(self, path):
        return self.request(path)

    def post(self, path, data, headers=None):
        return self.request(path, data, headers)

    def csrf(self, path):
        _, _, page = self.get(path)
        return re.search(r'name="csrf" value="([0-9a-f]+)"', page).group(1)

    def cookie(self):
        return next((c.value for c in self.jar if c.name == COOKIE), None)


class PortalCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.path = Path(cls.temp_dir.name) / "portal_web.db"
        cls.db = AttendanceDatabase(db_path=cls.path)
        cls.db.enroll_employee("SYN-1", "Alpha <b>Person</b>", np.ones(512, dtype=np.float32), category="Faculty Member")
        cls.db.enroll_employee("SYN-2", "Bravo Person", np.ones(512, dtype=np.float32), category="Faculty Member")
        cls.accounts = pa.PortalAccounts(cls.db)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cls.server = uvicorn.Server(uvicorn.Config(create_app(str(cls.path)), host="127.0.0.1", port=port,
                                                   log_level="error"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        for _ in range(100):
            if cls.server.started:
                break
            time.sleep(0.05)
        cls.base = f"http://127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        del cls.db, cls.accounts
        gc.collect()
        cls.temp_dir.cleanup()

    def setUp(self):
        for emp in ("SYN-1", "SYN-2"):
            conn = self.db._get_connection()
            try:
                conn.execute("DELETE FROM portal_accounts WHERE employee_id = ?", (emp,))
                conn.execute("DELETE FROM portal_sessions WHERE employee_id = ?", (emp,))
                conn.commit()
            finally:
                conn.close()
        self.browser = Browser(self.base)

    def sign_in_active(self, emp="SYN-1", password="Portal2026x"):
        temp = self.accounts.create(emp)
        self.accounts.change_password(emp, temp, password)
        status, headers, _ = self.browser.post("/login", {"employee_id": emp, "password": password})
        self.assertEqual((status, headers["location"]), (303, "/home"))
        return password


class TestSignIn(PortalCase):
    def test_pages_need_sign_in(self):
        for path in ("/", "/home", "/attendance", "/schedule", "/profile", "/change-password"):
            status, headers, _ = self.browser.get(path)
            self.assertEqual((status, headers["location"]), (303, "/login"), path)
        status, _, page = self.browser.get("/login")
        self.assertEqual(status, 200)
        self.assertIn("Sign in", page)

    def test_wrong_and_unknown_give_the_same_message(self):
        self.accounts.create("SYN-1")
        for emp in ("SYN-1", "NOBODY"):
            status, _, page = self.browser.post("/login", {"employee_id": emp, "password": "wrong"})
            self.assertEqual(status, 200)
            self.assertIn("Wrong Employee ID or password.", page)
        self.assertIsNone(self.browser.cookie())

    def test_first_login_must_change_password(self):
        temp = self.accounts.create("SYN-1")
        status, headers, _ = self.browser.post("/login", {"employee_id": "SYN-1", "password": temp})
        self.assertEqual((status, headers["location"]), (303, "/change-password"))
        cookie = headers["set-cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("samesite=lax", cookie.lower())
        self.assertEqual(self.browser.get("/home")[1]["location"], "/change-password", "blocked until changed")
        csrf = self.browser.csrf("/change-password")
        _, _, page = self.browser.post("/change-password", {"csrf": csrf, "current_password": temp,
                                                            "new_password": "Portal2026x",
                                                            "confirm_password": "Different1x"})
        self.assertIn("do not match", page)
        _, _, page = self.browser.post("/change-password", {"csrf": csrf, "current_password": temp,
                                                            "new_password": "short",
                                                            "confirm_password": "short"})
        self.assertIn("at least 8 characters", page)
        status, headers, _ = self.browser.post("/change-password", {"csrf": csrf, "current_password": temp,
                                                                    "new_password": "Portal2026x",
                                                                    "confirm_password": "Portal2026x"})
        self.assertEqual((status, headers["location"]), (303, "/home?welcome=1"))
        status, _, page = self.browser.get("/home?welcome=1")
        self.assertEqual(status, 200)
        self.assertIn("Your password is set", page)

    def test_names_are_escaped(self):
        self.sign_in_active()
        _, _, page = self.browser.get("/profile")
        self.assertIn("Alpha &lt;b&gt;Person&lt;/b&gt;", page)
        self.assertNotIn("<b>Person</b>", page)

    def test_locked_message(self):
        self.accounts.create("SYN-1")
        for _ in range(pa.MAX_FAILED_ATTEMPTS):
            _, _, page = self.browser.post("/login", {"employee_id": "SYN-1", "password": "wrong"})
        self.assertIn("Too many wrong passwords", page)


class TestSessionsAndSecurity(PortalCase):
    def test_sign_out_ends_the_session(self):
        self.sign_in_active()
        old = self.browser.cookie()
        csrf = self.browser.csrf("/profile")
        status, headers, _ = self.browser.post("/logout", {"csrf": csrf})
        self.assertEqual((status, headers["location"]), (303, "/login"))
        self.assertIsNone(self.accounts.session_employee(old), "token no longer valid on the server")

    def test_reset_and_disable_sign_the_employee_out(self):
        self.sign_in_active()
        self.assertEqual(self.browser.get("/home")[0], 200)
        self.accounts.reset_password("SYN-1", actor="Admin (dashboard)")
        self.assertEqual(self.browser.get("/home")[1]["location"], "/login")
        self.sign_in_active("SYN-2")
        self.accounts.set_disabled("SYN-2", True, actor="Admin (dashboard)")
        self.assertEqual(self.browser.get("/home")[1]["location"], "/login")

    def test_forms_need_csrf_and_same_origin(self):
        self.sign_in_active()
        status, _, _ = self.browser.post("/change-password", {"csrf": "bad", "current_password": "x",
                                                              "new_password": "Portal2026y",
                                                              "confirm_password": "Portal2026y"})
        self.assertEqual(status, 403)
        status, _, _ = self.browser.post("/login", {"employee_id": "SYN-1", "password": "x"},
                                         headers={"Origin": "https://evil.example"})
        self.assertEqual(status, 403)

    def test_changing_password_signs_out_other_devices(self):
        password = self.sign_in_active()
        phone = Browser(self.base)
        phone.post("/login", {"employee_id": "SYN-1", "password": password})
        csrf = self.browser.csrf("/change-password")
        self.browser.post("/change-password", {"csrf": csrf, "current_password": password,
                                               "new_password": "Portal2026y", "confirm_password": "Portal2026y"})
        self.assertEqual(self.browser.get("/home")[0], 200, "this device stays signed in")
        self.assertEqual(phone.get("/home")[1]["location"], "/login", "the other device is signed out")

    def test_security_headers(self):
        _, headers, _ = self.browser.get("/login")
        headers = {k.lower(): v for k, v in headers.items()}
        self.assertEqual(headers["x-frame-options"], "DENY")
        self.assertEqual(headers["x-content-type-options"], "nosniff")
        self.assertIn("default-src 'self'", headers["content-security-policy"])
        self.assertIn("manifest-src 'self'", headers["content-security-policy"])
        self.assertIn("worker-src 'self'", headers["content-security-policy"])
        self.assertEqual(headers["cache-control"], "no-store")


class TestPWA(PortalCase):
    def test_manifest_and_html_tags(self):
        import json

        status, headers, body = self.browser.get("/manifest.webmanifest")
        headers = {k.lower(): v for k, v in headers.items()}
        self.assertEqual(status, 200)
        self.assertIn("application/manifest+json", headers["content-type"])
        manifest = json.loads(body)
        self.assertEqual(manifest["display"], "standalone")
        self.assertEqual(manifest["start_url"], "/home")
        self.assertEqual(manifest["scope"], "/")
        sizes = {(i.get("sizes"), i.get("purpose")) for i in manifest["icons"]}
        self.assertIn(("192x192", "any"), sizes)
        self.assertIn(("512x512", "any"), sizes)
        self.assertIn(("512x512", "maskable"), sizes)

        _, _, login_html = self.browser.get("/login")
        self.assertIn('rel="manifest" href="/manifest.webmanifest"', login_html)
        self.assertIn('src="/static/pwa.js"', login_html)
        self.assertIn('rel="apple-touch-icon" href="/apple-touch-icon.png"', login_html)

    def test_service_worker_and_offline_fallback(self):
        status, headers, sw = self.browser.get("/sw.js")
        headers = {k.lower(): v for k, v in headers.items()}
        self.assertEqual(status, 200)
        self.assertIn("javascript", headers["content-type"])
        self.assertEqual(headers["cache-control"], "no-cache")
        self.assertEqual(headers["service-worker-allowed"], "/")
        self.assertIn('"/offline"', sw)
        # Never pre-cache authenticated employee routes
        for private_route in ('"/home"', '"/attendance"', '"/profile"', '"/schedule"'):
            self.assertNotIn(private_route, sw)

        status_off, _, offline_html = self.browser.get("/offline")
        self.assertEqual(status_off, 200)
        self.assertIn("You're offline", offline_html)
        self.assertNotIn("Alpha", offline_html)

    def test_pwa_icons_are_valid_pngs_with_exact_dimensions(self):
        import struct

        expected = {
            "/icon-192.png": (192, 192),
            "/icon-512.png": (512, 512),
            "/icon-maskable-512.png": (512, 512),
            "/apple-touch-icon.png": (180, 180),
        }
        for path, dims in expected.items():
            with urllib.request.urlopen(self.base + path, timeout=10) as resp:
                self.assertEqual(resp.status, 200, path)
                self.assertEqual(resp.headers.get_content_type(), "image/png", path)
                raw = resp.read()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n", path)
            self.assertEqual(raw[12:16], b"IHDR", path)
            w, h = struct.unpack(">II", raw[16:24])
            self.assertEqual((w, h), dims, path)


if __name__ == "__main__":
    unittest.main()
