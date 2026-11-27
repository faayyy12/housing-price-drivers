"""Browser fixtures for the wake automation using intercepted requests."""

import os
import unittest
from html import escape

from playwright.sync_api import sync_playwright

from streamlit_wake.wake_app import validate_url, visit_app

FIXTURE_URL = "https://fixture.streamlit.app/"
HEADING = "Prices differ by district"
APP = f'<div data-testid="stAppViewContainer"><h2>{HEADING}</h2></div>'


class BrowserChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = sync_playwright().start()
        cls.addClassCleanup(playwright.stop)
        cls.browser = playwright.chromium.launch(
            executable_path=os.getenv("TEST_CHROMIUM") or None,
        )
        cls.addClassCleanup(cls.browser.close)

    def check_page(self, html, *, expected_text=HEADING, hold_seconds=0):
        page = self.browser.new_page()
        self.addCleanup(page.close)
        page.route(
            f"{FIXTURE_URL}**",
            lambda route: route.fulfill(body=html, content_type="text/html"),
        )
        return visit_app(
            page,
            FIXTURE_URL,
            expected_text=expected_text,
            timeout_seconds=1,
            hold_seconds=hold_seconds,
        )

    def test_awake_content(self):
        self.assertFalse(self.check_page(APP)["clicked_wake"])

    def test_wake_button(self):
        html = f"""
            <button onclick="document.body.innerHTML = document.querySelector('template').innerHTML">
                Yes, get this app back up!
            </button>
            <template>{APP}</template>
        """
        self.assertEqual(
            self.check_page(html),
            {"status": "app_content_loaded", "clicked_wake": True},
        )

    def test_expected_heading_in_iframe(self):
        html = f'<iframe srcdoc="{escape(APP, quote=True)}"></iframe>'
        self.assertEqual(self.check_page(html)["status"], "app_content_loaded")

    def test_empty_shell_not_success(self):
        with self.assertRaises(TimeoutError):
            self.check_page('<div data-testid="stAppViewContainer"></div>')

    def test_streamlit_not_found_redirect(self):
        page = self.browser.new_page()
        self.addCleanup(page.close)
        not_found = "https://share.streamlit.io/errors/not_found"
        page.route(
            FIXTURE_URL,
            lambda route: route.fulfill(
                body=f"<script>setTimeout(() => location.replace('{not_found}'), 100)</script>",
                content_type="text/html",
            ),
        )
        page.route(not_found, lambda route: route.fulfill(status=404, body="Unavailable"))
        with self.assertRaisesRegex(RuntimeError, "app is unavailable"):
            visit_app(page, FIXTURE_URL, expected_text=HEADING, timeout_seconds=1)

    def test_wrong_content_not_success(self):
        with self.assertRaises(TimeoutError):
            self.check_page(APP, expected_text="Missing phrase")

    def test_partial_heading_not_success(self):
        with self.assertRaises(TimeoutError):
            self.check_page(APP, expected_text="Prices differ")

    def test_non_heading_text_not_success(self):
        with self.assertRaises(TimeoutError):
            self.check_page(APP.replace("h2>", "p>"))

    def test_error_not_success(self):
        html = APP.replace("</div>", '<div data-testid="stException">Error</div></div>')
        with self.assertRaises(RuntimeError):
            self.check_page(html)

    def test_error_during_hold_not_success(self):
        html = APP + """
            <script>
                setTimeout(() => {
                    document.querySelector('[data-testid="stAppViewContainer"]')
                        .insertAdjacentHTML('beforeend', '<div data-testid="stException">Error</div>');
                }, 200);
            </script>
        """
        with self.assertRaises(RuntimeError):
            self.check_page(html, hold_seconds=1)


class URLChecks(unittest.TestCase):
    def test_public_https_streamlit_only(self):
        self.assertEqual(validate_url(FIXTURE_URL), FIXTURE_URL)
        for url in (
            "http://fixture.streamlit.app/",
            "https://streamlit.app.evil.test/",
            "https://user:pass@fixture.streamlit.app/",
            "https://@fixture.streamlit.app/",
            "https://fixture.streamlit.app:8443/",
            "https://example.com/",
            "",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_url(url)


if __name__ == "__main__":
    unittest.main()
