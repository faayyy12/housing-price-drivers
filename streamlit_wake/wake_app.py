"""Visit a public Streamlit app and use its normal wake button when present."""

import argparse
import json
import os
import re
import sys
import time
from urllib.parse import urlsplit

from playwright.sync_api import Error, sync_playwright

WAKE_BUTTON = re.compile(r"^Yes, get this app back up!?$", re.IGNORECASE)


def validate_url(value):
    parts = urlsplit(value)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or not parts.hostname.endswith(".streamlit.app")
        or parts.username is not None
        or parts.password is not None
        or parts.port not in (None, 443)
    ):
        raise ValueError("Set STREAMLIT_URL to the HTTPS URL of your public *.streamlit.app app.")
    return value


def content_frame(page, expected_text):
    for frame in page.frames:
        container = frame.get_by_test_id("stAppViewContainer").filter(visible=True)
        try:
            if container.get_by_test_id("stException").filter(visible=True).first.is_visible():
                raise RuntimeError("Streamlit is displaying an application exception.")
            heading = container.get_by_role("heading", name=expected_text, exact=True)
            if heading.filter(visible=True).first.is_visible():
                return frame
        except Error:
            # A frame can navigate or detach during a cold start.
            continue
    return None


def visit_app(page, url, *, expected_text, timeout_seconds=240, hold_seconds=20):
    """Wait for the configured heading and confirm it stays visible."""
    expected_text = expected_text.strip()
    if not expected_text:
        raise ValueError("Set APP_EXPECTED_TEXT to a unique heading displayed by the app.")

    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    deadline = time.monotonic() + timeout_seconds
    clicked_wake = False
    ready_frame = None
    ready_since = None

    while ready_since is not None or time.monotonic() < deadline:
        destination = urlsplit(page.url)
        if (
            destination.hostname == "share.streamlit.io"
            and destination.path.rstrip("/") == "/errors/not_found"
        ):
            raise RuntimeError(
                "Streamlit says the app is unavailable. Check STREAMLIT_URL and the app's public visibility."
            )

        if not clicked_wake:
            for frame in page.frames:
                button = frame.get_by_role("button", name=WAKE_BUTTON).filter(visible=True).first
                try:
                    if button.is_visible():
                        button.click(timeout=5000)
                        clicked_wake = True
                        print("Requested wake-up through the page button.", flush=True)
                        break
                except Error:
                    continue

        frame = content_frame(page, expected_text)
        now = time.monotonic()
        if frame is None:
            ready_since = None
        elif frame is not ready_frame or ready_since is None:
            if now >= deadline:
                break
            ready_since = now
        ready_frame = frame

        if ready_since is not None and now - ready_since >= hold_seconds:
            return {"status": "app_content_loaded", "clicked_wake": clicked_wake}
        page.wait_for_timeout(500)

    raise TimeoutError(f"Timed out confirming the Streamlit heading {expected_text!r}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("STREAMLIT_URL", ""))
    parser.add_argument("--expected-text", default=os.getenv("APP_EXPECTED_TEXT", ""))
    parser.add_argument("--timeout-seconds", type=int, default=240)
    parser.add_argument("--hold-seconds", type=int, default=20)
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()
    try:
        url = validate_url(args.url)
        if not args.expected_text.strip():
            raise ValueError("Set APP_EXPECTED_TEXT to a unique heading displayed by the app.")
        if args.timeout_seconds <= 0 or args.hold_seconds < 0:
            raise ValueError("Timeout must be positive. Hold time cannot be negative.")

        with sync_playwright() as playwright:
            with playwright.chromium.launch(headless=not args.headed) as browser:
                result = visit_app(
                    browser.new_page(),
                    url,
                    expected_text=args.expected_text,
                    timeout_seconds=args.timeout_seconds,
                    hold_seconds=args.hold_seconds,
                )
        print(json.dumps(result), flush=True)
        return 0
    except (ValueError, RuntimeError, TimeoutError, Error) as exc:
        print(f"Wake check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
