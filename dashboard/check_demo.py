"""Render all seven views against the class release with no live service."""
import os
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().with_name("app.py")
PAGES = ("Radar", "Tool explorer", "Research evidence", "Methods lab",
         "Evaluation", "Data spine", "Monitoring")


def check():
    # A developer's deployment settings must never redirect this test to c2.
    with patch.dict(os.environ, {"RADAR_OFFLINE_DEMO": "1", "RADAR_WEB_ROOT": ""}):
        app = AppTest.from_file(str(APP), default_timeout=60).run()
        if app.exception or app.error:
            raise RuntimeError(f"Demo startup failed: {app.exception or app.error}")
        if tuple(app.radio(key="navigation").options) != PAGES:
            raise AssertionError("The integrated seven-page demo did not load")
        for page in PAGES:
            app.radio(key="navigation").set_value(page).run()
            if app.exception or app.error:
                raise RuntimeError(f"{page} failed: {app.exception or app.error}")
            if not any("Offline demo" in item.value for item in app.caption):
                raise AssertionError(f"{page} is missing its saved-data label")
            if any(item.label in {"Check for updates", "Refresh monitoring"} for item in app.button):
                raise AssertionError(f"{page} exposes live refresh in offline mode")
            if not app.dataframe:
                raise AssertionError(f"{page} has no data to display")
            if page == "Monitoring" and not any(item.label == "Recorded pipeline status" for item in app.metric):
                raise AssertionError("Missing recorded health status")
            print(f"PASS  {page} ({len(app.dataframe)} tables, {len(app.metric)} metrics)")


if __name__ == "__main__":
    check()
