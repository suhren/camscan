"""
Smoke test that verifies the application can start without errors.

This is an integration test that requires a display (tkinter), so it is
deselected in the normal CI test run. Run it separately with a virtual
display, e.g.:

    xvfb-run uv run -m pytest -m integration
"""

import pytest


@pytest.mark.integration
def test_app_starts() -> None:
    """Create the main application window, process pending events, and destroy it."""
    from camscan.app import CamScanApp

    app = CamScanApp()
    # Process pending events so widget creation and initial layout are exercised
    app.update()
    app.update_idletasks()
    app.destroy()
