"""macOS native notifications, plus in-app alert history handled by storage."""

import logging
import subprocess

log = logging.getLogger(__name__)


def _escape_applescript(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def send_macos_notification(title: str, message: str, subtitle: str = "") -> None:
    script = (
        f'display notification "{_escape_applescript(message)}" '
        f'with title "{_escape_applescript(title)}"'
    )
    if subtitle:
        script += f' subtitle "{_escape_applescript(subtitle)}"'

    try:
        subprocess.run(
            ["osascript", "-e", script],
            check=True,
            capture_output=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        log.exception("Failed to send macOS notification")
