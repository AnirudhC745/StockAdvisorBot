"""Manages the local Ollama server's lifecycle from within the app.

Stonks never assumes ownership of an Ollama instance it didn't start --
killing a server the user runs for other tools would be a bad surprise. If
Stonks itself launches Ollama (because the local-LLM news backend needs it
and none was already running), it tracks that child process and quietly
stops it when the app quits. Either way, the user can force-stop Ollama from
Settings regardless of who started it.
"""

import logging
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request

log = logging.getLogger(__name__)

_STARTUP_TIMEOUT = 20  # seconds to wait for a just-launched server to answer


class OllamaManager:
    def __init__(self):
        self._proc = None  # subprocess.Popen, set only if *we* started it

    def is_server_up(self, base_url: str) -> bool:
        try:
            req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags")
            with urllib.request.urlopen(req, timeout=3):
                return True
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def owns_running_server(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, base_url: str) -> bool:
        """Launch `ollama serve` if it isn't already up. Returns True once reachable."""
        if self.is_server_up(base_url):
            return True
        binary = shutil.which("ollama")
        if not binary:
            return False
        try:
            self._proc = subprocess.Popen(
                [binary, "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            log.exception("Failed to launch ollama serve")
            self._proc = None
            return False

        deadline = time.monotonic() + _STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if self.is_server_up(base_url):
                return True
            time.sleep(0.4)
        return False

    def stop_owned(self):
        """Stop Ollama only if this app instance started it (called on app quit)."""
        if not self.owns_running_server():
            return
        self._stop_process(self._proc)
        self._proc = None

    def stop_any(self) -> int:
        """Force-stop Ollama regardless of who started it. Returns how many
        processes were signaled -- used by the Settings 'Stop' button."""
        try:
            out = subprocess.run(
                ["pgrep", "-f", "ollama serve"],
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return 0
        pids = [int(p) for p in out.stdout.split() if p.strip().isdigit()]
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        self._proc = None
        return len(pids)

    @staticmethod
    def _stop_process(proc: subprocess.Popen):
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


# One instance shared by the whole app -- tracks at most one app-launched
# Ollama process for the app's lifetime.
ollama_manager = OllamaManager()
