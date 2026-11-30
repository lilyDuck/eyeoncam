# ============================================
#  EYEONCAM - Cloudflare Tunnel helper
#  EYEONCAM - Smart Surveillance System
# ============================================
#  Small wrapper around tools/bin/cloudflared.exe so the Streamlit admin
#  panel can start, inspect and stop a tunnel without a terminal.
#
#  Two modes are supported:
#    * quick  -> temporary https://<random>.trycloudflare.com URL (no login,
#                no auth, public - use only for a short test)
#    * named  -> permanent hostname from config.yml, after
#                `cloudflared tunnel login` + `tunnel create` (see CLOUDFLARE.md)
# ============================================

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "tools" / "bin" / "cloudflared.exe"

LOG_DIR = Path(os.environ.get("TEMP", str(ROOT))) / "eyeoncam"
LOG_FILE = LOG_DIR / "tunnel.log"
PID_FILE = LOG_DIR / "tunnel.pid"

ADMIN_TARGET = "http://127.0.0.1:8501"
METRICS = "127.0.0.1:20241"

QUICK_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
NAMED_URL_RE = re.compile(r"https://[a-z0-9.-]+\.(?!trycloudflare)[a-z]{2,}")


# ── Environment ─────────────────────────────────────
def binary_path() -> str | None:
    """Return the cloudflared executable path, or None if unavailable."""
    if BINARY.is_file():
        return str(BINARY)
    from shutil import which

    return which("cloudflared")


def is_installed() -> bool:
    return binary_path() is not None


def is_logged_in() -> bool:
    cert = Path(os.environ.get("USERPROFILE", "")) / ".cloudflared" / "cert.pem"
    return cert.is_file()


def config_path() -> Path:
    return Path(os.environ.get("USERPROFILE", "")) / ".cloudflared" / "config.yml"


def named_tunnel_name() -> str | None:
    """Best-effort read of `tunnel:` from config.yml."""
    cfg = config_path()
    if not cfg.is_file():
        return None
    try:
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip().startswith("tunnel:"):
                value = line.split(":", 1)[1].strip().strip("\"'")
                return value or None
    except OSError:
        pass
    return None


# ── Process handling ────────────────────────────────
def _read_pid() -> int | None:
    try:
        pid = int(PID_FILE.read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if _pid_alive(pid) else None


def _pid_alive(pid: int) -> bool:
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "cloudflared" in out.lower()


def is_running() -> bool:
    return _read_pid() is not None


def pid() -> int | None:
    return _read_pid()


def log_tail(lines: int = 25) -> str:
    if not LOG_FILE.is_file():
        return ""
    try:
        text = LOG_FILE.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def public_url() -> str | None:
    """Last public URL found in the tunnel log."""
    if not LOG_FILE.is_file():
        return None
    try:
        text = LOG_FILE.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    quick = QUICK_URL_RE.findall(text)
    if quick:
        return quick[-1]
    return None


def wait_for_url(timeout: float = 25.0) -> str | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        url = public_url()
        if url:
            return url
        if not is_running():
            # The process may have died immediately (bad args, no network).
            time.sleep(0.5)
            if not is_running():
                return None
        time.sleep(0.5)
    return None


# ── Lifecycle ───────────────────────────────────────
def start_quick(target: str = ADMIN_TARGET) -> tuple[bool, str]:
    """Start a temporary trycloudflare tunnel to `target`."""
    exe = binary_path()
    if not exe:
        return False, "cloudflared is not installed."
    if is_running():
        return False, "A tunnel is already running."

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        LOG_FILE.write_text("", encoding="utf-8")
    except OSError:
        pass

    args = [
        exe,
        "tunnel",
        "--url",
        target,
        "--no-autoupdate",
        "--metrics",
        METRICS,
        "--protocol",
        "http2",
    ]

    flags = 0
    flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
    flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    try:
        with LOG_FILE.open("ab") as handle:
            process = subprocess.Popen(
                args,
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=str(ROOT),
                creationflags=flags,
            )
    except OSError as exc:
        return False, f"Could not start cloudflared: {exc}"

    try:
        PID_FILE.write_text(str(process.pid), encoding="utf-8")
    except OSError:
        pass

    url = wait_for_url()
    if url:
        return True, url
    if not is_running():
        return False, "cloudflared exited immediately. Check the log below."
    return True, "Tunnel is starting; the URL will appear in the log shortly."


def start_named(target: str | None = None) -> tuple[bool, str]:
    """Run the named tunnel from config.yml."""
    exe = binary_path()
    if not exe:
        return False, "cloudflared is not installed."
    if not is_logged_in():
        return False, "Not logged in. Run `cloudflared tunnel login` once."
    name = named_tunnel_name()
    if not name:
        return False, "No `tunnel:` entry found in ~/.cloudflared/config.yml."
    if is_running():
        return False, "A tunnel is already running."

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        LOG_FILE.write_text("", encoding="utf-8")
    except OSError:
        pass

    args = [exe, "tunnel", "run", name, "--no-autoupdate", "--metrics", METRICS]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )

    try:
        with LOG_FILE.open("ab") as handle:
            process = subprocess.Popen(
                args,
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=str(ROOT),
                creationflags=flags,
            )
    except OSError as exc:
        return False, f"Could not start cloudflared: {exc}"

    try:
        PID_FILE.write_text(str(process.pid), encoding="utf-8")
    except OSError:
        pass

    time.sleep(2.0)
    if not is_running():
        return False, "cloudflared exited immediately. Check the log below."
    return True, f"Named tunnel '{name}' is running."


def stop() -> tuple[bool, str]:
    pid_value = _read_pid()
    if pid_value is None:
        _cleanup_pid()
        return False, "No tunnel is running."
    try:
        subprocess.run(
            ["taskkill", "/PID", str(pid_value), "/T", "/F"],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Could not stop cloudflared: {exc}"
    _cleanup_pid()
    return True, "Tunnel stopped."


def _cleanup_pid() -> None:
    try:
        PID_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def status() -> dict:
    return {
        "installed": is_installed(),
        "logged_in": is_logged_in(),
        "running": is_running(),
        "pid": pid(),
        "url": public_url() if is_running() else None,
        "named_tunnel": named_tunnel_name(),
        "binary": binary_path(),
        "log": str(LOG_FILE),
    }
