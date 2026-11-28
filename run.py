from __future__ import annotations

from datetime import datetime
import hashlib
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import venv
import webbrowser

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"
HASH_STAMP_PATH = VENV_DIR / ".requirements.sha256"

HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_PORT = 8010
STARTUP_TIMEOUT_SECONDS = 45.0


class IsoStructuredFormatter(logging.Formatter):
    """Format log records as TIMESTAMP | SEVERITY | [TAG] Message."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        return f"{timestamp} | {record.levelname} | {record.getMessage()}"


def configure_logger(
    name: str = "launcher",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure an ISO 8601 structured console logger using the standard library."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(IsoStructuredFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = configure_logger()


def get_venv_python(venv_dir: Path) -> Path:
    """Return the platform-specific Python interpreter path inside .venv."""
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def ensure_virtual_environment(venv_dir: Path) -> Path:
    """Create .venv if missing and return its Python executable path."""
    venv_python = get_venv_python(venv_dir)
    if venv_python.is_file():
        logger.info(f"[INFO] Virtual environment found at {venv_dir}")
        return venv_python

    logger.info(f"[ADD] Creating virtual environment at {venv_dir}...")
    builder = venv.EnvBuilder(with_pip=True, clear=False)
    builder.create(str(venv_dir))
    if not venv_python.is_file():
        raise RuntimeError(f"Virtual environment created, but interpreter not found at {venv_python}")

    logger.info("[SUCCESS] Virtual environment created successfully.")
    return venv_python


def compute_file_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def ensure_dependencies_installed(venv_python: Path, requirements_path: Path) -> None:
    """Install or update packages from requirements.txt when needed."""
    if not requirements_path.is_file():
        raise FileNotFoundError(f"Dependencies file not found: {requirements_path}")

    current_hash = compute_file_sha256(requirements_path)
    installed_hash = (
        HASH_STAMP_PATH.read_text(encoding="utf-8").strip()
        if HASH_STAMP_PATH.is_file()
        else ""
    )

    if current_hash == installed_hash:
        logger.info("[INFO] All dependencies from requirements.txt are already installed.")
        return

    logger.info("[UPDATE] Upgrading pip inside virtual environment...")
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
        cwd=str(BASE_DIR),
        check=True,
    )

    logger.info(f"[ADD] Installing project dependencies from {requirements_path.name}...")
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "-r", str(requirements_path)],
        cwd=str(BASE_DIR),
        check=True,
    )

    HASH_STAMP_PATH.write_text(current_hash, encoding="utf-8")
    logger.info("[SUCCESS] All dependencies installed and verified.")


def find_available_port(host: str, start_port: int, end_port: int) -> int:
    """Find the first free TCP port within [start_port, end_port]."""
    for port in range(start_port, end_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.25)
            if sock.connect_ex((host, port)) != 0:
                return port
    raise RuntimeError(f"No free TCP port available between {start_port} and {end_port}.")


def open_browser_when_ready(url: str, health_url: str, timeout_seconds: float) -> None:
    """Poll the FastAPI /health endpoint and open the default browser once ready."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as response:
                if response.status == 200:
                    logger.info(f"[SUCCESS] Application ready at {url}. Opening browser...")
                    webbrowser.open(url)
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.4)

    logger.warning(f"[EXCEPT] Server startup exceeded {timeout_seconds:.0f}s; opening {url} anyway.")
    webbrowser.open(url)


def main() -> None:
    os.chdir(BASE_DIR)
    logger.info("[INFO] Financial Document Audit & AI Assistant Launcher | Author: Jefferson Nhan")

    venv_python = ensure_virtual_environment(VENV_DIR)
    ensure_dependencies_installed(venv_python, REQUIREMENTS_PATH)

    port = find_available_port(HOST, DEFAULT_PORT, MAX_PORT)
    base_url = f"http://{HOST}:{port}"
    health_url = f"{base_url}/health"

    browser_thread = threading.Thread(
        target=open_browser_when_ready,
        args=(base_url, health_url, STARTUP_TIMEOUT_SECONDS),
        daemon=True,
    )
    browser_thread.start()

    logger.info(f"[INFO] Starting Uvicorn server on {base_url} (Press CTRL+C to stop)...")
    server_process = subprocess.Popen(
        [
            str(venv_python),
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--host",
            HOST,
            "--port",
            str(port),
        ],
        cwd=str(BASE_DIR),
    )

    try:
        exit_code = server_process.wait()
        if exit_code != 0:
            raise RuntimeError(f"Uvicorn server exited with status code {exit_code}.")
    except KeyboardInterrupt:
        logger.info("[INFO] Stop signal received. Shutting down server...")
        server_process.terminate()
        server_process.wait(timeout=10)
        logger.info("[SUCCESS] Server shut down cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error(f"[EXCEPT] Launcher failed: {exc}")
        if sys.stdin and sys.stdin.isatty():
            input("Press Enter to close this window...")
        sys.exit(1)