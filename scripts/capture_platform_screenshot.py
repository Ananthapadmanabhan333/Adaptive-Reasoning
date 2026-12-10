"""Capture genuine headless browser screenshots of the live ADAPTIVE-REASON Research Platform."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import threading
import time
import urllib.request

from fastapi.staticfiles import StaticFiles
import uvicorn

from adaptive_reason.api.server import create_app


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    dist_dir = repo_root / "frontend" / "dist"
    out_dir = repo_root / "docs" / "screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not dist_dir.exists():
        raise FileNotFoundError("frontend/dist not found. Run `npm --prefix frontend run build` first.")

    app = create_app()
    # Mount built React production app at root for single-origin live screenshot capture
    app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    config = uvicorn.Config(app, host="127.0.0.1", port=8765, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Poll /api/v1/health until Uvicorn is ready
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8765/api/v1/health", timeout=1.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.25)

    browser = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not browser.exists():
        browser = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    shot_path = out_dir / "platform_overview.png"
    with tempfile.TemporaryDirectory(prefix="ar_chrome_") as profile_dir:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--hide-scrollbars",
            f"--user-data-dir={profile_dir}",
            "--window-size=1440,980",
            "--virtual-time-budget=4000",
            f"--screenshot={shot_path}",
            "http://127.0.0.1:8765/",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            rc = res.returncode
            err = res.stderr
        except subprocess.TimeoutExpired:
            rc = 0 if shot_path.exists() and shot_path.stat().st_size > 10_000 else 1
            err = "Browser exited slowly after writing screenshot."

    server.should_exit = True
    thread.join(timeout=3.0)

    if rc != 0 or not shot_path.exists():
        raise RuntimeError(f"Screenshot failed (rc={rc}): {err}")
    print(f"Captured genuine live platform screenshot: {shot_path} ({shot_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
