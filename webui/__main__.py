"""Run the web UI: python -m webui  (production-grade waitress server; works on Windows and Linux)."""

import os

from waitress import serve

from webui.app import create_web_app

if __name__ == "__main__":
    port = int(os.environ.get("WEB_PORT", "5000"))
    print(
        f"AIC web UI on http://localhost:{port}  (backend: {os.environ.get('WEB_BACKEND_URL', 'http://localhost:8000')})"
    )
    serve(create_web_app(), host=os.environ.get("WEB_HOST", "0.0.0.0"), port=port, threads=8)  # noqa: S104
