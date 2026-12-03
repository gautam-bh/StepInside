"""Serve a precomputed diffusion scene. No torch/model download/inference needed.

python scripts/demo_diffusion.py
"""
import argparse
import errno
import functools
import http.server
import webbrowser
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    default_scene = next((name for name in ("hallway_clean_completion", "hallway_auto_completion", "hallway_diffusion")
                          if (ROOT / "scenes" / name / "scene.json").exists()), "hallway_diffusion")
    ap.add_argument("--scene", default=default_scene)
    ap.add_argument("--port", default=8765, type=int)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    if not (ROOT / "scenes" / a.scene / "scene.json").exists():
        ap.error("Completed scene missing. Run scripts/complete_scene.py first.")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    server = None
    for port in range(a.port, a.port+30):
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                continue
            ap.error(f"Cannot start local server: {exc}")
    if server is None:
        ap.error("No available local port")
    url = f"http://127.0.0.1:{server.server_port}/viewer/?" + urlencode(
        dict(scene=a.scene, fill="diffusion", x=-0.3))
    print(url, flush=True)
    print("F: simple fill. C: patch copy (if available). V: diffusion. Click the active fill again to see holes. Ctrl+C stops the server.", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
