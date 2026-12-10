"""Open the walk mode home page: pick a painting, then walk around inside it.

python scripts/demo_walk.py

Only serves files that are already in the repo, so no model or GPU is needed.
"""
import argparse
import errno
import functools
import http.server
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=8765, type=int)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    server = None
    for port in range(a.port, a.port + 30):
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                ap.error(f"Cannot start local server: {exc}")
    if server is None:
        ap.error("No available local port")
    url = f"http://127.0.0.1:{server.server_port}/viewer/home.html"
    print(url, flush=True)
    print("Click a painting, click the view, then mouse to look and WASD to walk. Ctrl+C stops the server.", flush=True)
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
