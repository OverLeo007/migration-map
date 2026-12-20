"""Offline single-user viewer. No file browser, externally reachable port or access logs."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..contract import canonical
from ..storage import load_json
from .corpus import Corpus, check
from .search import Index


def respond(index, body):
    action = body["action"]
    if action == "init":
        out = index.c.out
        trees = []
        path = out / "trees.json"
        if path.exists():
            from .trees import leaf_numbers, validate_export

            trees = load_json(path)
            for tree in trees:
                tree["title"] = "PCA · " + tree["title"]
            extra = out / "extra-trees.json"
            if extra.exists():
                trees.extend(load_json(extra))
            for tree in trees:
                validate_export(tree, index.c.atlas["series"])
                check(tree["source"] == index.version)
                tree["leafNumbers"] = leaf_numbers(tree)
        return {
            "atlas": index.c.atlas,
            "study": index.study,
            "strata": load_json(out / "strata.json"),
            "trees": trees,
        }
    f = body["filters"]
    if action == "browse":
        return index.browse(f, **body.get("options", {}))
    if action == "reveal":
        return {"text": index.reveal(f, body["ref"])}
    if action == "propose":
        return index.propose(f, body["ref"], body["scope"], body["target"])
    raise ValueError("Unknown action")


def create_server(index, site: Path, port=0):
    gate = threading.Lock()
    token = secrets.token_urlsafe(32)
    files = {"/": ("text/html; charset=utf-8", (site / "index.html").read_bytes())}
    for path in (site / "assets").iterdir():
        check(
            path.is_file()
            and path.resolve().is_relative_to(site.resolve())
            and re.fullmatch(r"[\w.-]+\.(js|css|woff2)", path.name)
        )
        kind = {".js": "text/javascript", ".woff2": "font/woff2"}.get(
            path.suffix, mimetypes.guess_type(path)[0]
        )
        files["/assets/" + path.name] = (kind, path.read_bytes())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_error(self, code, message=None, explain=None):
            self.reply(code)

        def reply(self, code, content=b"", kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "font-src 'self'; connect-src 'self'; img-src data:; base-uri 'none'; "
                "frame-ancestors 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.headers.get("Host") != host or self.path not in files:
                self.reply(404)
                return
            kind, content = files[self.path]
            self.reply(200, content, kind)

        def do_POST(self):
            if (
                self.path != "/api"
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or not secrets.compare_digest(
                    self.headers.get("X-Local-Session", "").encode(), token.encode()
                )
                or self.headers.get("Content-Type") != "application/json"
            ):
                self.reply(403)
                return
            try:
                length = int(self.headers["Content-Length"])
                check(0 < length <= 8192)
                body = json.loads(self.rfile.read(length))
                with gate:
                    data = canonical(respond(index, body))
            except Exception:  # noqa: BLE001 - prevent private payloads from entering HTTP errors
                # Do not echo request fields, paths, exception messages or corpus strings.
                self.reply(400, b'{"error":"unavailable"}')
                return
            self.reply(200, data)

    class Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            pass

    server = Server(("127.0.0.1", port), Handler)
    host = f"127.0.0.1:{server.server_port}"
    return server, f"http://{host}/#{token}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    base = Path("../map-work").resolve()
    index = Index(Corpus(base / "private/next"))
    proposals = [
        index.applicable(load_json(p))
        for p in (index.c.out / "proposals").glob("*.json")
    ]
    print(
        "Applicable proposals:",
        sum(proposals),
        "require review:",
        proposals.count(False),
    )
    server, url = create_server(index, base / "checks/next/app", args.port)
    if args.open:
        if not webbrowser.open(url):
            print(url)
    else:
        print(url, flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    main()
