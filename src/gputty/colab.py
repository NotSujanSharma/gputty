"""gputty colab: a shell on a Google Colab runtime.

Talks to the same public Colab API the official VS Code extension uses
(colaboratory.googleapis.com) and attaches to the runtime's /colab/tty
websocket.

usage:
  gputty colab login              sign in with Google (opens your browser)
  gputty colab [shell] [opts]     attach (reuses an assigned runtime, else creates one)
  gputty colab ls                 list assigned runtimes
  gputty colab specs              list runtime types available to you
  gputty colab rm [ID|--all]      release runtime(s)
  gputty colab setup              re-fetch OAuth client config from the extension

shell options:
  --gpu [MODEL]   GPU runtime: T4 (default), L4, A100, ...
  --tpu [MODEL]   TPU runtime: V5E1 (default), ...
  --highmem       high-RAM shape
  --new           always create a new runtime
  --id ID         attach to a specific runtime

While attached: press Enter then ~. to detach (like ssh).
"""

import asyncio
import base64
import codecs
import gzip
import hashlib
import http.server
import io
import json
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
import zipfile

from ._common import (
    HTTP_TIMEOUT, Outbox, config_dir, die, info, interact, parse_command, write_private, write_stdout,
)

CONFIG_DIR = config_dir("colab", legacy="colab-term")
CLIENT_FILE = CONFIG_DIR / "client.json"
CREDS_FILE = CONFIG_DIR / "credentials.json"

API = "https://colaboratory.googleapis.com"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
SCOPES = ["profile", "email", "https://www.googleapis.com/auth/colaboratory"]
VSIX_URL = (
    "https://marketplace.visualstudio.com/_apis/public/gallery/"
    "publishers/google/vsextensions/colab/latest/vspackage"
)
CLIENT_AGENT = {"X-Colab-Client-Agent": "vscode"}
LOGIN_HINT = "Run: gputty colab login"


# --------------------------------------------------------------------------- #
# OAuth client config (pulled from the published extension, not hardcoded)
# --------------------------------------------------------------------------- #

def cmd_setup():
    info("Downloading the Colab VS Code extension package to read its OAuth client config…")
    with urllib.request.urlopen(VSIX_URL, timeout=HTTP_TIMEOUT) as r:
        raw = r.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        js = z.read("extension/out/extension.js").decode("utf-8", "replace")
    cid = re.search(r'ClientId:"([^"]+)"', js)
    sec = re.search(r'ClientNotSoSecret:"([^"]+)"', js)
    if not (cid and sec):
        die("couldn't find client config in the extension bundle (format changed?)")
    write_private(CLIENT_FILE, {"client_id": cid.group(1), "client_secret": sec.group(1)})
    info(f"Saved {CLIENT_FILE}")


def load_client() -> dict:
    if not CLIENT_FILE.exists():
        cmd_setup()
    return json.loads(CLIENT_FILE.read_text())


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #

class TokenError(Exception):
    """Google's token endpoint refused a request."""

    def __init__(self, status: int, error: str, detail: str):
        super().__init__(f"{status} {detail}")
        self.status = status
        self.error = error


def post_form(url: str, data: dict) -> dict:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode())
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            error = json.loads(detail).get("error", "")
        except (ValueError, AttributeError):
            error = ""
        raise TokenError(e.code, error if isinstance(error, str) else "", detail) from None


def cmd_login():
    client = load_client()
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(16)
    result: dict = {}
    done = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if "code" not in q and "error" not in q:
                self.send_response(404)
                self.end_headers()
                return
            result.update({k: v[0] for k, v in q.items()})
            ok = "code" in q and q.get("state", [""])[0] == state
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            msg = "Signed in. You can close this tab." if ok else "Sign-in failed. Check your terminal."
            self.wfile.write(f"<html><body style='font-family:sans-serif'><h3>{msg}</h3></body></html>".encode())
            done.set()

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    redirect = f"http://127.0.0.1:{srv.server_port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "client_id": client["client_id"],
        "redirect_uri": redirect,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })
    info("Opening your browser to sign in. If it doesn't open, visit:\n\n  " + url + "\n")
    webbrowser.open(url)
    done.wait()
    srv.shutdown()

    if result.get("state") != state or "code" not in result:
        die(f"sign-in failed: {result.get('error', 'state mismatch')}")
    try:
        tok = post_form(TOKEN_URL, {
            "client_id": client["client_id"],
            "client_secret": client["client_secret"],
            "code": result["code"],
            "code_verifier": verifier,
            "grant_type": "authorization_code",
            "redirect_uri": redirect,
        })
    except TokenError as e:
        die(f"token request failed: {e}")
    if "refresh_token" not in tok:
        die("no refresh token returned")
    tok["expiry"] = time.time() + tok.get("expires_in", 3600)
    write_private(CREDS_FILE, tok)
    info(f"Signed in. Credentials saved to {CREDS_FILE}")


def access_token() -> str:
    if not CREDS_FILE.exists():
        die("not signed in. Run: gputty colab login")
    try:
        creds = json.loads(CREDS_FILE.read_text())
        refresh_token = creds["refresh_token"]
    except (ValueError, KeyError, TypeError):
        die(f"your saved Google sign-in is unreadable. {LOGIN_HINT}")
    if creds.get("expiry", 0) - 60 > time.time() and creds.get("access_token"):
        return creds["access_token"]
    client = load_client()
    try:
        tok = post_form(TOKEN_URL, {
            "client_id": client["client_id"],
            "client_secret": client["client_secret"],
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        })
    except TokenError as e:
        if e.error in ("invalid_client", "unauthorized_client"):
            die("Google no longer accepts the saved OAuth client config. "
                "Run: gputty colab setup, then gputty colab login")
        if e.status in (400, 401):
            die(f"your Google sign-in has expired or was revoked. {LOGIN_HINT}")
        die(f"couldn't refresh your Google sign-in: {e}")
    creds["access_token"] = tok["access_token"]
    creds["expiry"] = time.time() + tok.get("expires_in", 3600)
    write_private(CREDS_FILE, creds)
    return creds["access_token"]


# --------------------------------------------------------------------------- #
# Colab API
# --------------------------------------------------------------------------- #

def api(method: str, path: str, body: dict | None = None, **params) -> dict:
    url = API + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    headers = {**CLIENT_AGENT, "Authorization": f"Bearer {access_token()}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
            text = r.read()
            return json.loads(text) if text else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except Exception:
            pass
        if e.code == 401:
            die(f"Google rejected your sign-in (it may have expired or been revoked). {LOGIN_HINT}")
        die(f"{method} {path} -> {e.code}: {detail}")


def runtime_id(rt: dict) -> str:
    return rt["name"].removeprefix("runtimes/")


def describe(rt: dict) -> str:
    spec = rt.get("runtimeSpec", {})
    variant = spec.get("variant", "?").removeprefix("VARIANT_")
    acc = spec.get("accelerator", "NONE")
    shape = spec.get("shape", "").removeprefix("SHAPE_").lower()
    hw = variant if acc in ("", "NONE") else f"{variant} {acc}"
    return f"{runtime_id(rt)}  {hw}  {shape}"


def list_runtimes() -> list[dict]:
    return [r for r in api("GET", "/v1beta/runtimes").get("runtimes", []) if r.get("connectionInfo")]


def raise_op_error(op: dict):
    err = op.get("error")
    if not err:
        return
    reasons = [d.get("reason") for d in err.get("details", []) if isinstance(d, dict)]
    hints = {
        "TOO_MANY_ACTIVE_RUNTIMES": "too many active runtimes; release one with `gputty colab rm`",
        "QUOTA_EXCEEDED_USAGE_TIME": "insufficient quota to assign this runtime",
        "DENYLISTED": "this account is blocked from Colab runtimes",
    }
    for r in reasons:
        if r in hints:
            die(hints[r])
    die(f"runtime creation failed: {err.get('message')} {reasons or ''}")


def create_runtime(variant: str, accelerator: str, shape: str) -> dict:
    body = {"runtimeSpec": {"variant": variant, "accelerator": accelerator, "shape": shape}}
    hw = variant.removeprefix("VARIANT_") + ("" if accelerator == "NONE" else f" {accelerator}")
    info(f"Assigning a {hw} runtime…")
    op = api("POST", "/v1beta/runtimes", body, requestId=str(uuid.uuid4()))
    while not op.get("done"):
        op_id = op["name"].removeprefix("operations/")
        op = api("GET", f"/v1/operations/{op_id}:wait", timeout="60s")
    raise_op_error(op)
    rt = op["response"]
    # The operation response may omit connection info; fetch the full runtime.
    if not rt.get("connectionInfo"):
        rt = api("GET", f"/v1beta/runtimes/{runtime_id(rt)}")
    return rt


# --------------------------------------------------------------------------- #
# Terminal
# --------------------------------------------------------------------------- #

async def attach(rt: dict):
    import websockets

    # Refresh to get a fresh proxy token.
    rt = api("GET", f"/v1beta/runtimes/{runtime_id(rt)}")
    conn = rt["connectionInfo"]
    base = urllib.parse.urlparse(conn["url"])
    ws_url = base._replace(scheme="wss" if base.scheme == "https" else "ws", path="/colab/tty").geturl()
    headers = {**CLIENT_AGENT, "X-Colab-Runtime-Proxy-Token": conn["token"]}

    info(f"Connected to {describe(rt)}  (Enter ~. to detach)\r")
    async with websockets.connect(ws_url, additional_headers=headers, max_size=None, ping_interval=20) as ws:
        # The tty endpoint takes text, so decode keystrokes without splitting UTF-8 sequences.
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        outbox = Outbox(ws)

        def send(msg: dict):
            outbox.put(json.dumps(msg))

        def send_input(data: bytes):
            text = decoder.decode(data)
            if text:
                send({"data": text})

        async def pump_output():
            async for msg in ws:
                try:
                    payload = json.loads(msg)
                except ValueError:
                    continue
                if isinstance(payload, dict) and isinstance(payload.get("data"), str):
                    write_stdout(payload["data"].encode())

        try:
            detached = await interact(send_input, lambda cols, rows: send({"cols": cols, "rows": rows}), pump_output)
        finally:
            await outbox.close()
    rid = runtime_id(rt)
    if not detached:
        try:
            assigned = rid in {runtime_id(r) for r in list_runtimes()}
        except Exception:
            info(f"\nConnection lost, and Colab can't be reached right now. If runtime {rid} is still "
                 "assigned, `gputty colab` reattaches to your shell once you're back online.")
            return
        if not assigned:
            info(f"\nRuntime {rid} is no longer assigned (released, or hit its idle or run-time limit).")
            return
    what = "Detached" if detached else "Disconnected (the shell exited or the connection dropped)"
    info(f"\n{what}. Runtime {rid} is still assigned: `gputty colab` reattaches, `gputty colab rm` releases it.")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def cmd_shell(args: list[str]):
    variant, accelerator, shape = "VARIANT_CPU", "NONE", "SHAPE_STANDARD"
    new, want_id = False, None
    i = 0
    while i < len(args):
        a = args[i]
        has_value = i + 1 < len(args) and not args[i + 1].startswith("-")
        if a in ("--gpu", "--tpu"):
            variant = "VARIANT_GPU" if a == "--gpu" else "VARIANT_TPU"
            accelerator = args[i + 1].upper() if has_value else ("T4" if a == "--gpu" else "V5E1")
            i += has_value
        elif a == "--highmem":
            shape = "SHAPE_HIGHMEM"
        elif a == "--new":
            new = True
        elif a == "--id":
            if not has_value:
                die("--id needs a runtime ID (see `gputty colab ls`)")
            want_id = args[i + 1]
            i += 1
        else:
            die(f"unknown option {a}")
        i += 1

    if not sys.stdin.isatty():
        die("stdin is not a terminal")

    rt = None
    if want_id:
        rt = api("GET", f"/v1beta/runtimes/{want_id}")
    elif not new:
        for r in list_runtimes():
            spec = r.get("runtimeSpec", {})
            if (spec.get("variant") == variant and spec.get("accelerator", "NONE") == accelerator
                    and spec.get("shape", "SHAPE_STANDARD") == shape):
                rt = r
                break
    if rt is None:
        rt = create_runtime(variant, accelerator, shape)
    try:
        asyncio.run(attach(rt))
    except KeyboardInterrupt:
        pass


def cmd_ls():
    rts = list_runtimes()
    if not rts:
        print("No runtimes assigned.")
    for r in rts:
        print(describe(r))


def cmd_specs():
    for s in api("GET", "/v1beta/runtimespecs").get("runtimeSpecs", []):
        k = s.get("key", {})
        flag = "" if s.get("eligible") else "  (not eligible)"
        print(f"{k.get('variant', '').removeprefix('VARIANT_'):4} {k.get('accelerator', 'NONE'):8} "
              f"{k.get('shape', '').removeprefix('SHAPE_').lower()}{flag}")


def cmd_rm(args: list[str]):
    if args == ["--all"]:
        ids = [runtime_id(r) for r in list_runtimes()]
    elif args:
        # The DELETE below uses allowMissing, which succeeds for any ID, so check
        # against every assigned runtime (not just connectable ones) first.
        known = {runtime_id(r) for r in api("GET", "/v1beta/runtimes").get("runtimes", [])}
        if unknown := [a for a in args if a not in known]:
            die(f"no such runtime: {', '.join(unknown)} (see `gputty colab ls`)")
        ids = args
    else:
        rts = list_runtimes()
        if len(rts) != 1:
            die("specify a runtime ID or --all (see `gputty colab ls`)")
        ids = [runtime_id(rts[0])]
    for i in ids:
        api("DELETE", f"/v1beta/runtimes/{i}", allowMissing="true")
        print(f"Released {i}")


def main(argv: list[str]):
    if "-h" in argv or "--help" in argv:
        print(__doc__.strip())
        return
    cmd, rest = parse_command(argv)
    match cmd:
        case "setup": cmd_setup()
        case "login": cmd_login()
        case "shell": cmd_shell(rest)
        case "ls": cmd_ls()
        case "specs": cmd_specs()
        case "rm": cmd_rm(rest)
        case "help": print(__doc__.strip())
        case _: die(f"unknown command {cmd}. Try: gputty colab -h")
