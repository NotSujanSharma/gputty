"""gputty kaggle: a shell (or Jupyter server) on a Kaggle notebook session.

Starts an interactive Kaggle session through the Kaggle API (the same
CreateKernelSession call the Kaggle SDK exposes), then runs a tmux shell on a
PTY inside the session's kernel and relays it over Jupyter comm messages.
Kaggle's proxy blocks Jupyter's own terminal websocket, so the kernel does the work.

usage:
  gputty kaggle [shell] [opts]    attach (reuses a running session, else starts one)
  gputty kaggle server [opts]     print the session's Jupyter server URL, for
                                  VS Code, JupyterLab or any remote-Jupyter client
  gputty kaggle ls                list sessions started by gputty
  gputty kaggle rm [ID|--all]     stop session(s)

shell / server options:
  --gpu             2x T4 GPU session
  --tpu             TPU v5e-8 session
  --machine NAME    raw Kaggle machine shape (e.g. NvidiaTeslaT4)
  --notebook SLUG   run in a notebook you own (owner/slug)
                    default: <you>/gputty, a private empty notebook created on first use
  --no-internet     start the session without internet access
  --new             always start a new session

Auth: KAGGLE_API_TOKEN, ~/.kaggle/access_token, or the Kaggle CLI's
~/.kaggle/credentials.json (requires kagglesdk for OAuth).
While attached: press Enter then ~. to detach. The shell keeps running in tmux on the
session; `gputty kaggle` reattaches to it, with its output, even after a dropped connection.
The server URL embeds an access token: anyone with it controls the session.
"""

import asyncio
import base64
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

# Kaggle's front end 404s some default urllib requests (seen with Python 3.14),
# so every request carries our own User-Agent.
from ._common import (
    HTTP_TIMEOUT, USER_AGENT, Outbox, config_dir, die, info, interact, parse_command, require_terminal, write_private, write_stdout,
)

CONFIG_DIR = config_dir("kaggle", legacy="kaggle-term")
SESSIONS_FILE = CONFIG_DIR / "sessions.json"
API = "https://api.kaggle.com/v1"
NOTEBOOK_SLUG = "gputty"
SHAPES = {"--gpu": "NvidiaTeslaT4", "--tpu": "TpuV5E8"}
# Kaggle ends interactive sessions after at most 12 hours. A session we can't reach
# (Kaggle errors, a pending start) is kept until then rather than forgotten.
MAX_SESSION_SECONDS = 12 * 3600
# How long to wait for the kernel to run the boot code before giving up.
KERNEL_REPLY_TIMEOUT = 60

# Runs inside the Kaggle kernel: registers a comm target that forks a tmux client
# on a PTY and streams it back. The tmux session outlives the client, so a later
# attach (or one after a dropped connection) picks up the same shell; -D detaches
# stale clients, which would otherwise pin the window to their old size.
# Registered on the kernel's own comm manager since the standalone `comm`
# package keeps a separate registry on older ipykernel.
BOOT = r'''
def __kaggle_term_boot():
    import os, pty, fcntl, termios, struct, threading, base64, signal, shutil
    k = get_ipython().kernel
    cm = getattr(k, "comm_manager", None)
    if cm is None:
        from comm import get_comm_manager
        cm = get_comm_manager()

    def target(comm, msg):
        rows, cols = msg["content"]["data"].get("r", [24, 80])
        pid, fd = pty.fork()
        if pid == 0:
            if os.path.isdir("/kaggle/working"):
                os.chdir("/kaggle/working")
            env = dict(os.environ, TERM="xterm-256color", SHELL="/bin/bash")
            if shutil.which("tmux"):
                os.execvpe("tmux", ["tmux", "new-session", "-A", "-D", "-s", "gputty", "bash -l"], env)
            os.execvpe("bash", ["bash", "-l"], env)
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

        def pump():
            while True:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                comm.send({"o": base64.b64encode(data).decode()})
            try:
                os.waitpid(pid, 0)
            except Exception:
                pass
            try:
                comm.close()
            except Exception:
                pass

        threading.Thread(target=pump, daemon=True).start()

        @comm.on_msg
        def _in(m):
            d = m["content"]["data"]
            if "i" in d:
                os.write(fd, base64.b64decode(d["i"]))
            if "r" in d:
                fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", d["r"][0], d["r"][1], 0, 0))

        @comm.on_close
        def _close(m):
            try:
                os.kill(pid, signal.SIGHUP)
            except Exception:
                pass

    cm.register_target("kaggle_term", target)

__kaggle_term_boot()
del __kaggle_term_boot
'''


# --------------------------------------------------------------------------- #
# Kaggle API
# --------------------------------------------------------------------------- #

def token() -> str:
    tok = os.environ.get("KAGGLE_API_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    directory = Path.home() / ".kaggle"
    path = directory / "access_token"
    if path.is_file():
        legacy = path.read_text().strip()
        if legacy:
            return legacy
    if (directory / "credentials.json").is_file():
        # Let the official SDK handle OAuth token expiry and renewal.
        try:
            from kagglesdk.kaggle_client import KaggleClient
            from kagglesdk.kaggle_creds import KaggleCredentials
        except ImportError:
            die("Kaggle CLI login requires kagglesdk on Python 3.11+. "
                "Install it alongside gputty or set KAGGLE_API_TOKEN.")
        try:
            with KaggleClient() as client:
                credentials = KaggleCredentials.load(client)
                access = credentials.get_access_token() if credentials else None
        except Exception as exc:
            die(f"Kaggle login could not be loaded or refreshed ({type(exc).__name__}). "
                "Check your connection or run kaggle auth login --force.")
        if access:
            return access
        die("Kaggle CLI login is incomplete. Run kaggle auth login --force.")
    die("no Kaggle token. Run `kaggle auth login` or set KAGGLE_API_TOKEN")


class KaggleError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}")
        self.status = status


def call(service: str, method: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{API}/{service}/{method}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token()}", "Content-Type": "application/json",
                 "User-Agent": USER_AGENT},
    )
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
        raise KaggleError(e.code, detail) from None


def username() -> str:
    r = call("security.OAuthService", "IntrospectToken", {"token": token()})
    if not r.get("active") or not r.get("username"):
        die("Kaggle token is invalid or expired. Run `kaggle auth login`")
    return r["username"]


def ensure_notebook(slug: str):
    """Create a private, empty notebook to host sessions, without running it."""
    user, name = slug.split("/", 1)
    try:
        call("kernels.KernelsApiService", "GetKernel", {"userName": user, "kernelSlug": name})
        return
    except KaggleError as e:
        if e.status not in (403, 404):
            raise
    info(f"Creating private notebook {slug} to host sessions…")
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": []}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    r = call("kernels.KernelsApiService", "SaveKernel", {
        "slug": slug, "newTitle": name, "text": json.dumps(nb), "language": "python",
        "kernelType": "notebook", "isPrivate": True, "enableInternet": True,
        "kernelExecutionType": "QUICK_SAVE",
    })
    if r.get("error"):
        die(f"couldn't create notebook {slug}: {r['error']}")


def create_session(slug: str, machine: str, internet: bool) -> dict:
    body = {"slug": slug, "language": "python", "kernelType": "notebook", "enableInternet": internet}
    if machine:
        body["machineShape"] = machine
    info(f"Starting a {machine or 'CPU'} session on {slug}…")
    # A freshly created notebook can 404 for a short while; retry briefly.
    for attempt in range(6):
        try:
            op = call("kernels.KernelsApiService", "CreateKernelSession", body)
            break
        except KaggleError as e:
            if e.status != 404 or attempt == 5:
                raise
            time.sleep(5)
    sid = op.get("metadata", {}).get("kernelSessionId")
    s = {"id": sid, "url": None, "machine": machine or "CPU", "notebook": slug, "internet": internet,
         "started": int(time.time()), "op": op.get("name")}
    # Record the session right away, so `ls` and `rm` know about it even if we stop
    # waiting (Ctrl-C, a network error) while it's still starting.
    if sid is not None:
        save_sessions([*load_sessions(), s])
    deadline = time.time() + 600
    try:
        while not op.get("done"):
            if time.time() > deadline:
                die(f"session {sid} did not start within 10 minutes. `gputty kaggle ls` shows it if it "
                    f"starts later; `gputty kaggle rm {sid}` stops it.")
            time.sleep(3)
            op = call("common.OperationsService", "GetOperation", {"name": op["name"]})
    except KeyboardInterrupt:
        if sid is not None:
            info(f"\nStopped waiting. Session {sid} may still be starting: `gputty kaggle ls` shows it, "
                 f"`gputty kaggle rm {sid}` stops it.")
        raise
    if op.get("error"):
        forget_session(sid)
        die(f"session failed to start: {op['error'].get('message', op['error'])}")
    url = op.get("response", {}).get("jupyterUrl")
    if not url:
        die(f"session started but no Jupyter URL was returned: {op}")
    s["url"] = url
    s.pop("op")
    update_session(s)
    return s


def cancel_session(sid: int):
    call("kernels.KernelsApiService", "CancelKernelSession", {"kernelSessionId": sid})


# --------------------------------------------------------------------------- #
# Local session bookkeeping (URLs embed an access token: keep the file private)
# --------------------------------------------------------------------------- #

def load_sessions() -> list[dict]:
    if not SESSIONS_FILE.exists():
        return []
    return json.loads(SESSIONS_FILE.read_text())


def save_sessions(sessions: list[dict]):
    write_private(SESSIONS_FILE, sessions)


def update_session(s: dict):
    """Save s, replacing the saved session with the same ID (or adding it)."""
    others = [x for x in load_sessions() if x["id"] != s["id"]]
    save_sessions([*others, s])


def forget_session(sid):
    save_sessions([x for x in load_sessions() if x["id"] != sid])


def jupyter(url: str, path: str, method: str = "GET"):
    req = urllib.request.Request(url + path, method=method, data=b"" if method == "POST" else None,
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read() or b"null")


def too_old(s: dict) -> bool:
    return time.time() - s.get("started", 0) > MAX_SESSION_SECONDS


def finish_pending(s: dict) -> bool | None:
    """For a session saved while it was still starting: ask Kaggle whether it has
    started since. Fills in its URL and returns True once it has, False if it
    failed, None if it's still starting or Kaggle can't tell us right now."""
    if not s.get("op"):
        return None
    try:
        op = call("common.OperationsService", "GetOperation", {"name": s["op"]})
    except KaggleError as e:
        return False if e.status == 404 else None
    except (urllib.error.URLError, TimeoutError):
        return None
    if not op.get("done"):
        return None
    url = op.get("response", {}).get("jupyterUrl")
    if op.get("error") or not url:
        return False
    s["url"] = url
    s.pop("op")
    return True


def alive(s: dict) -> bool | None:
    """Whether the session's Jupyter server still answers: True, False when it
    clearly says the session is gone (a 4xx answer), or None when we can't tell
    (Kaggle errors, timeouts, a session still starting). A network failure on our
    side raises instead, so an offline machine never forgets running sessions."""
    if not s.get("url"):
        state = finish_pending(s)
        if state is not True:
            return state
    try:
        jupyter(s["url"], "/api/status")
        return True
    except urllib.error.HTTPError as e:
        # 429 and 5xx are Kaggle having a bad moment, not proof the session ended.
        return None if e.code == 429 or e.code >= 500 else False
    except TimeoutError:
        return None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            return None
        raise


def live_sessions(include_unknown: bool = False) -> list[dict]:
    """Saved sessions that are still up. Sessions we can't check right now stay
    saved (until Kaggle's run-time limit) and are listed only with include_unknown,
    each marked with "unknown": True."""
    keep, result = [], []
    for s in load_sessions():
        state = alive(s)
        if state is False or (state is None and too_old(s)):
            continue
        keep.append(s)
        if state is True:
            result.append(s)
        elif include_unknown:
            result.append({**s, "unknown": True})
    save_sessions(keep)
    return result


def age(s: dict) -> str:
    m = (int(time.time()) - s["started"]) // 60
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m"


# --------------------------------------------------------------------------- #
# Terminal relay over Jupyter kernel comms
# --------------------------------------------------------------------------- #

def shell_kernel(s: dict) -> str:
    """The session's own notebook kernel, not one an editor opened via `server`."""
    sessions = jupyter(s["url"], "/api/sessions")
    own = [x["kernel"]["id"] for x in sessions if x.get("path") == "__notebook_source__.ipynb"]
    if own:
        return own[0]
    kernels = jupyter(s["url"], "/api/kernels")
    return kernels[0]["id"] if kernels else jupyter(s["url"], "/api/kernels", "POST")["id"]


def parse_msg(raw) -> dict:
    """A Jupyter websocket message as a dict, or {} for anything we can't read
    (such as a binary frame meant for another client of the same kernel)."""
    try:
        m = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return m if isinstance(m, dict) else {}


def jmsg(msg_type: str, content: dict, session: str) -> dict:
    return {
        "header": {"msg_id": uuid.uuid4().hex, "msg_type": msg_type, "username": "gputty",
                   "session": session, "date": "", "version": "5.3"},
        "parent_header": {}, "metadata": {}, "content": content, "channel": "shell", "buffers": [],
    }


async def attach(s: dict):
    from websockets.asyncio.client import connect

    kid = shell_kernel(s)
    sess = uuid.uuid4().hex
    ws_url = s["url"].replace("https://", "wss://", 1) + f"/api/kernels/{kid}/channels?session_id={sess}"

    async with connect(ws_url, max_size=None, ping_interval=20) as ws:
        boot = jmsg("execute_request", {"code": BOOT, "silent": True, "store_history": False,
                                        "user_expressions": {}, "allow_stdin": False, "stop_on_error": True}, sess)
        await ws.send(json.dumps(boot))
        deadline = time.monotonic() + KERNEL_REPLY_TIMEOUT
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), max(0.0, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                die(f"the session's kernel didn't answer within {KERNEL_REPLY_TIMEOUT} seconds. "
                    "It may be busy running a cell (for example from an editor connected with "
                    "`gputty kaggle server`); try again once it's idle.")
            m = parse_msg(raw)
            if (m.get("msg_type") == "execute_reply"
                    and m.get("parent_header", {}).get("msg_id") == boot["header"]["msg_id"]):
                content = m.get("content", {})
                if content.get("status") != "ok":
                    die(f"failed to start shell in kernel: {content.get('evalue')}")
                break

        comm_id = uuid.uuid4().hex
        cols, rows = shutil.get_terminal_size()
        await ws.send(json.dumps(jmsg("comm_open", {"comm_id": comm_id, "target_name": "kaggle_term",
                                                    "data": {"r": [rows, cols]}}, sess)))

        info(f"Connected to Kaggle session {s['id']} ({s['machine']})  (Enter ~. to detach)\r")
        shell_closed = False

        outbox = Outbox(ws)

        def send(data: dict):
            outbox.put(json.dumps(jmsg("comm_msg", {"comm_id": comm_id, "data": data}, sess)))

        async def pump_output():
            nonlocal shell_closed
            async for raw in ws:
                m = parse_msg(raw)
                c = m.get("content")
                if not isinstance(c, dict) or c.get("comm_id") != comm_id:
                    continue
                data = c.get("data")
                if m.get("msg_type") == "comm_msg" and isinstance(data, dict) and isinstance(data.get("o"), str):
                    write_stdout(base64.b64decode(data["o"]))
                elif m.get("msg_type") == "comm_close":
                    shell_closed = True
                    break

        try:
            detached = await interact(lambda data: send({"i": base64.b64encode(data).decode()}),
                                      lambda cols, rows: send({"r": [rows, cols]}),
                                      pump_output)
        finally:
            await outbox.close()
        try:
            await ws.send(json.dumps(jmsg("comm_close", {"comm_id": comm_id, "data": {}}, sess)))
        except Exception:
            pass
    report_disconnect(s, detached, shell_closed)


def report_disconnect(s: dict, detached: bool, shell_closed: bool):
    sid = s["id"]
    if not detached:
        try:
            up = alive(s)
        except Exception:
            up = None
        if up is None:
            info(f"\nConnection lost, and Kaggle can't be reached right now. If session {sid} is still up, "
                 "`gputty kaggle` reattaches to your shell once you're back online.")
            return
        if not up:
            forget_session(sid)
            info(f"\nKaggle session {sid} has ended (stopped, or hit its idle or run-time limit).")
            return
    if detached:
        what = "Detached. Your shell is still running"
    elif shell_closed:
        what = "The shell exited or was detached from tmux"
    else:
        what = "Connection lost. Your shell is still running"
    info(f"\n{what}. Session {sid} is up: `gputty kaggle` reattaches, `gputty kaggle rm` stops it.")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def get_session(args: list[str]) -> dict:
    """Reuse a running session matching the options, else start one."""
    machine, notebook, internet, new = "", None, True, False
    it = iter(args)
    for a in it:
        if a in SHAPES:
            machine = SHAPES[a]
        elif a == "--machine":
            machine = next(it, None) or die("--machine needs a value")
        elif a == "--notebook":
            notebook = next(it, None) or die("--notebook needs owner/slug")
        elif a == "--no-internet":
            internet = False
        elif a == "--new":
            new = True
        else:
            die(f"unknown option {a}")

    want = machine or "CPU"
    s = None
    if not new:
        # Sessions saved before 0.3.1 have no "internet" field; they all had internet on.
        s = next((x for x in live_sessions() if x["machine"] == want
                  and x.get("internet", True) == internet
                  and (notebook is None or x["notebook"] == notebook)), None)
    if s is None:
        if notebook is None:
            notebook = f"{username()}/{NOTEBOOK_SLUG}"
            ensure_notebook(notebook)
        s = create_session(notebook, machine, internet)
    return s


def cmd_shell(args: list[str]):
    require_terminal()
    s = get_session(args)
    try:
        asyncio.run(attach(s))
    except KeyboardInterrupt:
        pass


def cmd_server(args: list[str]):
    s = get_session(args)
    url = s["url"].rstrip("/") + "/"
    ws_url = url.replace("https://", "wss://", 1)
    info(f"Kaggle session {s['id']} ({s['machine']}) is serving Jupyter at:\n")
    print(url)
    # jupyter_server derives the gateway's websocket URL by lowercasing --gateway-url,
    # which mangles the token in Kaggle's path, so pass it explicitly.
    info(
        "\nVS Code:    Select Kernel > Existing Jupyter Server, then paste the URL\n"
        f"JupyterLab: jupyter lab --gateway-url='{url}' --GatewayClient.ws_url='{ws_url}'\n"
        "\nThe URL embeds an access token; keep it private. Stop with `gputty kaggle rm`."
    )


def cmd_ls():
    sessions = live_sessions(include_unknown=True)
    if not sessions:
        print("No running sessions started by gputty.")
    for s in sessions:
        note = ""
        if s.get("unknown"):
            note = "  (still starting)" if not s.get("url") else "  (not answering right now)"
        print(f"{s['id']}  {s['machine']:14} {s['notebook']}  up {age(s)}{note}")


def cmd_rm(args: list[str]):
    if "--all" in args and args != ["--all"]:
        die("use either --all or session IDs, not both")
    ids = []
    for a in args if args != ["--all"] else []:
        if not a.isdigit():
            die(f"{a!r} is not a session ID (see `gputty kaggle ls`)")
        ids.append(int(a))
    sessions = live_sessions(include_unknown=True)
    if args == ["--all"]:
        targets = sessions
    elif ids:
        # Stop every ID given, including ones gputty didn't start or no longer lists.
        known = {int(s["id"]): s for s in sessions}
        targets = [known.get(i, {"id": i}) for i in dict.fromkeys(ids)]
    elif len(sessions) == 1:
        targets = sessions
    else:
        die("specify a session ID or --all (see `gputty kaggle ls`)")
    for s in targets:
        cancel_session(int(s["id"]))
        print(f"Stopped {s['id']}")
    ids = {int(s["id"]) for s in targets}
    save_sessions([s for s in load_sessions() if int(s["id"]) not in ids])


def main(argv: list[str]):
    if "-h" in argv or "--help" in argv:
        print(__doc__.strip())
        return
    cmd, rest = parse_command(argv)
    try:
        match cmd:
            case "shell": cmd_shell(rest)
            case "server": cmd_server(rest)
            case "ls": cmd_ls()
            case "rm": cmd_rm(rest)
            case "help": print(__doc__.strip())
            case _: die(f"unknown command {cmd}. Try: gputty kaggle -h")
    except KaggleError as e:
        die(f"Kaggle API error {e}")
