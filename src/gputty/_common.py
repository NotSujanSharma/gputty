"""Helpers shared by the colab and kaggle backends."""

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sys
from pathlib import Path
from typing import Awaitable, Callable, NoReturn

from . import __version__

USER_AGENT = f"gputty/{__version__}"
# Seconds to wait for any single HTTP request, so a bad network can't hang a command.
HTTP_TIMEOUT = 90


class Fatal(Exception):
    """A user-facing error; printed without a traceback by the CLI."""


def die(msg: str) -> NoReturn:
    raise Fatal(msg)


def require_terminal():
    if not sys.stdin.isatty():
        die("stdin is not a terminal")
    if sys.platform == "win32" and not sys.stdout.isatty():
        die("The Windows shell requires an interactive console for output.")


def info(msg: str):
    print(msg, file=sys.stderr)


def config_dir(name: str, legacy: str) -> Path:
    """~/.config/gputty/<name>, migrating the pre-gputty ~/.config/<legacy> dir if present."""
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    path = base / "gputty" / name
    old = base / legacy
    if not path.exists() and old.is_dir():
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        old.rename(path)
    return path


def write_private(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)


class _Escape:
    """ssh-style escape: <Enter>~. detaches, ~~ sends a literal ~."""

    def __init__(self):
        self.at_line_start = True
        self.tilde = False

    def feed(self, data: bytes) -> tuple[bytes, bool]:
        out = bytearray()
        for b in data:
            if self.tilde:
                self.tilde = False
                if b == ord("."):
                    return bytes(out), True
                if b != ord("~"):
                    out.append(ord("~"))
            elif self.at_line_start and b == ord("~"):
                self.tilde = True
                continue
            out.append(b)
            self.at_line_start = b in (10, 13)
        return bytes(out), False


async def interact(
    send_input: Callable[[bytes], None],
    send_resize: Callable[[int, int], None],
    pump_output: Callable[[], Awaitable[None]],
) -> bool:
    """Put the local terminal in raw mode and relay it until detach or remote close.

    send_input(data) and send_resize(cols, rows) are called from the event loop;
    pump_output() should write remote output to stdout and return (or raise, if
    the connection broke) when the remote side closes. Returns True if the user
    detached, False if the remote side ended the connection.
    """
    if sys.platform == "win32":
        from ._windows import relay
        return await relay(_Escape(), send_input, send_resize, pump_output)

    import termios
    import tty
    loop = asyncio.get_running_loop()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    escape = _Escape()
    done = asyncio.Event()

    def on_stdin():
        data = os.read(fd, 4096)
        if not data:
            done.set()
            return
        out, detach = escape.feed(data)
        if out:
            send_input(out)
        if detach:
            done.set()

    def on_resize():
        cols, rows = shutil.get_terminal_size()
        send_resize(cols, rows)

    tty.setraw(fd)
    loop.add_reader(fd, on_stdin)
    loop.add_signal_handler(signal.SIGWINCH, on_resize)
    try:
        on_resize()
        out_task = asyncio.create_task(pump_output())
        out_task.add_done_callback(lambda _: done.set())
        await done.wait()
        detached = not out_task.done()
        out_task.cancel()
        # Retrieve the task's exception (e.g. a dropped websocket) so asyncio doesn't log it.
        with contextlib.suppress(BaseException):
            await out_task
    finally:
        loop.remove_reader(fd)
        loop.remove_signal_handler(signal.SIGWINCH)
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return detached


class Outbox:
    """Sends text messages on a websocket one at a time, in the order they were queued.

    Keeps a reference to its sender task (so it can't be garbage collected mid-send)
    and collects its error if the connection drops, so nothing is lost or logged.
    """

    def __init__(self, ws):
        self._ws = ws
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._task = asyncio.create_task(self._run())

    def put(self, text: str):
        self._queue.put_nowait(text)

    async def _run(self):
        while True:
            text = await self._queue.get()
            try:
                await self._ws.send(text)
            finally:
                self._queue.task_done()

    async def close(self, flush_timeout: float = 2):
        """Send what's still queued (briefly), then stop the sender task."""
        if not self._task.done():
            # Stop waiting early if the sender dies (connection closed) before the queue empties.
            joined = asyncio.create_task(self._queue.join())
            await asyncio.wait({joined, self._task}, timeout=flush_timeout,
                               return_when=asyncio.FIRST_COMPLETED)
            joined.cancel()
        self._task.cancel()
        with contextlib.suppress(BaseException):
            await self._task


def write_stdout(data: bytes):
    if sys.platform == "win32":
        from ._windows import write_console
        write_console(data)
    else:
        os.write(sys.stdout.fileno(), data)


def parse_command(argv: list[str], default: str = "shell") -> tuple[str, list[str]]:
    if argv and not argv[0].startswith("-"):
        return argv[0], argv[1:]
    return default, argv
