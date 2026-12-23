"""Windows VT console relay for the shared gputty client."""
import asyncio
import codecs
import contextlib
import ctypes as c
import msvcrt
import os
import sys
from ctypes import wintypes as w

from ._common import die, require_terminal

kernel = c.WinDLL("kernel32", use_last_error=True)
ENABLE_VIRTUAL_TERMINAL_INPUT = 0x200
ENABLE_VIRTUAL_TERMINAL_PROCESSING = 4
PROCESSED_LINE_ECHO_INPUT = 1 | 2 | 4
ENABLE_PROCESSED_OUTPUT = 1
KEY_EVENT = 1


class KeyEvent(c.Structure):
    _fields_ = [("down", w.BOOL), ("repeat", w.WORD), ("key", w.WORD),
                ("scan", w.WORD), ("char", w.WCHAR), ("state", w.DWORD)]


class InputRecord(c.Structure):
    # KEY_EVENT_RECORD is the largest member of the Windows INPUT_RECORD union.
    _fields_ = [("kind", w.WORD), ("event", KeyEvent)]


def checked(result, function, args):
    if not result:
        raise c.WinError(c.get_last_error())
    return result


def api(name, *types):
    func = getattr(kernel, name)
    func.argtypes = (w.HANDLE, *types)
    func.restype = w.BOOL
    func.errcheck = checked
    return func


get_mode = api("GetConsoleMode", c.POINTER(w.DWORD))
set_mode = api("SetConsoleMode", w.DWORD)
count_events = api("GetNumberOfConsoleInputEvents", c.POINTER(w.DWORD))
read_events = api("ReadConsoleInputW", c.POINTER(InputRecord), w.DWORD, c.POINTER(w.DWORD))


def console(stream):
    handle = msvcrt.get_osfhandle(stream.fileno())
    mode = w.DWORD()
    get_mode(handle, c.byref(mode))
    return handle, mode.value


@contextlib.contextmanager
def raw_console():
    require_terminal()
    try:
        ih, im = console(sys.stdin)
        oh, om = console(sys.stdout)
        set_mode(oh, om | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING)
    except OSError as exc:
        die(f"Cannot enable Windows console output. Try Windows Terminal ({exc}).")
    try:
        try:
            set_mode(ih, (im & ~PROCESSED_LINE_ECHO_INPUT) | ENABLE_VIRTUAL_TERMINAL_INPUT)
        except OSError as exc:
            die(f"Cannot enable Windows console input. Try Windows Terminal ({exc}).")
        try:
            yield ih
        finally:
            set_mode(ih, im)
    finally:
        set_mode(oh, om)


# The CLI attaches one shell per process. Reset the decoder on each attach.
_utf8 = codecs.getincrementaldecoder("utf-8")("replace")


def write_console(data):
    text = _utf8.decode(data)
    if text:
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.flush()


async def relay(escape, send_input, send_resize, pump_output):
    _utf8.reset()
    records = (InputRecord * 256)()
    count = w.DWORD()
    # A UTF-16 surrogate pair can span two batches of input records.
    decoder = codecs.getincrementaldecoder("utf-16-le")("replace")
    size = None
    # The default Windows asyncio loop cannot register a reader for console handles.
    # Read only queued input so remote closure never leaves a blocked reader thread.
    with raw_console() as ih:
        output = asyncio.create_task(pump_output())
        try:
            while not output.done():
                current = os.get_terminal_size(sys.stdout.fileno())
                if current != size:
                    send_resize(*current)
                    size = current
                count_events(ih, c.byref(count))
                if count.value:
                    read_events(ih, records, min(count.value, len(records)), c.byref(count))
                    chars = "".join(r.event.char * r.event.repeat for r in records[:count.value]
                                    if r.kind == KEY_EVENT and r.event.down and r.event.char != "\0")
                    data = decoder.decode(chars.encode("utf-16-le", "surrogatepass")).encode("utf-8")
                    out, detach = escape.feed(data)
                    if out:
                        send_input(out)
                    if detach:
                        return True
                    await asyncio.sleep(0)
                else:
                    await asyncio.sleep(0.01)
            return False
        finally:
            output.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await output
