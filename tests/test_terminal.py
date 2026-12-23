import asyncio
import io
import os
import sys
import unittest
from unittest.mock import Mock, call, patch

from gputty import _common as common

if sys.platform == "win32":
    from gputty import _windows as win
else:
    import pty
    import termios


class EscapeTests(unittest.TestCase):
    def test_split_escape_and_literal(self):
        escape = common._Escape()
        self.assertEqual(escape.feed(b"~~x~.\r~"), (b"~x~.\r", False))
        self.assertEqual(escape.feed(b"."), (b"", True))


@unittest.skipUnless(sys.platform == "win32", "Windows console")
class WindowsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # CI doesn't have a console. Substitute the handles and Win32 API boundary.
        for name, value in [
            ("require_terminal", Mock()),
            ("console", Mock(side_effect=[(10, 7), (11, 1)])),
            ("set_mode", Mock()),
            ("count_events", Mock()),
            ("read_events", Mock()),
        ]:
            patcher = patch.object(win, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def test_keys_resize_and_detach(self):
        self.assertEqual(win.c.sizeof(win.InputRecord), 20)
        batches = iter(["\x1b[A\x03\ud83d", "\ude00\r~", "."])

        def read(handle, records, limit, count):
            chars = next(batches)
            for i, char in enumerate(chars):
                records[i].kind = win.KEY_EVENT
                records[i].event = win.KeyEvent(True, 1, 0, 0, char, 0)
            records[len(chars)].kind = win.KEY_EVENT
            records[len(chars)].event = win.KeyEvent(False, 1, 0, 0, "x", 0)
            count._obj.value = len(chars) + 1

        win.count_events.side_effect = lambda h, n: setattr(n._obj, "value", 16)
        win.read_events.side_effect = read
        chunks, sizes = [], []
        with patch("os.get_terminal_size", side_effect=[(80, 24), (80, 24), (100, 30)]):
            detached = await common.interact(chunks.append, lambda *s: sizes.append(s), lambda: asyncio.sleep(2))
        self.assertTrue(detached)
        self.assertEqual(b"".join(chunks), "\x1b[A\x03\U0001f600\r".encode())
        self.assertEqual(sizes, [(80, 24), (100, 30)])
        self.assertEqual(win.set_mode.call_args_list,
                         [call(11, 5), call(10, 512), call(10, 7), call(11, 1)])

    async def test_remote_close_restores_console(self):
        with patch("os.get_terminal_size", return_value=(80, 24)):
            self.assertFalse(await common.interact(Mock(), Mock(), lambda: asyncio.sleep(0)))
        self.assertEqual(win.set_mode.call_args_list[-2:], [call(10, 7), call(11, 1)])

    def test_partial_setup_restores_output(self):
        win.set_mode.side_effect = [None, OSError(), None]
        with self.assertRaises(common.Fatal), win.raw_console():
            self.fail("input mode change failed")
        win.set_mode.assert_called_with(11, 1)

    def test_split_utf8(self):
        data = "\x1b[32m\u2713\r\n".encode()
        with patch("sys.stdout", buffer=io.BytesIO()) as out:
            common.write_stdout(data[:6])
            common.write_stdout(data[6:])
            self.assertEqual(out.buffer.getvalue(), data)


@unittest.skipIf(sys.platform == "win32", "POSIX PTY")
class PosixTests(unittest.IsolatedAsyncioTestCase):
    async def test_raw_input_detach_and_restore(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        old = termios.tcgetattr(slave)
        chunks = []

        async def pump():
            os.write(master, b"hello\r~.")
            await asyncio.sleep(5)

        with patch("sys.stdin", **{"fileno.return_value": slave}):
            detached = await asyncio.wait_for(common.interact(chunks.append, Mock(), pump), 3)
        self.assertTrue(detached)
        self.assertEqual(b"".join(chunks), b"hello\r")
        restored = termios.tcgetattr(slave)
        if sys.platform == "darwin":
            # Darwin sets PENDIN on return to canonical input until the next read.
            for attrs in (old, restored):
                attrs[3] &= ~termios.PENDIN
        self.assertEqual(restored, old)
