"""Exercise both attach protocols on loopback without cloud credentials."""
import asyncio
import base64
import json
import unittest
from unittest.mock import patch

from websockets.asyncio.server import serve

from gputty import colab, kaggle


class BackendTests(unittest.IsolatedAsyncioTestCase):
    async def interact(self, send, resize, pump):
        resize(80, 24)
        send(b"\xce")
        send(b"\xbb\r")
        await asyncio.wait_for(pump(), 5)
        return True

    async def test_colab(self):
        messages = []

        async def server(ws):
            messages.append(ws.request.headers["X-Colab-Runtime-Proxy-Token"])
            messages.append(json.loads(await ws.recv()))
            messages.append(json.loads(await ws.recv()))
            await ws.send(json.dumps({"data": "hello"}))

        async with serve(server, "127.0.0.1", 0) as listener:
            url = "http://127.0.0.1:%s" % listener.sockets[0].getsockname()[1]
            rt = {"name": "runtimes/mock", "connectionInfo": {"url": url, "token": "mock"}}
            with patch.object(colab, "api", return_value=rt), patch.object(colab, "info"), \
                 patch.object(colab, "interact", self.interact), patch.object(colab, "write_stdout") as write:
                await asyncio.wait_for(colab.attach(rt), 10)
        self.assertEqual(messages, ["mock", {"cols": 80, "rows": 24}, {"data": "\u03bb\r"}])
        write.assert_called_once_with(b"hello")

    async def test_kaggle(self):
        messages = []

        async def server(ws):
            boot = json.loads(await ws.recv())
            await ws.send(json.dumps({"msg_type": "execute_reply", "parent_header": boot["header"],
                                      "content": {"status": "ok"}}))
            opened = json.loads(await ws.recv())
            cid = opened["content"]["comm_id"]
            for _ in range(3):
                messages.append(json.loads(await ws.recv())["content"]["data"])
            await ws.send(json.dumps({"msg_type": "comm_msg", "content": {
                "comm_id": cid, "data": {"o": base64.b64encode(b"hello").decode()}}}))
            await ws.send(json.dumps({"msg_type": "comm_close", "content": {"comm_id": cid}}))
            messages.append(json.loads(await ws.recv())["header"]["msg_type"])

        async with serve(server, "127.0.0.1", 0) as listener:
            url = "ws://127.0.0.1:%s" % listener.sockets[0].getsockname()[1]
            with patch.object(kaggle, "shell_kernel", return_value="mock"), patch.object(kaggle, "info"), \
                 patch.object(kaggle, "interact", self.interact), patch.object(kaggle, "write_stdout") as write:
                await asyncio.wait_for(kaggle.attach({"id": 1, "machine": "CPU", "url": url}), 10)
        self.assertEqual(messages[0], {"r": [24, 80]})
        self.assertEqual(b"".join(base64.b64decode(m["i"]) for m in messages[1:3]), b"\xce\xbb\r")
        self.assertEqual(messages[3], "comm_close")
        write.assert_called_once_with(b"hello")
