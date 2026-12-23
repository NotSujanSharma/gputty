import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from gputty import kaggle
from gputty._common import Fatal


class KaggleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.directory = home / ".kaggle"
        self.directory.mkdir()
        for p in (patch.object(Path, "home", return_value=home), patch.dict(os.environ, KAGGLE_API_TOKEN="")):
            p.start()
            self.addCleanup(p.stop)

    def test_priority(self):
        (self.directory / "credentials.json").touch()
        (self.directory / "access_token").write_text("legacy\n")
        self.assertEqual(kaggle.token(), "legacy")
        os.environ["KAGGLE_API_TOKEN"] = " override "
        self.assertEqual(kaggle.token(), "override")

    def test_missing_login(self):
        with self.assertRaisesRegex(Fatal, "no Kaggle token"):
            kaggle.token()

    def test_missing_sdk(self):
        (self.directory / "credentials.json").touch()
        with patch.dict(sys.modules, {"kagglesdk.kaggle_client": None}):
            with self.assertRaisesRegex(Fatal, "kagglesdk"):
                kaggle.token()

    @unittest.skipUnless(sys.platform == "win32" and sys.version_info >= (3, 11), "bundled SDK")
    def test_cli_login(self):
        from kagglesdk.kaggle_creds import KaggleCredentials

        (self.directory / "credentials.json").touch()
        credentials = Mock()
        with patch.object(KaggleCredentials, "load", return_value=credentials):
            credentials.get_access_token.return_value = "renewed"
            self.assertEqual(kaggle.token(), "renewed")
            credentials.get_access_token.side_effect = ValueError("sensitive detail")
            with self.assertRaises(Fatal) as err:
                kaggle.token()
            self.assertNotIn("sensitive detail", str(err.exception))

    def test_rm_by_id(self):
        with patch.object(kaggle, "live_sessions", return_value=[{"id": 1}, {"id": 2}]), \
             patch.object(kaggle, "load_sessions", return_value=[{"id": 1}, {"id": 2}]), \
             patch.object(kaggle, "save_sessions") as save, patch.object(kaggle, "cancel_session") as stop:
            kaggle.main(["rm", "2"])
        stop.assert_called_once_with(2)
        save.assert_called_once_with([{"id": 1}])

    def test_gpu_flag(self):
        with patch("sys.stdin.isatty", return_value=True), patch("sys.stdout.isatty", return_value=True), \
             patch.object(kaggle, "live_sessions", return_value=[]), \
             patch.object(kaggle, "create_session", side_effect=Fatal("mock")) as create:
            with self.assertRaisesRegex(Fatal, "mock"):
                kaggle.main(["--gpu", "--notebook", "me/test"])
        create.assert_called_once_with("me/test", "NvidiaTeslaT4", True)
