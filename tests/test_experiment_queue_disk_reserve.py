import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment_queue import available_disk_mib, run_locked


class QueueDiskReserve(unittest.TestCase):
    def test_low_disk_pauses_without_mutating_state(self):
        with TemporaryDirectory() as folder:
            p=Path(folder); log=io.StringIO()
            with patch("experiment_queue.available_disk_mib",return_value=123), contextlib.redirect_stdout(log):
                run_locked(SimpleNamespace(disk_reserve_mib=192),p,p)
            out=json.loads(log.getvalue())
            self.assertEqual(out["reason"],"disk_reserve")
            self.assertEqual(out["free_mib"],123)
            self.assertFalse((p/"queue.json").exists())

    def test_distinct_volumes_use_lower_free_space(self):
        with patch("experiment_queue.shutil.disk_usage",side_effect=[
            SimpleNamespace(free=198<<20),SimpleNamespace(free=151<<20)
        ]):
            self.assertEqual(available_disk_mib(Path(".")),151)
