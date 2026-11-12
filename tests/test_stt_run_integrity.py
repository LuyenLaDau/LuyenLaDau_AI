import tempfile
import unittest
from pathlib import Path

from benchmarks.stt.build_report import build_report
from benchmarks.stt.common import write_json


class ReportIntegrityTest(unittest.TestCase):
    def test_rejects_different_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [root / "a", root / "b"]
            for index, run in enumerate(runs):
                write_json(run / "summary.json", {
                    "smoke": False, "dataset": "dataset", "dataset_revision": "rev",
                    "manifest_sha256": f"hash{index}", "selected_ids_sha256": "selected", "normalization_version": "v1",
                    "device": "cpu", "dtype": "float32", "total": 2,
                })
            with self.assertRaisesRegex(ValueError, "Runs differ"):
                build_report(runs, root / "report.md")


if __name__ == "__main__":
    unittest.main()
