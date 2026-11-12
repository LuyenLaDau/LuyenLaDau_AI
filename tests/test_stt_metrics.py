import tempfile
import unittest
from pathlib import Path

from benchmarks.stt.common import read_jsonl, sha256_file, write_json, write_jsonl
from benchmarks.stt.normalization import edit_counts, measure, normalize
from benchmarks.stt.score_results import score


class MetricsTest(unittest.TestCase):
    def test_edit_operations(self):
        self.assertEqual(edit_counts("a b c".split(), "a x c".split()).substitution, 1)
        self.assertEqual(edit_counts("a b c".split(), "a c".split()).deletion, 1)
        self.assertEqual(edit_counts("a b c".split(), "a b x c".split()).insertion, 1)
        self.assertEqual(measure("Công nghệ", "Công nghệ")[0].rate, 0)

    def test_normalization_preserves_technical_symbols(self):
        self.assertEqual(normalize("Dùng C++, C# và .NET!"), "dùng c++ c# và .net")
        self.assertEqual(normalize("Điện toán"), "điện toán")

    def test_corpus_wer_and_failed_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            run = root / "run"
            run.mkdir()
            manifest = data / "dataset_manifest.jsonl"
            write_jsonl(manifest, [
                {"sample_id": "a", "reference_text": "một", "duration_s": 1},
                {"sample_id": "b", "reference_text": "một hai ba bốn năm sáu bảy tám chín mười", "duration_s": 2},
            ])
            digest = sha256_file(manifest)
            write_json(data / "dataset_metadata.json", {"revision": "dataset-sha"})
            write_json(run / "config.json", {
                "id": "test", "model": "test/model", "model_revision": "model-sha",
                "dataset": "test/data", "dataset_revision": "dataset-sha",
                "manifest_sha256": digest, "selected_ids": ["a", "b"],
                "device": "cpu", "dtype": "float32", "smoke": False,
            })
            write_json(run / "timing.json", {"model_load_s": 0.5})
            write_jsonl(run / "predictions.jsonl", [
                {"sample_id": "a", "status": "error", "hypothesis_raw": "", "error_type": "RuntimeError"},
                {"sample_id": "b", "status": "ok", "hypothesis_raw": "một hai ba bốn năm sáu bảy tám chín mười",
                 "decode_resample_s": 0.2, "inference_s": 1.0},
            ])
            result = score(run, data)
            self.assertEqual(result["N"], 11)
            self.assertAlmostEqual(result["wer_percent"], 100 / 11)
            self.assertEqual(result["failures"], 1)
            self.assertAlmostEqual(result["rtf_inference"], 0.5)
            self.assertEqual(len(read_jsonl(run / "scores.jsonl")), 2)


if __name__ == "__main__":
    unittest.main()
