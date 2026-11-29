"""Run a frozen manifest through one Whisper-compatible checkpoint."""

import argparse
import platform
import sys
import uuid
from pathlib import Path
from time import perf_counter

from .common import ARTIFACTS, append_jsonl, ensure_unique, read_json, read_jsonl, sha256_file, write_json


def validate_config(config: dict) -> None:
    if config.get("batch_size") != 1 or config.get("vad") is not False or config.get("prompt") is not None:
        raise ValueError("This baseline supports only batch_size=1, VAD=false, prompt=null")
    if config.get("num_beams") != 1 or config.get("task") != "transcribe":
        raise ValueError("This baseline supports only num_beams=1 and task=transcribe")
    if not isinstance(config.get("max_new_tokens", 225), int) or config.get("max_new_tokens", 225) <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if not config.get("id") or not config.get("model") or config.get("language") != "vietnamese":
        raise ValueError("Incomplete baseline config")


def run(config_path: Path, dataset_dir: Path, runs_dir: Path, limit: int | None, smoke: bool,
        run_dir: Path | None, device_request: str) -> Path:
    from huggingface_hub import HfApi, snapshot_download
    import soundfile
    import torch
    import transformers

    from .model_runner import WhisperRunner

    config = read_json(config_path)
    validate_config(config)
    manifest_path = dataset_dir / "dataset_manifest.jsonl"
    manifest = read_jsonl(manifest_path)
    ensure_unique(manifest, "sample_id")
    metadata = read_json(dataset_dir / "dataset_metadata.json")
    if sha256_file(manifest_path) != metadata["manifest_sha256"]:
        raise ValueError("Dataset manifest hash differs from metadata")
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        manifest = manifest[:limit]
    if smoke and limit is None:
        manifest = manifest[:10]
    device = "cuda" if device_request == "auto" and torch.cuda.is_available() else device_request
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    try:
        model_revision = HfApi().model_info(config["model"]).sha
        model_source = config["model"]
    except Exception:
        cached_snapshot = Path(snapshot_download(config["model"], local_files_only=True))
        model_revision = cached_snapshot.name
        model_source = str(cached_snapshot)
        print(f"Hub metadata unavailable; using cached model revision {model_revision}")
    expected = {
        **config,
        "model_revision": model_revision,
        "dataset": metadata["dataset"],
        "dataset_revision": metadata["revision"],
        "manifest_sha256": metadata["manifest_sha256"],
        "selected_ids": [row["sample_id"] for row in manifest],
        "device": device,
        "dtype": "float16" if device == "cuda" else "float32",
        "smoke": smoke,
        "normalization_note": "Raw transcripts stored; normalization applied during scoring",
    }
    if run_dir is None:
        run_dir = runs_dir / f"{config['id']}_{'smoke' if smoke else 'full'}_{uuid.uuid4().hex[:10]}"
        run_dir.mkdir(parents=True)
        write_json(run_dir / "config.json", expected)
    else:
        if not run_dir.is_dir() or read_json(run_dir / "config.json") != expected:
            raise ValueError("Cannot resume: run config, model revision or manifest differs")
    predictions_path = run_dir / "predictions.jsonl"
    previous = read_jsonl(predictions_path) if predictions_path.exists() else []
    ensure_unique(previous, "sample_id")
    selected = set(expected["selected_ids"])
    if any(row["sample_id"] not in selected for row in previous):
        raise ValueError("Existing predictions contain an ID outside the selected manifest")
    done = {row["sample_id"] for row in previous}
    pending = [row for row in manifest if row["sample_id"] not in done]
    if not pending:
        print(f"Already complete: {run_dir}")
        return run_dir
    write_json(run_dir / "environment.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "soundfile": soundfile.__version__,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    })
    load_start = perf_counter()
    runner = WhisperRunner(config, device, model_revision, model_source)
    load_s = perf_counter() - load_start
    write_json(run_dir / "timing.json", {"model_load_s": load_s})
    # Warm-up uses first pending audio; its measured result below is a fresh inference.
    runner.transcribe(dataset_dir / pending[0]["audio_path"])
    for index, row in enumerate(pending, 1):
        path = dataset_dir / row["audio_path"]
        if not path.is_file() or sha256_file(path) != row["audio_sha256"]:
            raise ValueError(f"Audio missing or changed: {row['sample_id']}")
        try:
            outcome = runner.transcribe(path)
            result = {"sample_id": row["sample_id"], "status": "ok", "error_type": None, **outcome}
        except Exception as exc:
            result = {
                "sample_id": row["sample_id"], "status": "error", "error_type": type(exc).__name__,
                "error_message": str(exc), "hypothesis_raw": "", "decode_resample_s": None,
                "inference_s": None, "audio_duration_s": row["duration_s"],
            }
        append_jsonl(predictions_path, result)
        if index % 25 == 0 or index == len(pending):
            print(f"{index}/{len(pending)} new clips processed; {run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--runs-dir", type=Path, default=ARTIFACTS / "runs")
    parser.add_argument("--run-dir", type=Path, help="Resume an existing run directory")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    print(run(args.config, args.dataset_dir, args.runs_dir, args.limit, args.smoke, args.run_dir, args.device))


if __name__ == "__main__":
    main()
