"""Freeze the Technology test split as local audio and a manifest."""

import argparse
import re
from pathlib import Path

from .common import ARTIFACTS, ensure_unique, sha256_file, write_json, write_jsonl


def prepare(dataset_name: str, split: str, output: Path) -> None:
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi
    import soundfile as sf

    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "dataset_manifest.jsonl"
    if manifest_path.exists():
        raise FileExistsError(f"Manifest already exists: {manifest_path}; choose a new output directory")
    sha = HfApi().dataset_info(dataset_name).sha
    dataset = load_dataset(dataset_name, split=split, revision=sha, cache_dir=str(output / "cache"))
    dataset = dataset.cast_column("audio", Audio(decode=False))
    rows = []
    for record in dataset:
        sample_id = str(record["id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sample_id):
            raise ValueError(f"Unsafe sample ID: {sample_id!r}")
        reference = str(record["text"]).strip()
        if not reference:
            raise ValueError(f"Empty reference: {sample_id}")
        audio = record["audio"]
        raw_bytes = audio.get("bytes")
        if raw_bytes is None:
            source = Path(audio["path"])
            raw_bytes = source.read_bytes()
        suffix = Path(audio.get("path") or "clip.mp3").suffix.lower() or ".mp3"
        if suffix not in {".mp3", ".wav", ".flac"}:
            raise ValueError(f"Unexpected audio extension {suffix}: {sample_id}")
        path = output / "audio" / f"{sample_id}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw_bytes)
        try:
            info = sf.info(path)
        except Exception as exc:
            raise RuntimeError(f"Could not decode {path}; install libsndfile with MP3 support") from exc
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError(f"Invalid audio: {sample_id}")
        rows.append({
            "sample_id": sample_id,
            "audio_path": str(path.relative_to(output)).replace("\\", "/"),
            "audio_sha256": sha256_file(path),
            "reference_text": reference,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "frames": info.frames,
            "duration_s": info.duration,
            "published_duration_s": record.get("duration"),
        })
    ensure_unique(rows, "sample_id")
    if not rows:
        raise ValueError("Dataset split is empty")
    write_jsonl(manifest_path, rows)
    write_json(output / "dataset_metadata.json", {
        "dataset": dataset_name,
        "revision": sha,
        "split": split,
        "rows": len(rows),
        "duration_s": sum(row["duration_s"] for row in rows),
        "manifest_sha256": sha256_file(manifest_path),
        "license": "See dataset card; current card states CC BY-NC 4.0",
    })
    print(f"Prepared {len(rows)} clips, {sum(row['duration_s'] for row in rows):.1f} seconds: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="g-group-ai-lab/vi-asr-tech-test")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    prepare(args.dataset, args.split, args.output)


if __name__ == "__main__":
    main()
