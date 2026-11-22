"""Corpus WER/CER scoring for saved offline inference results."""
import hashlib
import json
from pathlib import Path
from .common import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .evaluate_application import score_row, summarize
from .normalization import VERSION


def score(run, data):
    run, data = Path(run), Path(data)
    config = read_json(run / "config.json")
    manifest = data / "dataset_manifest.jsonl"
    if sha256_file(manifest) != config["manifest_sha256"]:
        raise ValueError("Manifest differs from inference run")
    if read_json(data / "dataset_metadata.json")["revision"] != config["dataset_revision"]:
        raise ValueError("Dataset revision differs")
    samples = {row["sample_id"]: row for row in read_jsonl(manifest)}
    predictions = read_jsonl(run / "predictions.jsonl")
    saved = {row["sample_id"]: row for row in predictions}
    if len(saved) != len(predictions) or set(saved) != set(config["selected_ids"]):
        raise ValueError("Duplicate, missing or unknown prediction IDs")
    rows = []
    for sample_id in config["selected_ids"]:
        prediction, sample = saved[sample_id], samples[sample_id]
        row = score_row(sample, prediction.get("hypothesis_raw", ""), prediction["status"],
                        sample["duration_s"], prediction.get("inference_s", 0) + prediction.get("decode_resample_s", 0))
        rows.append(row)
    result = {**summarize(rows), **{key: config[key] for key in (
        "dataset", "dataset_revision", "manifest_sha256", "smoke", "device", "dtype")},
        "normalization_version": VERSION,
        "selected_ids_sha256": hashlib.sha256(json.dumps(config["selected_ids"]).encode()).hexdigest(),
        "model_load_s": read_json(run / "timing.json")["model_load_s"]}
    successful = [sample_id for sample_id in config["selected_ids"] if saved[sample_id]["status"] == "ok"]
    duration = sum(samples[sample_id]["duration_s"] for sample_id in successful)
    result["rtf_inference"] = sum(saved[sample_id].get("inference_s", 0) for sample_id in successful) / duration if duration else None
    write_jsonl(run / "scores.jsonl", rows)
    write_json(run / "summary.json", result)
    return result
