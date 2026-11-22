"""Evaluate the application's own STT worker, preserving failed and silent clips."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from time import perf_counter

from .common import exclusive_run, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .normalization import VERSION, measure, normalize


def score_row(sample, hypothesis, status, duration_s, processing_s):
    reference = sample["reference_text"]
    # A failed request contributes all reference deletions, even if a caller
    # accidentally supplies a partial hypothesis for it.
    hypothesis = hypothesis if status == "ok" else ""
    words, chars = measure(reference, hypothesis)
    recognized = 0
    tokens = normalize(hypothesis).split()
    for term in sample.get("terms", []):
        target = normalize(term).split()
        recognized += bool(target) and any(tokens[i:i + len(target)] == target for i in range(len(tokens)))
    return {
        "sample_id": sample["sample_id"], "reference_raw": reference, "hypothesis_raw": hypothesis,
        "status": status, "group": sample.get("group", "ungrouped"), "language": sample.get("language", "vi"),
        "N": words.N, "S": words.substitution, "D": words.deletion, "I": words.insertion,
        "word_errors": words.errors, "char_N": chars.N, "char_errors": chars.errors,
        "non_speech": not bool(normalize(reference)), "terms_total": len(sample.get("terms", [])),
        "terms_recognized": recognized, "audio_duration_s": duration_s, "processing_s": processing_s,
    }


def summarize(rows):
    import numpy as np
    speech = [row for row in rows if not row["non_speech"]]
    N, char_N = sum(row["N"] for row in speech), sum(row["char_N"] for row in speech)
    terms = sum(row["terms_total"] for row in speech)
    latencies = [row["processing_s"] for row in rows if row["status"] == "ok"]
    return {
        "total": len(rows), "success": sum(row["status"] == "ok" for row in rows),
        "failures": sum(row["status"] != "ok" for row in rows), "N": N,
        "wer_percent": 100 * sum(row["word_errors"] for row in speech) / N if N else None,
        "cer_percent": 100 * sum(row["char_errors"] for row in speech) / char_N if char_N else None,
        "term_recall_percent": 100 * sum(row["terms_recognized"] for row in speech) / terms if terms else None,
        "non_speech": len(rows) - len(speech),
        "non_speech_with_text": sum(row["non_speech"] and bool(row["hypothesis_raw"]) for row in rows),
        "latency_p50_s": float(np.percentile(latencies, 50)) if latencies else None,
        "latency_p95_s": float(np.percentile(latencies, 95)) if latencies else None,
    }


def environment():
    values = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "transformers", "numpy", "soundfile"):
        try:
            values[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            values[package] = None
    return values


def _samples(manifest, limit):
    samples = read_jsonl(manifest)
    ids = [row["sample_id"] for row in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs in manifest")
    samples = samples[:limit] if limit else samples
    if not samples:
        raise ValueError("Manifest has no samples")
    for row in samples:
        path = (manifest.parent / row["audio_path"]).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError("Audio path escapes the frozen dataset")
        if sha256_file(path) != row["audio_sha256"]:
            raise ValueError("Audio hash does not match the frozen manifest")
        if row.get("language", "vi") not in {"vi", "en"}:
            raise ValueError("Unsupported sample language")
    return samples


def run(manifest, output, limit=None, warmup=False, resume=False, check_only=False):
    from app.common.config import settings
    from app.domains.stt import service
    manifest, output = Path(manifest), Path(output)
    samples = _samples(manifest, limit)
    metadata = {
        "manifest_sha256": sha256_file(manifest), "selected_ids": [row["sample_id"] for row in samples],
        "smoke": limit is not None, "warmup": warmup, "normalization": VERSION,
        "environment": environment(), "model": service.CONFIG["model"],
        "revision": settings.STT_MODEL_REVISION, "device": settings.STT_DEVICE,
        "auto_detect_language": settings.STT_AUTO_DETECT_LANGUAGE,
        "decoder": service.CONFIG, "segment_seconds": service.SEGMENT_SECONDS, "silence_rms": service.SILENCE_RMS,
    }
    if check_only and not resume:
        raise ValueError("--check-only requires --resume")
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError("Output already exists; choose another directory or use --resume")
    if resume:
        if read_json(output / "run.json") != metadata:
            raise ValueError("Resume configuration, environment or manifest differs")
        predictions = read_jsonl(output / "predictions.jsonl") if (output / "predictions.jsonl").exists() else []
    else:
        predictions = []
    selected = {row["sample_id"]: row for row in samples}
    saved = {row["sample_id"]: row for row in predictions}
    if len(saved) != len(predictions) or not saved.keys() <= selected.keys():
        raise ValueError("Duplicate or unknown saved sample IDs")
    for sample_id, prediction in saved.items():
        if prediction.get("audio_sha256") != selected[sample_id]["audio_sha256"]:
            raise ValueError("Saved prediction has different audio")
    missing = [row for row in samples if row["sample_id"] not in saved]
    if check_only:
        return {"saved": len(saved), "remaining": len(missing), "total": len(samples)}
    if not missing and (output / "scores.jsonl").exists() and (output / "summary.json").exists():
        return read_json(output / "summary.json")
    with exclusive_run(output / ".evaluation.lock"):
        # A second process may have finished between preflight and acquiring the lock.
        if resume and ((read_jsonl(output / "predictions.jsonl") if (output / "predictions.jsonl").exists() else []) != predictions):
            raise ValueError("Saved predictions changed during resume; retry")
        if not resume:
            write_json(output / "run.json", metadata)
        if warmup and missing:
            sample = missing[0]
            service.stt_service.transcribe((manifest.parent / sample["audio_path"]).read_bytes(), sample.get("language", "vi"))
        if resume and missing:
            events_path = output / "resume_events.json"
            events = read_json(events_path) if events_path.exists() else []
            write_json(events_path, events + [{"remaining": len(missing), "saved": len(saved)}])
        for sample in missing:
            started = perf_counter()
            try:
                response = service.stt_service.transcribe((manifest.parent / sample["audio_path"]).read_bytes(), sample.get("language", "vi"))
                prediction = {"status": "ok", "response": response}
            except Exception as error:
                prediction = {"status": "error", "error_type": type(error).__name__, "response": {}}
            prediction.update(sample_id=sample["sample_id"], audio_sha256=sample["audio_sha256"], processing_s=perf_counter() - started)
            saved[sample["sample_id"]] = prediction
            write_jsonl(output / "predictions.jsonl", [saved[row["sample_id"]] for row in samples if row["sample_id"] in saved])
        scores = [score_row(sample, saved[sample["sample_id"]]["response"].get("text", ""),
                            saved[sample["sample_id"]]["status"],
                            saved[sample["sample_id"]]["response"].get("audio_duration_s", sample.get("duration_s", 0)),
                            saved[sample["sample_id"]]["processing_s"]) for sample in samples]
        result = {"overall": summarize(scores), "groups": {group: summarize([row for row in scores if row["group"] == group]) for group in sorted({row["group"] for row in scores})}}
        write_jsonl(output / "scores.jsonl", scores)
        write_json(output / "summary.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--revision")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.model:
        from app.common.config import settings
        from app.domains.stt import service
        # Resolve a mutable model ref once and persist the exact commit used.
        from huggingface_hub import HfApi
        settings.STT_MODEL = args.model
        settings.STT_MODEL_REVISION = args.revision or HfApi().model_info(args.model).sha
        service.MODEL = args.model
        service.CONFIG = {**service.CONFIG, "model": args.model}
    print(json.dumps(run(args.manifest, args.output, args.limit, args.warmup, args.resume, args.check_only), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
