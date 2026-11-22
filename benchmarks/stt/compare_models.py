"""Paired STT comparisons require identical audio, references and decoding policy."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from .common import read_json, read_jsonl, sha256_file, write_json

CASES = {
    "whisper_auto": {"model": "openai/whisper-small", "revision": "973afd24965f72e36ca33b3055d56a652f456b4d"},
    "phowhisper_auto": {"model": "vinai/PhoWhisper-small", "revision": None},
}


def _indexed(rows):
    result = {row["sample_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate sample IDs in paired experiment")
    return result


def build_comparison(root):
    root = Path(root)
    experiment = read_json(root / "experiment.json")
    # Historical four-case experiments remain intact; compare only auto vs auto.
    names = [name for name in CASES if name in experiment["cases"]]
    if len(names) != 2:
        raise ValueError("Both auto-language model cases are required")
    results, metadata, predictions, scores = {}, {}, {}, {}
    for name in names:
        directory = root / name
        metadata[name] = read_json(directory / "run.json")
        for field in ("manifest_sha256", "selected_ids", "smoke"):
            if metadata[name][field] != experiment[field]:
                raise ValueError("Runs differ from experiment: " + field)
        predictions[name] = _indexed(read_jsonl(directory / "predictions.jsonl"))
        scores[name] = _indexed(read_jsonl(directory / "scores.jsonl"))
        expected_ids = set(experiment["selected_ids"])
        if set(predictions[name]) != expected_ids or set(scores[name]) != expected_ids:
            raise ValueError("Runs differ in evaluated sample IDs")
        results[name] = read_json(directory / "summary.json")["overall"]
    first, second = names
    for field in ("warmup", "normalization", "environment"):
        if metadata[first].get(field) != metadata[second].get(field):
            raise ValueError("Runs differ: " + field)
    for sample_id in experiment["selected_ids"]:
        left, right = predictions[first][sample_id], predictions[second][sample_id]
        if left["audio_sha256"] != right["audio_sha256"]:
            raise ValueError("Runs differ in audio hash")
        for name, prediction in ((first, left), (second, right)):
            response = prediction["response"]
            case = experiment["cases"][name]
            if response["model"] != case["model"] or (case["revision"] and response["revision"] != case["revision"]):
                raise ValueError("Run does not match its model revision")
            if response["config"].get("decode_language") != "auto":
                raise ValueError("Paired runs must both use automatic language detection")
        for field in ("language", "decode_language", "num_beams", "task", "max_new_tokens", "device", "dtype", "segment_seconds", "silence_rms"):
            if left["response"]["config"].get(field) != right["response"]["config"].get(field):
                raise ValueError("Runs differ in decoding configuration: " + field)
        for field in ("reference_raw", "N", "group", "language", "non_speech"):
            if scores[first][sample_id][field] != scores[second][sample_id][field]:
                raise ValueError("Runs differ in reference data: " + field)
    speech = [sample_id for sample_id in experiment["selected_ids"] if not scores[first][sample_id]["non_speech"]]
    N = sum(scores[first][sample_id]["N"] for sample_id in speech)
    deltas = [scores[first][sample_id]["word_errors"] - scores[second][sample_id]["word_errors"] for sample_id in speech]
    paired = {"first_fewer_errors": sum(delta < 0 for delta in deltas),
              "second_fewer_errors": sum(delta > 0 for delta in deltas), "ties": sum(delta == 0 for delta in deltas),
              "wer_delta_percentage_points_first_minus_second": 100 * sum(deltas) / N if N else None}
    result = {"results": results, "paired": {first + " vs " + second: paired}}
    write_json(root / "comparison.json", result)
    label = "SMOKE RUN: verifies the pipeline only" if experiment["smoke"] else "Paired STT experiment"
    lines = ["# " + label, "", "| Model | WER (%) | CER (%) |", "| --- | --- | --- |"]
    lines += [f"| {name} | {results[name].get('wer_percent')} | {results[name].get('cer_percent')} |" for name in names]
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def run(manifest, output, limit=None, resume=False, device="cpu", threads=4, warmup=True):
    manifest, output = Path(manifest), Path(output)
    selected = read_jsonl(manifest)
    selected = selected[:limit] if limit else selected
    expected = {"manifest_sha256": sha256_file(manifest), "selected_ids": [row["sample_id"] for row in selected],
                "smoke": limit is not None, "device": device, "threads": threads, "warmup": warmup}
    if resume:
        metadata = read_json(output / "experiment.json")
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("Experiment resume configuration differs")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Experiment output already exists")
        metadata = {**expected, "cases": CASES}
        write_json(output / "experiment.json", metadata)
    for name, case in CASES.items():
        command = [sys.executable, "-m", "benchmarks.stt.evaluate_application", "--manifest", str(manifest.resolve()),
                   "--output", str((output / name).resolve()), "--model", case["model"]]
        # Resume with the original immutable model commit, including PhoWhisper.
        revision = case["revision"]
        run_path = output / name / "run.json"
        if resume and run_path.exists():
            revision = read_json(run_path).get("revision", revision)
        if revision:
            command += ["--revision", revision]
        if limit:
            command += ["--limit", str(limit)]
        if resume:
            command.append("--resume")
        if warmup:
            command.append("--warmup")
        environment = {**os.environ, "STT_DEVICE": device, "STT_AUTO_DETECT_LANGUAGE": "true",
                       "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
        subprocess.run(command, check=True, env=environment)
    return build_comparison(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.manifest, args.output, args.limit, args.resume)


if __name__ == "__main__":
    main()
