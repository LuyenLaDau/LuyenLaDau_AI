"""Refuse comparisons across different datasets, subsets or normalization."""
from pathlib import Path
from .common import read_json


def build_report(runs, output):
    summaries = [read_json(Path(run) / "summary.json") for run in runs]
    if not summaries:
        raise ValueError("No runs supplied")
    for summary in summaries[1:]:
        for key in ("smoke", "dataset", "dataset_revision", "manifest_sha256", "selected_ids_sha256",
                    "normalization_version", "device", "dtype", "total"):
            if summary.get(key) != summaries[0].get(key):
                raise ValueError("Runs differ: " + key)
    lines = ["# " + ("SMOKE RUN" if summaries[0]["smoke"] else "STT benchmark"), "",
             "| Run | WER (%) | CER (%) | Failures |", "| --- | --- | --- | --- |"]
    lines += [f"| {Path(run).name} | {row.get('wer_percent')} | {row.get('cer_percent')} | {row.get('failures')} |" for run, row in zip(runs, summaries)]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summaries
