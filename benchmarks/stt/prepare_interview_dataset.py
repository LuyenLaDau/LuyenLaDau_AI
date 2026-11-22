"""Freeze recordings with human transcripts; never synthesize reference text."""
import argparse
import shutil
from pathlib import Path
from .common import read_json, sha256_file, write_jsonl


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Dataset destination already exists")
    if output.is_relative_to(source):
        raise ValueError("Dataset destination must be outside source recordings")
    rows = []
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() not in {".wav", ".webm", ".ogg", ".mp4", ".m4a", ".mp3", ".flac"}:
            continue
        reference = path.with_suffix(".txt").read_text(encoding="utf-8").strip()
        relative = path.relative_to(source)
        group = relative.parts[0] if len(relative.parts) > 1 else "ungrouped"
        if not reference and group != "silence":
            raise ValueError("Empty reference is only allowed for the silence group")
        metadata = read_json(path.with_suffix(".json")) if path.with_suffix(".json").exists() else {}
        rows.append({**metadata, "sample_id": relative.as_posix(), "audio_path": relative.as_posix(),
                     "audio_sha256": sha256_file(path), "reference_text": reference,
                     "group": group, "language": metadata.get("language", "vi")})
    if not rows:
        raise ValueError("No recordings found")
    # Finish all validation before creating any output.
    output.mkdir(parents=True)
    for row in rows:
        destination = output / row["audio_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / row["audio_path"], destination)
    manifest = output / "manifest.jsonl"
    write_jsonl(manifest, rows)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(prepare(args.source, args.output))


if __name__ == "__main__":
    main()
