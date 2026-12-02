"""Exercise the real STT HTTP contract and browser codecs without external services."""

import argparse
import json
import subprocess
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.common.config import settings
from app.domains.stt.router import router


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    headers = {"X-Internal-API-Key": settings.INTERNAL_API_KEY}
    results = {}
    for extension, codec in (("webm", "libopus"), ("ogg", "libopus"), ("mp4", "aac")):
        encoded = args.output / f"capture.{extension}"
        subprocess.run([settings.STT_FFMPEG, "-v", "error", "-y", "-i", str(args.audio),
                        "-c:a", codec, str(encoded)], check=True)
        response = client.post("/stt/transcriptions", files={"file": (encoded.name, encoded.read_bytes())},
                               data={"language": "vi"}, headers=headers)
        if response.status_code != 200:
            raise RuntimeError(f"{extension}: {response.status_code} {response.text}")
        result = response.json()
        if not result["text"].strip():
            raise RuntimeError(f"{extension}: unexpectedly empty transcript")
        results[extension] = {"status": response.status_code, **result}
    results["ready"] = client.get("/stt/status", headers=headers).json()
    (args.output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Real model HTTP smoke passed for WebM/Opus, Ogg/Opus, MP4/AAC", flush=True)


if __name__ == "__main__":
    main()
