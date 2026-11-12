"""Download original FDDB archives without silently replacing annotations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile
from datetime import datetime, timezone
import urllib.request

FILES = {
    'FDDB-folds.tgz': 'https://vis-www.cs.umass.edu/fddb/FDDB-folds.tgz',
    'evaluation.tgz': 'https://vis-www.cs.umass.edu/fddb/evaluation.tgz',
    'originalPics.tar.gz': 'https://vis-www.cs.umass.edu/fddb/originalPics.tar.gz',
}


MIRROR_REVISION = '039e32dbad66518f2d33603eb7a54c9ff9f8ff44'
MIRROR_HASHES = {
    'FDDB-folds.tgz': '4f5a2ea975cfa9d47a988c2ad5149fd1c696eb9eaea39f5d4b52572596ca80e6',
    'originalPics.tar.gz': 'db1ba0de162bcbcaa2ac4eddd8befcd6201298c11a456e31a90ed37bf307bd5b',
}


def download(root, name, url, expected_hash=None):
    destination = root / name
    if not destination.exists():
        partial = destination.with_suffix(destination.suffix + '.part')
        request = urllib.request.Request(url, headers={'User-Agent': 'FDDB-research-benchmark/1.0'})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        partial.replace(destination)
    with destination.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if expected_hash and digest != expected_hash:
        raise ValueError(f'Archive hash mismatch: {name}')
    # data filter prevents archive paths/links escaping the intended dataset directory.
    target = root / 'originalPics' if name == 'originalPics.tar.gz' else root
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination) as archive:
        archive.extractall(target, filter='data')
    return {'file': name, 'url': url, 'sha256': digest,
            'bytes': destination.stat().st_size, 'recorded_utc': datetime.now(timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/fddb'))
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--mirror', action='store_true', help='Explicitly use pinned Hugging Face archive mirror; hashes verified')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.probe:
        for name, url in FILES.items():
            try:
                with urllib.request.urlopen(url, timeout=20) as response:
                    print(name, response.status, dict(response.headers), flush=True)
            except Exception as exc:
                print(name, type(exc).__name__, str(exc), flush=True)
        return
    # Individual records survive a failure downloading another archive.
    def task(item):
        name, url = item
        result = download(args.root, name, url, MIRROR_HASHES.get(name) if args.mirror else None)
        (args.root / (name + '.provenance.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result), flush=True)
    files = FILES if not args.mirror else {
        name: f'https://huggingface.co/datasets/tahirishaq10/fddb_dataset/resolve/{MIRROR_REVISION}/{name}'
        for name in MIRROR_HASHES
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(task, files.items()))


if __name__ == '__main__':
    main()
