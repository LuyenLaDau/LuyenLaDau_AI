"""Run knowledge-store tests against a disposable PostgreSQL + pgvector container."""
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import uuid

root = Path(__file__).resolve().parents[1]
name = "lld-ai-knowledge-test-" + uuid.uuid4().hex[:10]
password = secrets.token_hex(24)


def run(args, **kwargs):
    return subprocess.run(args, capture_output=True, **kwargs)


started = run(["docker", "run", "-d", "--rm", "--name", name, "--label", "lld.review=admin-ai-knowledge",
               "-e", "POSTGRES_USER=review", "-e", "POSTGRES_PASSWORD=" + password, "-e", "POSTGRES_DB=review",
               "-p", "127.0.0.1::5432", "pgvector/pgvector:pg16", "postgres", "-c", "lld.disposable=admin-ai-review"])
if started.returncode:
    print(started.stderr.decode(errors="replace")[-1500:])
    sys.exit(started.returncode)
try:
    for _ in range(60):
        if run(["docker", "exec", name, "pg_isready", "-U", "review"]).returncode == 0:
            break
        time.sleep(.5)
    port = run(["docker", "port", name, "5432"]).stdout.decode().strip().split(":")[-1]
    environment = dict(os.environ, LLD_KNOWLEDGE_TEST_DATABASE_URL=f"postgresql://review:{password}@127.0.0.1:{port}/review")
    result = run([sys.executable, "-m", "pytest", "-q", "tests/test_admin_knowledge_postgres.py"], cwd=root, env=environment)
    output = (result.stdout + result.stderr).replace(password.encode(), b"[temporary credential]")
    print(output.decode(errors="replace"))
    sys.exit(result.returncode)
finally:
    run(["docker", "stop", name])
