#!/usr/bin/env bash
set -euo pipefail

host="${1:?host required}"
image="${2:?image digest required}"
case "$host" in
  app) service=backend; key=JAVA_IMAGE; repository=java; port=8080; health_path=/actuator/health/readiness ;;
  ai) service=ai; key=AI_IMAGE; repository=ai; port=8000; health_path=/health/ready ;;
  *) exit 2 ;;
esac
[[ "$image" =~ ^851854424341\.dkr\.ecr\.ap-southeast-1\.amazonaws\.com/lld-option-a/$repository@sha256:[a-f0-9]{64}$ ]] || exit 2

cd /opt/lld
backup=$(mktemp -d /opt/lld/.ci-rollback.XXXXXX)
cp release.json images.env "$backup/"

finish() {
  status=$?
  trap - EXIT
  if (( status != 0 )); then
    cp "$backup/release.json" "$backup/images.env" /opt/lld/
    docker compose --env-file images.env -f "compose.$host.yml" pull --quiet "$service" || true
    docker compose --env-file images.env -f "compose.$host.yml" up -d --no-deps "$service" || true
    echo "Rollout failed; previous image restored." >&2
  fi
  rm -rf -- "$backup"
  exit "$status"
}
trap finish EXIT

python3 - "$key" "$image" <<'PY'
import json
import os
from pathlib import Path
import sys

key, image = sys.argv[1:]
release_path = Path("release.json")
release = json.loads(release_path.read_text())
release[key] = image
temporary = Path("release.json.next")
temporary.write_text(json.dumps(release, indent=2) + "\n")
temporary.chmod(0o600)
os.replace(temporary, release_path)

env_path = Path("images.env")
lines = env_path.read_text().splitlines()
matches = [index for index, line in enumerate(lines) if line.startswith(key + "=")]
if len(matches) != 1:
    raise ValueError("Expected exactly one image entry")
lines[matches[0]] = key + "=" + image
temporary = Path("images.env.next")
temporary.write_text("\n".join(lines) + "\n")
temporary.chmod(0o600)
os.replace(temporary, env_path)
PY

registry="${image%%/*}"
aws ecr get-login-password --region ap-southeast-1 | docker login --username AWS --password-stdin "$registry" >/dev/null
docker compose --env-file images.env -f "compose.$host.yml" config --quiet
docker compose --env-file images.env -f "compose.$host.yml" pull --quiet "$service"
docker compose --env-file images.env -f "compose.$host.yml" up -d --no-deps "$service"

container_id=$(docker compose --env-file images.env -f "compose.$host.yml" ps -q "$service")
[[ -n "$container_id" ]]
container_ip=$(docker inspect "$container_id" | python3 -c 'import json,sys; networks=json.load(sys.stdin)[0]["NetworkSettings"]["Networks"]; print(next(value["IPAddress"] for value in networks.values() if value["IPAddress"]))')
url="http://$container_ip:$port$health_path"

for attempt in {1..36}; do
  if docker compose --env-file images.env -f "compose.$host.yml" ps --status running --services | grep -Fxq "$service" \
    && curl --fail --silent --show-error --max-time 8 "$url" >/dev/null; then
    echo "Rollout healthy: $host"
    exit 0
  fi
  sleep 5
done
echo "Health check did not pass: $host" >&2
exit 1
