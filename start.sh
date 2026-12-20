#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
docker compose config --quiet
docker compose build train
if [[ "${1:-}" == "--from" ]]; then
    old="$(realpath -e -- "${2:?Pass the original DeliverIQ folder}")"
    [[ "$old" != "$(pwd -P)" ]] || { echo "Choose a separate V1 folder."; exit 2; }
    docker compose run --rm --no-deps -v "$old:/previous:ro" train python reuse.py
elif [[ $# -gt 0 ]]; then
    echo "Usage: bash start.sh [--from ../DeliverIQ]"
    exit 2
fi
docker compose up -d --no-build --pull never
docker compose ps -a
for i in {1..45}; do
    if docker compose exec -T api python -c "import urllib.request as u; print(u.urlopen('http://localhost:8000/api/health',timeout=5).read().decode())" 2>/dev/null; then
        printf '\nReady. See the localhost ports above. Default dashboard http://localhost:3000\n'
        exit 0
    fi
    sleep 2
done
docker compose logs --tail 30 api
exit 1
