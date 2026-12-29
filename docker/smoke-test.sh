#!/usr/bin/env bash
set -euo pipefail

image=${1:?Pass the locally built notebook image}
docker run --rm "$image" jupyter nbconvert --execute --to notebook \
    --ExecutePreprocessor.timeout=90 --output=/tmp/checked.ipynb Start.ipynb

container=$(docker run -d --rm -p 127.0.0.1::8888 "$image")
trap 'docker stop -t 3 "$container" >/dev/null || true' EXIT
port=$(docker port "$container" 8888/tcp | cut -d: -f2)
url=http://127.0.0.1:$port
# Docker can accept and reset a connection before Jupyter binds its port.
for attempt in {1..60}; do
    if curl -fs --max-time 2 "$url/login" >/dev/null; then
        break
    fi
    if [[ $attempt == 60 ]]; then
        echo "Jupyter did not become ready" >&2
        exit 1
    fi
    sleep 1
done
# Keep the server token out of CI logs.
token=$(docker exec "$container" python -c \
    'from jupyter_server.serverapp import list_running_servers
print(next(list_running_servers())["token"])')
test -n "$token"
test "$(curl -s -o /dev/null -w '%{http_code}' "$url/api/contents/Start.ipynb")" = 403
curl -fsS -H "Authorization: token $token" "$url/api/contents/Start.ipynb" |
    python3 -c 'import json, sys
assert json.load(sys.stdin)["type"] == "notebook"'
landing=$(curl -fsSL -H "Authorization: token $token" -o /dev/null -w '%{url_effective}' "$url/")
test "$landing" = "$url/notebooks/Start.ipynb"
echo "Notebook execution, authentication and HTTP checks passed."
