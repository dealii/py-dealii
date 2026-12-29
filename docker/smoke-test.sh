#!/usr/bin/env bash
set -euo pipefail

image=${1:?Pass the locally built notebook image}
docker run --rm -i --cpus=2 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    "$image" bash -se <<'CHECK'
python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import dealii
import dealii._native
import dealii_ufl

for name, module in (("py-dealii", dealii), ("dealii-ufl", dealii_ufl)):
    dist = distribution(name)
    assert Path(module.__file__).is_relative_to(Path(dist.locate_file("")))
    print(f"Installed {name} {dist.version}: {module.__file__}")
assert Path(dealii._native.__file__).is_file()
assert not Path("/home/dealii/source").exists()
assert not Path("/home/dealii/build").exists()
PY
for notebook in Start Poisson; do
    jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=180 \
        --output="/tmp/checked-$notebook.ipynb" "$notebook.ipynb"
done
python - <<'PY'
import json
from pathlib import Path
for notebook in ("Start", "Poisson"):
    nb = json.loads(Path(f"/tmp/checked-{notebook}.ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is not None
            for output in cell["outputs"]:
                assert output["output_type"] != "error"
                if output["output_type"] == "stream":
                    print("".join(output["text"]), end="")
PY
CHECK

container=$(docker run -d --rm --cpus=2 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -p 127.0.0.1::8888 "$image")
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
