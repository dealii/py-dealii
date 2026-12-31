"""Run the custom face jump example from the Step 6 guide."""

from pathlib import Path
from runpy import run_path


_guide = run_path(str(Path(__file__).resolve().parents[1]
                      / "guides" / "step6-flux-jump" / "flux_jump.py"))
_match_points = _guide["_match_points"]
flux_jump_squared = _guide["flux_jump_squared"]
make_patch = _guide["make_patch"]
main = _guide["main"]


if __name__ == "__main__":
    main()
