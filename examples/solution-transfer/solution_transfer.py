"""Transfer an affine field from two cells to a mesh with a hanging node."""

from pathlib import Path
from runpy import run_path


def main():
    guide = run_path(str(Path(__file__).resolve().parents[1]
                         / "guides" / "step6-solution-transfer" / "solution_transfer.py"))
    space, _ = guide["polynomial_transfer"]()
    print(f"Transferred the field to {space.triangulation.n_active_cells()} cells and {space.n_dofs} DoFs.")


if __name__ == "__main__":
    main()
