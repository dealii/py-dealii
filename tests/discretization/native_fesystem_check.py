"""Compare the Python-bound mixed element's exact local order to deal.II."""

import subprocess
import sys

import _native as native


def main():
    rows = subprocess.check_output(
        [sys.argv[1], "--mixed-fesystem"], text=True
    ).splitlines()
    expected = [tuple(map(int, row.split())) for row in rows]
    mesh = native.Triangulation()
    mesh.generate_unit_square()
    fe = native.FESystem(native.FE_Q(2), 2, native.FE_Q(1), 1)
    layout = native.DoFHandler(mesh)
    layout.distribute_dofs(fe)
    assert (fe.n_components, fe.n_dofs_per_cell(), layout.n_dofs()) == expected[0]
    indices = next(iter(layout.active_cells())).dof_indices
    assert [
        (global_index, *fe.system_to_component_index(i))
        for i, global_index in enumerate(indices)
    ] == expected[1:]


if __name__ == "__main__":
    main()
