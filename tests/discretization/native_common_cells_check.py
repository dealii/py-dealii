"""Compare installed common-cell cursors to independent deal.II fixtures."""

import subprocess
import sys

import _native as d


def mesh():
    result = d.Triangulation()
    result.subdivided_hyper_rectangle([2, 1], [0., 0.], [2., 1.], False)
    return result


def refine(grid, *, left, passes):
    for pass_number in range(passes):
        cut = .5 if left and pass_number else 1.
        for cell in grid.active_cells():
            if (cell.center[0] < cut) == left:
                cell.set_refine_flag()
        grid.prepare_coarsening_and_refinement()
        grid.execute_coarsening_and_refinement()


def observed(cursor):
    return {(first.id, second.id) for first, second in cursor}


raw, active = set(), set()
for line in subprocess.check_output([sys.argv[1]], text=True).splitlines():
    phase, left, right = line.split()
    {"N": raw, "A": active}[phase].add((left, right))

first, second = mesh(), mesh()
refine(first, left=True, passes=2)
refine(second, left=False, passes=1)
assert observed(d._CommonMeshCells(first, second, False)) == raw
assert observed(d._CommonMeshCells(first, second, True)) == active
dofs = [d.DoFHandler(grid) for grid in (first, second)]
for layout in dofs:
    layout.distribute_dofs(d.FE_Q(1))
assert observed(d._CommonDofCells(*dofs, False)) == raw
assert observed(d._CommonDofCells(*dofs, True)) == active
assert observed(d._CommonDofCells(*reversed(dofs), True)) == {(right, left) for left, right in active}
