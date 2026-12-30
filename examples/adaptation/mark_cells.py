"""Compare two marking strategies using a Python indicator."""

import dealii as d


def run(mark):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [4, 2], (0, 0), (1, 1))
    eta = d.CellData(tria)
    for cell in tria.active_cells():
        x, y = cell.center
        weight = 100 if x < 0.25 and y < 0.5 else 1
        eta[cell] = weight * cell.diameter

    mark(tria, eta, refine_fraction=0.4, coarsen_fraction=0.0)
    requested = [cell.id for cell in tria.active_cells() if cell.refine_flag]
    print(f"{mark.__name__} marked {len(requested)} cells for refinement")
    tria.execute_coarsening_and_refinement()


if __name__ == "__main__":
    run(d.GridRefinement.refine_and_coarsen_fixed_number)
    run(d.GridRefinement.refine_and_coarsen_fixed_fraction)
