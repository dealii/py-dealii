# %% [markdown] id="intro"
# # Convergence tables
#
# These synthetic step-7-style data illustrate the table API without a PDE solve.
# When the mesh size halves and the error behaves like $Ch^p$,
# $\log_2(e_{i-1}/e_i)$ approaches the order $p$.

# %% id="uniform"
from IPython.display import display

from dealii import ConvergenceTable

uniform = ConvergenceTable()
for cycle, (l2, h1) in enumerate([(1, 1), (0.25, 0.5), (0.0625, 0.25)]):
    uniform.add_row(cycle=cycle, cells=4**cycle, L2=l2, H1=h1)
uniform.set_scientific("L2")
uniform.set_precision("L2", 3)
uniform.set_precision("H1", 3)
uniform.add_column_to_supercolumn("cycle", "mesh")
uniform.add_column_to_supercolumn("cells", "mesh")
uniform.evaluate_convergence_rates("L2", "log2")
uniform.evaluate_convergence_rates("H1", ConvergenceTable.reduction_rate_log2)
uniform.set_column_order(["mesh", "L2", "H1"])
display(uniform)

# %% [markdown] id="adaptive-note"
# The first row has no preceding error, so its rates are undefined.
# For adaptive refinement the mesh does not have a single halved step size.
# Keep the adaptive errors in a separate table with their cell counts.

# %% id="adaptive"
adaptive = ConvergenceTable()
for cells, l2, h1 in [(4, 0.8, 0.9), (7, 0.5, 0.7), (10, 0.32, 0.58)]:
    adaptive.add_row(cells=cells, L2=l2, H1=h1)
display(adaptive)
