"""Optional Matplotlib adapters for native geometry and index snapshots."""

from importlib import import_module

from .dof_tools import DoFTools


def _check_mesh_dimensions(tria, operation):
    pair = tria.dim, tria.spacedim
    if pair != (2, 2):
        raise NotImplementedError(f"{operation} is unavailable for dimensions {pair}")


def _axes(ax, operation):
    try:
        import_module("matplotlib")
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        raise ImportError(f"{operation} requires Matplotlib. Install py-dealii[plot].") from error

    if ax is None:
        from matplotlib import pyplot

        _, ax = pyplot.subplots()
    return ax


def _draw_mesh(tria, ax):
    from matplotlib.collections import LineCollection

    ax.add_collection(LineCollection(tria._handle._active_face_segments()))
    ax.autoscale_view()
    ax.set_aspect("equal")


def plot_triangulation(tria, ax):
    operation = "Triangulation.plot"
    _check_mesh_dimensions(tria, operation)
    ax = _axes(ax, operation)
    _draw_mesh(tria, ax)
    return ax


def plot_dofs(dh, ax):
    operation = "DoFHandler.plot"
    tria = dh.triangulation
    _check_mesh_dimensions(tria, operation)
    points = DoFTools.map_dofs_to_support_points(dh)
    ax = _axes(ax, operation)
    _draw_mesh(tria, ax)
    for index, (x, y) in enumerate(points):
        ax.text(
            x, y, str(index), ha="center", va="center", fontsize=8, clip_on=True,
            bbox={"boxstyle": "square,pad=0.1", "facecolor": "white",
                  "edgecolor": "none", "alpha": 0.8},
        )
    return ax


def plot_sparsity(shape, pairs, ax):
    rows, columns = shape
    ax = _axes(ax, "SparsityPattern.plot")
    ax.plot(pairs[:, 1], pairs[:, 0], linestyle="none", marker=".", markersize=3)
    ax.set_xlim(-0.5, max(columns, 1) - 0.5)
    ax.set_ylim(max(rows, 1) - 0.5, -0.5)
    ax.set_aspect("equal")
    return ax
