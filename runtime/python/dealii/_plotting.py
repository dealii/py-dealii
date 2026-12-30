"""Optional plotting adapters for native geometry, indices and fields."""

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


def plot_function(field, *, show_edges, cmap, clim, title, window_size):
    if field.ufl_shape:
        raise ValueError("Function.plot() requires a scalar Function")

    try:
        import pyvista
        from PIL import Image
    except ImportError as error:
        raise ImportError(
            "Function.plot() requires PyVista. Install it with pip install pyvista."
        ) from error

    from .dimensions import Dimensions

    tria = field.function_space.triangulation
    grid = Dimensions(tria.dim, tria.spacedim).DataOut(solution=field).to_pyvista()
    # Subdivide Lagrange cells for rendering so interior samples contribute
    # to the image. Keep the native grid for connectivity and mesh edges.
    surface = grid.extract_surface(nonlinear_subdivision=2, pass_pointid=False, pass_cellid=False)
    plotter = pyvista.Plotter(off_screen=True, window_size=window_size)
    try:
        plotter.set_background("white")
        plotter.add_mesh(surface, scalars="solution", cmap=cmap, clim=clim, lighting=False,
                         line_width=3, show_scalar_bar=True,
                         scalar_bar_args={
                             "title": title, "color": "black", "fmt": "%.3g",
                             "vertical": False, "position_x": 0.18, "width": 0.64,
                         })
        if show_edges and tria.dim > 1:
            plotter.add_mesh(grid.extract_all_edges(), color="black", scalars=None,
                             show_scalar_bar=False, line_width=1)
        if tria.spacedim < 3:
            plotter.view_xy()
            plotter.enable_parallel_projection()
        else:
            plotter.view_isometric()
        # Leave space for the scalar bar below the mesh.
        plotter.camera.zoom(0.85)
        return Image.fromarray(plotter.screenshot(transparent_background=False))
    finally:
        plotter.close()


def plot_sparsity(shape, pairs, ax):
    rows, columns = shape
    ax = _axes(ax, "SparsityPattern.plot")
    ax.plot(pairs[:, 1], pairs[:, 0], linestyle="none", marker=".", markersize=3)
    ax.set_xlim(-0.5, max(columns, 1) - 0.5)
    ax.set_ylim(max(rows, 1) - 0.5, -0.5)
    ax.set_aspect("equal")
    return ax
