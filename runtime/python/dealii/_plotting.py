"""Optional plotting adapters for native geometry, indices and fields."""

from importlib import import_module
from math import isfinite
from numbers import Integral, Real

import numpy as np

from .dimensions import _check_dimensions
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


def _draw_mesh(tria, ax, mapping=None):
    from matplotlib.collections import LineCollection

    if mapping is None:
        segments = tria._handle._active_face_segments()
    else:
        segments = tria._handle._mapped_active_face_segments(mapping)
    ax.add_collection(LineCollection(segments))
    ax.autoscale_view()
    ax.set_aspect("equal")


def plot_triangulation(tria, ax, *, mapping=None):
    operation = "Triangulation.plot"
    _check_mesh_dimensions(tria, operation)
    _check_dimensions(operation, mapping, expected=(tria.dim, tria.spacedim))
    ax = _axes(ax, operation)
    _draw_mesh(tria, ax, mapping)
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


def _validate_vector_plot(components, spacedim, mode, component, scale):
    if mode is not None and (not isinstance(mode, str) or mode not in ("magnitude", "warp", "arrows")):
        raise ValueError("Function.plot() mode must be 'magnitude', 'warp', or 'arrows'")
    if not components and (mode is not None or component is not None or scale is not None):
        raise ValueError("Function.plot() component, mode, and scale require a vector Function")
    if component is not None:
        if isinstance(component, bool) or not isinstance(component, Integral):
            raise TypeError("Function.plot() component must be an integer")
        if not 0 <= component < components:
            raise ValueError(f"Function.plot() component must be between 0 and {components - 1}")
        if mode is not None:
            raise ValueError("Function.plot() component is incompatible with an explicit mode")
    if mode in ("warp", "arrows") and components != spacedim:
        raise ValueError("Function.plot() warp and arrows require one component per physical dimension")
    if scale is not None:
        if mode != "warp":
            raise ValueError("Function.plot() scale is only available in warp mode")
        if isinstance(scale, bool) or not isinstance(scale, Real) or not isfinite(scale):
            raise ValueError("Function.plot() scale must be a finite real number")


def _vector_plot_grid(grid, components, spacedim, mode, component, scale, pyvista):
    if 1 < components < spacedim:
        # DataOut exports non-geometric vectors as named scalar components.
        values = np.column_stack([grid.point_data[f"solution_{j}"] for j in range(components)])
    else:
        samples = np.asarray(grid.point_data["solution"])
        values = samples.reshape(grid.n_points, -1)[:, :components]
    values = values.astype(float, copy=False)

    display = grid.copy(deep=True)
    colors = np.linalg.norm(values, axis=1) if component is None else values[:, component]
    display.point_data["plot_values"] = colors
    glyphs = None
    if mode in ("warp", "arrows"):
        vectors = np.zeros((grid.n_points, 3))
        vectors[:, :components] = values
        if mode == "warp":
            display.points = grid.points + scale * vectors
        else:
            nonzero = colors > 0
            if np.any(nonzero):
                samples = pyvista.PolyData(grid.points[nonzero])
                samples.point_data["direction"] = vectors[nonzero]
                samples.point_data["magnitude"] = colors[nonzero]
                factor = 0.15 * grid.length / colors.max()
                glyphs = samples.glyph(orient="direction", scale="magnitude", factor=factor)
    return display, glyphs


def plot_function(field, *, show_edges, cmap, clim, title, window_size, component, mode, scale, mapping):
    tria = field.function_space.triangulation
    components = field.ufl_shape[0] if field.ufl_shape else 0
    _validate_vector_plot(components, tria.spacedim, mode, component, scale)
    scale = 1.0 if scale is None else float(scale)

    try:
        import pyvista
        from PIL import Image
    except ImportError as error:
        raise ImportError(
            "Function.plot() requires PyVista. Install it with pip install pyvista."
        ) from error

    from .dimensions import Dimensions

    output = Dimensions(tria.dim, tria.spacedim).DataOut(solution=field)
    if mapping is not None:
        output.build_patches(mapping=mapping)
    grid = output.to_pyvista()
    scalars, glyphs = "solution", None
    if components:
        grid, glyphs = _vector_plot_grid(grid, components, tria.spacedim, mode, component, scale, pyvista)
        scalars = "plot_values"
    # Subdivide Lagrange cells for rendering so interior samples contribute
    # to the image. Distinct patch point IDs preserve both sides of DG faces.
    # Keep the native grid for connectivity and mesh edges.
    surface = grid.extract_surface(nonlinear_subdivision=2, pass_pointid=False, pass_cellid=False)
    plotter = pyvista.Plotter(off_screen=True, window_size=window_size)
    try:
        plotter.set_background("white")
        plotter.add_mesh(surface, scalars=scalars, cmap=cmap, clim=clim, lighting=False,
                         smooth_shading=False, line_width=3, show_scalar_bar=True,
                         scalar_bar_args={
                             "title": title, "color": "black", "fmt": "%.3g",
                             "vertical": False, "position_x": 0.18, "width": 0.64,
                         })
        if show_edges and tria.dim > 1:
            plotter.add_mesh(grid.extract_all_edges(), color="black", scalars=None,
                             show_scalar_bar=False, line_width=1)
        if glyphs is not None:
            plotter.add_mesh(glyphs, color="black", scalars=None, show_scalar_bar=False)
        if mode == "warp":
            plotter.add_text(f"Displacement scale: {scale:g}x", position="upper_left",
                             font_size=9, color="black")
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
