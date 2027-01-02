"""Render opt-in VTK time-series results after one notebook execution."""

import base64
import hashlib
from html import escape
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from sys import float_info
from xml.etree import ElementTree

if __package__:
    from .notebook_webm import FRAME_MILLISECONDS, video
    from .tutorial_catalog import safe_relative
else:
    from notebook_webm import FRAME_MILLISECONDS, video
    from tutorial_catalog import safe_relative


OUTPUT_MIME = "application/vnd.dealii.time-series+json"
ROOT = "series/"
FRAME_SIZE = (640, 480)
MAX_FRAMES = 120
MAX_SOURCE_BYTES = 128 * 1024**2
MAX_MEDIA_BYTES = 16 * 1024**2
CAMERA_DIRECTIONS = {"xy": (0, 0, 1), "xz": (0, -1, 0), "yz": (1, 0, 0), "isometric": (1, 1, 1)}


def finite(value):
    return type(value) in (float, int) and abs(value) <= float_info.max


def settings(profile):
    required = {"pvd", "scalar", "association", "title", "time_unit"}
    optional = {"view", "markers", "cell"}
    if not isinstance(profile, dict) or not required <= profile.keys() <= required | optional:
        raise ValueError("time_series requires pvd, scalar, association, title and time_unit")
    path = profile["pvd"]
    if not safe_relative(path) or not path.endswith(".pvd"):
        raise ValueError("time_series pvd must be a bundle-relative .pvd path")
    if profile["association"] not in ("point", "cell"):
        raise ValueError("time_series association must be point or cell")
    for key in ("scalar", "title", "time_unit"):
        value = profile[key]
        if not isinstance(value, str) or not value.strip() or len(value) > 160 or not value.isprintable():
            raise ValueError(f"time_series {key} must be printable nonempty text")
    view = profile.get("view", "xy")
    if not isinstance(view, str) or view not in CAMERA_DIRECTIONS:
        raise ValueError("time_series view must be xy, xz, yz or isometric")
    markers = profile.get("markers", [])
    if not isinstance(markers, list) or len(markers) > 128 or any(
            not isinstance(point, list) or len(point) not in (2, 3) or not all(map(finite, point))
            for point in markers):
        raise ValueError("time_series markers must be up to 128 finite physical points")
    cell = profile.get("cell")
    if cell is not None and (not isinstance(cell, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cell)):
        raise ValueError("time_series cell must be a valid notebook code cell ID")
    return {**profile, "view": view,
            "markers": [point + [0.] * (3 - len(point)) for point in markers]}


def renderer_digest():
    here = Path(__file__).resolve().parent
    return hashlib.sha256((here / "notebook_series.py").read_bytes()
                          + (here / "notebook_webm.py").read_bytes()).hexdigest()


def source_files(root, collection):
    root = root.resolve()
    sources = {}
    total = 0

    def read(name, suffixes):
        nonlocal total
        if not safe_relative(name) or PurePosixPath(name).suffix not in suffixes:
            raise ValueError(f"invalid relative time-series asset {name!r}")
        candidate = root / name
        if name not in sources:
            if candidate.resolve() != candidate or not candidate.is_file():
                raise ValueError(f"missing or unsafe time-series asset {name}")
            total += candidate.stat().st_size
            if total > MAX_SOURCE_BYTES:
                raise ValueError("time-series source assets exceed the bundle size limit")
            sources[name] = candidate.read_bytes()
        return sources[name]

    def xml(name, suffix, vtk_type, child):
        data = read(name, (suffix,))
        if len(data) > 1024**2:
            raise ValueError(f"oversized time-series XML header in {name}")
        try:
            text = data.decode("utf-8-sig")
            if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
                raise ValueError(f"unexpected XML entity declaration in {name}")
            document = ElementTree.fromstring(text)
        except (ElementTree.ParseError, UnicodeDecodeError) as error:
            raise ValueError(f"invalid time-series XML in {name}") from error
        container = document.find(child)
        if document.tag != "VTKFile" or document.get("type") != vtk_type or container is None:
            raise ValueError(f"expected VTK {vtk_type} in {name}")
        return container

    frames = []
    groups = xml(collection, ".pvd", "Collection", "Collection").findall("DataSet")
    if not 3 <= len(groups) <= MAX_FRAMES:
        raise ValueError(f"time series requires between 3 and {MAX_FRAMES} accepted frames")
    for group in groups:
        try:
            time = float(group.attrib["timestep"])
        except (ValueError, KeyError) as error:
            raise ValueError("a time-series frame is missing its physical time") from error
        if not finite(time) or (frames and time <= frames[-1][0]):
            raise ValueError("accepted physical times must be finite and strictly increasing")
        if group.get("part", "0") != "0" or group.get("group", ""):
            raise ValueError("expected one VTU or PVTU snapshot at each accepted time")
        filename = group.get("file")
        if not safe_relative(filename):
            raise ValueError(f"invalid relative snapshot path {filename!r}")
        snapshot = (PurePosixPath(collection).parent / filename).as_posix()
        if snapshot in {name for _, name in frames}:
            raise ValueError(f"snapshot {snapshot} occurs at more than one accepted time")
        if snapshot.endswith(".pvtu"):
            pieces = xml(snapshot, ".pvtu", "PUnstructuredGrid", "PUnstructuredGrid").findall("Piece")
            if not pieces:
                raise ValueError(f"parallel snapshot {snapshot} has no pieces")
            for piece in pieces:
                name = piece.get("Source")
                if not safe_relative(name):
                    raise ValueError(f"invalid parallel snapshot piece {name!r}")
                read((PurePosixPath(snapshot).parent / name).as_posix(), (".vtu",))
        else:
            read(snapshot, (".vtu",))
        frames.append((time, snapshot))
    return frames, {f"{ROOT}source/{name}": data for name, data in sources.items()}


def plot_frames(root, frames, options):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import pyvista as pv

    scalar = options["scalar"]
    association = options["association"]
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    minimum, maximum = np.inf, -np.inf
    for _, name in frames:
        mesh = pv.read(root / name)
        data = getattr(mesh, f"{association}_data")
        if not mesh.n_cells or scalar not in data:
            raise ValueError(f"missing {association} scalar {scalar!r} in time-series frame {name}")
        values = np.asarray(data[scalar])
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(f"invalid scalar {scalar!r} in time-series frame {name}")
        bounds = np.asarray(mesh.bounds).reshape(3, 2)
        if not np.isfinite(bounds).all():
            raise ValueError(f"invalid physical bounds in time-series frame {name}")
        lower, upper = np.minimum(lower, bounds[:, 0]), np.maximum(upper, bounds[:, 1])
        minimum, maximum = min(minimum, values.min()), max(maximum, values.max())
    markers = np.asarray(options["markers"], dtype=float)
    if markers.size:
        lower, upper = np.minimum(lower, markers.min(axis=0)), np.maximum(upper, markers.max(axis=0))
    if minimum == maximum:
        minimum, maximum = (min(minimum, 0.), max(maximum, 0.)) if minimum else (0., 1.)
    center = (lower + upper) / 2
    radius = np.linalg.norm(upper - lower) / 2
    if not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0.:
        raise ValueError("time-series bounds must describe a finite, nonempty view")
    direction = np.asarray(CAMERA_DIRECTIONS[options["view"]])
    position = center + direction / np.linalg.norm(direction) * (4 * radius)
    up = (0, 1, 0) if options["view"] == "xy" else (0, 0, 1)
    font = ImageFont.load_default(size=20)
    height = FRAME_SIZE[1] - 42
    images = []
    plotter = pv.Plotter(off_screen=True, window_size=(FRAME_SIZE[0], height))
    try:
        for time, name in frames:
            plotter.clear()
            mesh = pv.read(root / name)
            plotter.set_background("white")
            plotter.add_mesh(mesh, scalars=scalar, preference=association, clim=(minimum, maximum),
                             cmap="viridis", scalar_bar_args={"title": scalar}, reset_camera=False)
            if markers.size:
                plotter.add_mesh(pv.PolyData(markers), color="#d81b60", style="points", point_size=12.,
                                 render_points_as_spheres=True, reset_camera=False)
            plotter.camera_position = (tuple(position), tuple(center), up)
            plotter.enable_parallel_projection()
            plotter.camera.parallel_scale = radius * 1.08
            plotter.camera.clipping_range = (radius, 8 * radius)
            pixels = plotter.screenshot(return_img=True)
            if pixels.shape[:2] != (height, FRAME_SIZE[0]):
                raise ValueError("time-series renderer did not honor the fixed resolution")
            image = Image.new("RGB", FRAME_SIZE, "white")
            image.paste(Image.fromarray(pixels), (0, 0))
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, height, FRAME_SIZE[0], FRAME_SIZE[1]), fill="#20252c")
            draw.text((14, height + 10), time_label(time, options["time_unit"]), font=font, fill="white")
            images.append(image)
    finally:
        plotter.close()
    return images, list(map(float, (*lower, *upper))), [float(minimum), float(maximum)]


def time_label(time, unit):
    value = repr(time).removesuffix(".0") if time else "0"
    return f"Physical time {value} {unit}"


def render(root, options):
    frames, assets = source_files(root, options["pvd"])
    images, bounds, scalar_range = plot_frames(root, frames, options)
    selected = (0, len(frames) // 2, len(frames) - 1)
    stills = []
    for index in selected:
        name = f"{ROOT}media/state-{index:03d}.png"
        with BytesIO() as stream:
            images[index].save(stream, format="PNG")
            assets[name] = stream.getvalue()
        stills.append({"index": index, "path": name})
    movie = f"{ROOT}media/animation.webm"
    assets[movie] = video(images)
    if sum(len(assets[name]) for name in assets if name.startswith(f"{ROOT}media/")) > MAX_MEDIA_BYTES:
        raise ValueError("rendered time-series media exceed the bundle size limit")
    series = {"times": [time for time, _ in frames], "stills": stills, "video": movie,
              "pvd": f"{ROOT}source/{options['pvd']}", "bounds": bounds, "scalar_range": scalar_range,
              "frame_milliseconds": FRAME_MILLISECONDS, "resolution": list(FRAME_SIZE)}
    return series, assets


def notebook_output(series, assets, options):
    def data_uri(path, mime):
        return f"data:{mime};base64,{base64.b64encode(assets[path]).decode('ascii')}"

    title = escape(options["title"], quote=True)
    stills = []
    for state in series["stills"]:
        label = escape(time_label(series["times"][state["index"]], options["time_unit"]), quote=True)
        stills.append(f'<figure><img src="{data_uri(state["path"], "image/png")}" alt="{title}, {label}">'
                      f'<figcaption>{label}</figcaption></figure>')
    poster = series["stills"][0]["path"]
    html = (f'<figure><video controls preload="metadata" aria-label="{title}" '
            f'poster="{data_uri(poster, "image/png")}" src="{data_uri(series["video"], "video/webm")}">'
            '</video><figcaption>Use the playback slider to inspect the physical time shown in each frame.</figcaption>'
            '</figure>' + "".join(stills))
    return {"text/html": html, "image/png": base64.b64encode(assets[poster]).decode("ascii"),
            OUTPUT_MIME: {"frame_count": len(series["times"])}}


def read_assets(manifest, read):
    if "time_series" not in manifest:
        return {}
    assets = {}
    total = 0
    for item in manifest["time_series"]["files"]:
        path = item["path"]
        if not safe_relative(path) or not path.startswith(ROOT) or path in assets:
            raise ValueError(f"invalid generated time-series path {path!r}")
        data = read(path)
        total += len(data)
        if total > MAX_SOURCE_BYTES + MAX_MEDIA_BYTES:
            raise ValueError("time-series assets exceed the bundle size limit")
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"changed time-series asset {path}")
        assets[path] = data
    return assets
