# %% [markdown] id="intro"
# # Mean square of a sampled field
#
# The mean square is $\langle f^2 \rangle$.

# %% id="result"
import argparse
import os
from pathlib import Path
import resource
import sys

from measurements import mean_square

parser = argparse.ArgumentParser()
parser.add_argument("--label", default="short run")
# Restart & Run All in a standard ipykernel uses the script's defaults.
args = parser.parse_args([] if sys.argv[0].endswith("ipykernel_launcher.py") else None)
values = [float(value) for value in Path("data/samples.txt").read_text().split()]
if args.label == "full reference":
    values = [value * 2 for value in values]
assert "value" not in globals(), "kernel must be fresh"
value = mean_square(values)
print(f"{args.label}: {value:.2f} m²")
if "ipykernel" in sys.modules and sys.argv[0] == "step1.py":
    assert not os.environ.get("DISPLAY")
    assert not os.environ.get("GITHUB_TOKEN")
    assert os.environ["OMP_NUM_THREADS"] == "1"
    memory, _ = resource.getrlimit(resource.RLIMIT_AS)
    assert memory == 4096 * 1024**2
    print(Path.cwd())
    print("https://user:example-password@example.org/?token=" + "synthetic-token")
    Path("scratch.txt").write_text("Kernel output stays inside the temporary directory.")

# %% id="report"
from IPython.display import HTML, Math, display

display(HTML(f'<table style="color:red"><caption>Mean square [m²]</caption>'
             f'<tr><th scope="col">Quantity</th><th>Value</th></tr>'
             f'<tr><td>Mean square</td><td>{value:.2f}</td></tr></table>'))
display(Math(r"\langle f^2 \rangle = " + str(value)))
display({"application/json": {"mean_square": value}}, raw=True)

# %% id="figure"
import pyvista as pv

plotter = pv.Plotter(off_screen=True, window_size=(320, 240))
try:
    mesh = pv.Plane(i_resolution=1, j_resolution=1)
    mesh["Field [m]"] = [*values, *reversed(values)]
    plotter.add_mesh(mesh, scalars="Field [m]", show_edges=True)
    plotter.view_xy()
    if "ipykernel" in sys.modules:
        image = plotter.show(jupyter_backend="static", return_viewer=True)
        display(image, metadata={"image/png": {
            "alt": "A square colored by measured field values in meters",
            "caption": "Sampled scalar field [m]",
            "transient": "remove this metadata",
        }})
    else:
        plotter.screenshot("field.png")
finally:
    plotter.close()
