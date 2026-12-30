# %% [markdown] id="intro"
# # Measured mesh example
#
# The quadraturefixture result is $2.5$ for the supplied [parameters](data/value.txt).
# See [Interpretation](#interpretation).
#
# <script>window.markdownPayload = true</script>

# %% id="measure"
from pathlib import Path
import struct
import zlib

from helper import integral

value = integral(float(Path("data/value.txt").read_text()))
print(f"Measured <value> = {value:.3f}")


def chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def measured_png(value):
    rows = bytearray()
    for y in range(12):
        rows.append(0)
        for x in range(20):
            rows.extend((45, 93, 159) if x < value * 4 and 3 <= y < 9 else (255, 255, 255))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 20, 12, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


if "get_ipython" in globals():
    import base64

    shell = get_ipython()
    shell.display_pub.publish({
        "application/json": {"integral": value},
        "text/plain": f"Integral = {value:.3f} m²",
        "text/html": ('<table onclick="window.tablePayload=true"><caption>Integral in m²</caption>'
                      '<thead><tr><th scope="col">Quantity</th><th scope="col">Value</th></tr></thead>'
                      f'<tbody><tr><th scope="row">Integral</th><td>{value:.3f}</td></tr></tbody></table>'
                      '<script>window.tablePayload=true</script>'
                      '<a href="java&#115;cript:alert(1)">Unsafe link</a>'),
    })
    shell.display_pub.publish({"text/latex": r"\int_0^1 f(x)\,dx = 2.5"})
    shell.display_pub.publish({"text/markdown": "The **unit interval** has length one."})
    shell.display_pub.publish(
        {"image/png": base64.b64encode(measured_png(value)).decode("ascii"),
         "application/vnd.jupyter.widget-view+json": {"model_id": "unavailable"}},
        metadata={"image/png": {"alt": "Blue bar for an integral of 2.5",
                                "caption": "Measured integral (m²) <static>"}},
    )

# %% [markdown] id="interpretation"
# ## Interpretation
#
# The independent reference is the area of a constant function on the unit interval.

# %% id="geometry"
if "get_ipython" in globals():
    get_ipython().display_pub.publish({
        "text/html": ('<figure><img src="assets/reference.svg" alt="Reference area" onerror="alert(1)">'
                      '<figcaption>Reference area from the external renderer</figcaption></figure>')
    })
