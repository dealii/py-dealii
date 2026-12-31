"""Render the catalog index in the designated Start notebook cell."""

import re

import nbformat

from scripts.generate_notebooks import bundle_path

INDEX_CELL = "catalog-index"


def render(template, notebooks):
    start = nbformat.reads(template.decode("utf-8"), as_version=4)
    cells = [cell for cell in start.cells if cell.id == INDEX_CELL]
    if len(cells) != 1 or cells[0].cell_type != "markdown":
        raise ValueError(f"Start.ipynb needs one Markdown cell with ID {INDEX_CELL}")

    lines = []
    for collection, heading in (("native", "Native tutorials"), ("tutorial", "Porting of deal.II tutorials"),
                                ("gallery", "Code Gallery"), ("guide", "Guides")):
        lines.extend([f"## {heading}", ""])
        if collection == "tutorial":
            lines.extend(["[Open the tutorial map](https://dealii.github.io/py-dealii/tutorials/)", ""])
        first = len(lines)
        for entry, name in notebooks:
            if entry["collection"] == collection:
                title = re.sub(r"([\\\[\]<>`*_&])", r"\\\1", " ".join(entry["title"].split()))
                lines.append(f"- [{title}](downloads/{bundle_path(entry) / name})")
        if len(lines) == first:
            lines.append("No notebooks available yet.")
        lines.append("")
    cells[0].source = "\n".join(lines).rstrip()
    nbformat.validate(start)
    return start
