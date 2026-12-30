"""Regenerate the manual's convergence figure from the verified Poisson guide."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


site = Path(__file__).resolve().parents[1]
guide = site.parent / "docs" / "tutorials" / "poisson.md"
rows = re.findall(
    r"^\| (?:triangle|quadrilateral) \| ([PQ][12]) \| (polynomial|sine) \| (\d+) \| \d+ \| ([\de.-]+) \|",
    guide.read_text(encoding="utf-8"),
    flags=re.MULTILINE,
)

fig, ax = plt.subplots(figsize=(6.9, 4.4), dpi=160, facecolor="#f9f1e9")
fig.subplots_adjust(left=.18, right=.92, bottom=.22, top=.80)
ax.set_facecolor("#f9f1e9")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.grid(axis="y", color="#ded0c4", linewidth=.8)
ax.set_axisbelow(True)
for spine in ax.spines.values():
    spine.set_visible(False)

for degree, color, marker in (("P1", "#8d3746", "o"), ("P2", "#a16121", "^"),
                              ("Q1", "#405b8a", "D"), ("Q2", "#2c605d", "s")):
    solution = "sine" if degree == "Q2" else "polynomial"
    series = [(int(cells), float(error)) for space, profile, cells, error in rows
              if space == degree and profile == solution]
    if len(series) < 3:
        raise ValueError(f"{guide} lacks enough verification data for {degree}")
    cells, errors = zip(*series)
    ax.plot(cells, errors, color=color, marker=marker, linewidth=2.2, label=f"{degree} (sine)" if degree == "Q2" else degree)

ax.set_xticks(cells, labels=[str(value) for value in cells])
ax.tick_params(colors="#45332d", length=0, pad=6)
ax.set_xlabel("Subdivisions per axis", color="#45332d", labelpad=10)
ax.set_ylabel("L² error", color="#45332d", labelpad=10)
ax.legend(loc="upper right", frameon=False, labelcolor="#45332d")
fig.text(.18, .90, "Poisson convergence", fontsize=17, weight="bold", color="#32221d")
fig.savefig(guide.parent / "assets" / "poisson-convergence.png")
