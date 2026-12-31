# %% [markdown]
# # Plot a quadratic
#
# The graph shows the values of x squared from zero to three.

# %% id="curve"
from matplotlib import pyplot as plt

points = [0, 1, 2, 3]
values = [x**2 for x in points]

plt.plot(points, values, marker="o")
plt.xlabel("x")
plt.ylabel("x squared")
plt.show()
