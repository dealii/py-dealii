# %% [markdown] id="intro"
# # Generate a standalone reaction–diffusion kernel
#
# Start with the pointwise residual for a scalar field,
# $(\alpha u v + \nabla u\cdot\nabla v)\,dx$. The helper in the bundle
# constructs the residual with UFL element descriptions from Basix.
# Each kernel evaluation receives the
# field, its gradient and the reaction coefficient at one point.
#
# Run the cells or execute `python standalone_compiler.py` from the
# extracted bundle with `dealii-ufl`, `fenics-basix` and a C++17 compiler.

# %% id="setup"
from pathlib import Path

from dealii_ufl.forms import lower_form
from dealii_ufl.jit import compile_kernel, generate_header
from reaction_diffusion import pack, reaction_diffusion_residual

residual, _, _ = reaction_diffusion_residual()
form = lower_form(residual).pointwise

# %% [markdown] id="pointwise-kernel"
# ## Generate and evaluate the kernel
#
# The standalone header and the JIT wrapper use the same pointwise form.
# With $u=3$, $\nabla u=(4,-1)$ and $\alpha=2$, the three entries for
# $v$, $\partial_x v$ and $\partial_y v$ are $(6,4,-1)$. The application
# supplies the test values and gradients when it contracts these entries.

# %% id="kernel-result"
header = Path("kernel.hpp")
header.write_text(generate_header(form), encoding="utf-8")
kernel = compile_kernel(form, cache_dir=Path("jit"))
samples = pack(form, value=3.0, gradient=(4.0, -1.0), reaction=2.0)
print("Pointwise residual:", tuple(kernel(samples)))
print("Generated header:", header)
