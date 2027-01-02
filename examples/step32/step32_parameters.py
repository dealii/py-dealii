"""Step-32 run settings shared by script, notebook and tests."""

from pathlib import Path

import dealii as d


# Mirror Parameters::declare_parameters in the pinned deal.II step-32.cc.
def declare_parameters():
    """Construct the native Step-32 defaults and validation patterns."""
    prm = d.ParameterHandler()
    prm.declare("End time", 1e8, d.Patterns.Double(0))
    prm.declare("Initial global refinement", 2, d.Patterns.Integer(0))
    prm.declare("Initial adaptive refinement", 2, d.Patterns.Integer(0))
    prm.declare("Time steps between mesh refinement", 10, d.Patterns.Integer(1))
    prm.declare("Generate graphical output", False, d.Patterns.Bool())
    prm.declare("Time steps between graphical output", 50, d.Patterns.Integer(1))

    with prm.subsection("Stabilization parameters"):
        prm.declare("alpha", 2.0, d.Patterns.Double(1, 2))
        prm.declare("c_R", 0.11, d.Patterns.Double(0))
        prm.declare("beta", 0.078, d.Patterns.Double(0))

    with prm.subsection("Discretization"):
        prm.declare("Stokes velocity polynomial degree", 2, d.Patterns.Integer(1))
        prm.declare("Temperature polynomial degree", 2, d.Patterns.Integer(1))
        prm.declare("Use locally conservative discretization", True, d.Patterns.Bool())

    return prm


def _load_local(path, overrides):
    prm = declare_parameters()
    if path is not None:
        prm.parse(path, overrides=overrides)
    elif overrides is not None:
        prm.update(overrides)
    return prm


def load_parameters(path=None, *, overrides=None, comm=None):
    """Load defaults, then the optional file, then explicit overrides.

    With a communicator all ranks call this function. Rank zero supplies the
    path and overrides, and broadcasts either typed settings or the failure
    before any rank constructs the simulation. Individual parameter reads
    and writes are local.
    """
    if comm is None:
        return _load_local(path, overrides)

    comm = d.Dimensions(3, comm=comm).comm
    is_root = comm.Get_rank() == 0
    payload = None
    if is_root:
        try:
            prm = _load_local(path, overrides)
            payload = (None, prm.to_dict())
        except Exception as error:
            payload = (f"{type(error).__name__}: {error}", None)

    error, settings = comm.bcast(payload, root=0)
    if error is not None:
        raise ValueError(f"Step-32 configuration failed on rank zero: {error}")
    if is_root:
        return prm
    return _load_local(None, settings)


def load_bundled_parameters(*, overrides=None, comm=None):
    """Load the original deal.II input from beside this bundled module."""
    path = Path(__file__).with_name("step-32.prm")
    return load_parameters(path, overrides=overrides, comm=comm)
