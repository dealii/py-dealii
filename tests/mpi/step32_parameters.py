"""Run Step-32 configuration through MPI before constructing a simulation."""

from pathlib import Path
import sys
import tempfile

from mpi4py import MPI

STEP32 = Path(__file__).resolve().parents[2] / "examples" / "step32"
sys.path.insert(0, str(STEP32))
from step32_parameters import load_bundled_parameters, load_parameters


comm = MPI.COMM_WORLD
assert comm.Get_size() == 2
try:
    load_parameters(comm=MPI.COMM_NULL)
except ValueError as error:
    assert "COMM_NULL" in str(error)
else:
    raise AssertionError("An invalid communicator was accepted")

root = comm.Get_rank() == 0
degree = "Temperature polynomial degree"
input_file = STEP32 / "step-32.prm"
path = input_file if root else input_file.with_name("not-present.prm")
overrides = {"Discretization": {degree: 3 if root else 0}}
parameters = load_parameters(path, overrides=overrides, comm=comm)
assert parameters["Discretization"][degree] == 3
assert parameters["Initial global refinement"] == 5
assert parameters["Stabilization parameters"]["c_R"] == 0.5
assert all(settings == parameters.to_dict() for settings in comm.allgather(parameters.to_dict()))


def check_failure(load, expected):
    try:
        load()
    except ValueError as error:
        message = str(error)
    else:
        raise AssertionError("Invalid rank-zero settings appeared to succeed")
    assert expected in message
    assert comm.allgather(message) == [message, message]


check_failure(
    lambda: load_bundled_parameters(overrides={"Discretization": {degree: 0}}, comm=comm),
    "does not match the declared parameter pattern",
)
with tempfile.TemporaryDirectory() as temporary:
    broken = Path(temporary) / "bad.prm"
    if root:
        broken.write_text("subsection Unknown\n  set invalid = 1\nend\n", encoding="utf-8")
    check_failure(lambda: load_parameters(broken, comm=comm), "bad.prm")

# Mapping access remains local. This write on one rank performs no collective.
if root:
    parameters["Discretization"][degree] = 4
assert comm.allgather(parameters["Discretization"][degree]) == [4, 3]
