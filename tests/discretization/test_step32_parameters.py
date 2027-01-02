"""Verify the bundled Step-32 input and native validation of overrides."""

from hashlib import sha256
from pathlib import Path

import pytest

from examples.step32 import step32_parameters as configuration


FIXTURE = Path(configuration.__file__).with_name("step-32.prm")
TEMPERATURE = "Temperature polynomial degree"
EXPECTED = {
    "End time": 1e8,
    "Initial global refinement": 5,
    "Initial adaptive refinement": 2,
    "Time steps between mesh refinement": 10,
    "Generate graphical output": True,
    "Time steps between graphical output": 50,
    "Stabilization parameters": {"alpha": 2.0, "c_R": 0.5, "beta": 0.078},
    "Discretization": {
        "Stokes velocity polynomial degree": 2,
        TEMPERATURE: 2,
        "Use locally conservative discretization": True,
    },
}


def test_pinned_input_overrides_native_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    defaults = configuration.load_parameters()
    assert defaults["Initial global refinement"] == 2
    assert defaults["Generate graphical output"] is False
    assert defaults["Stabilization parameters"]["c_R"] == 0.11

    prm = configuration.load_bundled_parameters()
    assert prm.to_dict() == EXPECTED
    assert type(prm["End time"]) is float
    assert type(prm["Discretization"][TEMPERATURE]) is int

    overridden = configuration.load_bundled_parameters(
        overrides={"Discretization": {TEMPERATURE: 3}}
    )
    assert overridden["Discretization"][TEMPERATURE] == 3
    assert sha256(FIXTURE.read_bytes()).hexdigest() == (
        "f253ba3d14f212f8435553f758366870a43a9dd6fe361c70f3a0b46cf35d21ea"
    )


def test_local_view_remains_valid_across_updates_and_subsections():
    prm = configuration.load_parameters(
        overrides={"Discretization": {TEMPERATURE: 4}}
    )
    discretization = prm["Discretization"]
    assert discretization[TEMPERATURE] == 4
    prm.parse(FIXTURE)
    with prm.subsection("Stabilization parameters"):
        discretization[TEMPERATURE] = 3
        assert prm["c_R"] == 0.5
    assert prm["Discretization"][TEMPERATURE] == 3


@pytest.mark.parametrize(
    ("updates", "error"),
    [
        ({"No such subsection": {"alpha": 2.0}}, KeyError),
        ({"Discretization": {TEMPERATURE: True}}, TypeError),
        ({"Discretization": {TEMPERATURE: 0}}, ValueError),
        ({"Stabilization parameters": {"alpha": 2.1}}, ValueError),
    ],
)
def test_invalid_overrides_keep_the_prior_configuration(updates, error):
    prm = configuration.load_bundled_parameters()
    with pytest.raises(error):
        prm.update({"End time": 5e7, **updates})
    assert prm.to_dict() == EXPECTED
    with pytest.raises(error):
        prm.parse(FIXTURE, overrides=updates)
    assert prm.to_dict() == EXPECTED


def test_invalid_local_item_assignment_leaves_previous_value():
    prm = configuration.load_bundled_parameters()
    with pytest.raises(KeyError):
        prm["No such subsection"]
    with pytest.raises(TypeError):
        prm["Discretization"][TEMPERATURE] = True
    with pytest.raises(ValueError):
        prm["Discretization"][TEMPERATURE] = 0
    assert prm.to_dict() == EXPECTED
