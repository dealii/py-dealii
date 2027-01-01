"""Check the particle UFL contract with a runtime-free synthetic source."""

import basix.ufl
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, ParticleMeasure, ParticleSamples, lower_form
from dealii_ufl.ir import Input, ParticleProperty, Slot


@pytest.fixture
def samples():
    cell = "quadrilateral"
    domain = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
    scalar = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", cell, 2))
    vector = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", cell, 2, shape=(2,)))
    return ParticleSamples(domain, {"charge": (), "force": (2,), "stress": (3, 2)}), scalar, vector


def test_particle_algebra_and_replacement(samples):
    source, scalar, vector = samples
    dp = ParticleMeasure(source)
    charge = source.coefficient("charge")
    test = ufl.TestFunction(scalar)
    field = ufl.Coefficient(scalar)
    replaced = ufl.Coefficient(charge.ufl_function_space())
    form = ufl.replace(charge * field * test * dp, {charge: replaced})
    (group,) = lower_form(form).groups
    assert group.particle_samples is source
    assert form.integrals()[0].subdomain_data() is source
    assert group.pointwise.integral_type == "particle"
    assert group.estimated_polynomial_degree is None
    assert group.pointwise.quadrature_degree is None
    assert group.pointwise.particle_properties == (ParticleProperty("charge", ()),)
    assert set(group.pointwise.inputs) == {
        Input("particle_property", 0, Slot("value")), Input("coefficient", 0, Slot("value"))
    }
    assert lower_form(form).coefficients == (field,)

    force = source.coefficient("force")
    (group,) = lower_form(ufl.inner(force, ufl.TestFunction(vector)) * dp).groups
    assert group.pointwise.test_slots == (Slot("value", (0,)), Slot("value", (1,)))
    assert group.pointwise.particle_properties == (ParticleProperty("force", (2,)),)

    x = ufl.SpatialCoordinate(source.domain)
    tensor = source.coefficient("stress")
    (group,) = lower_form((tensor[2, 1] + x[0]) * dp).groups
    assert group.pointwise.rank == 0
    assert set(group.pointwise.inputs) == {
        Input("particle_property", 0, Slot("value", (2, 1))),
        Input("coordinate", 0, Slot("value", (0,)))
    }
    assert group.pointwise.particle_properties == (ParticleProperty("stress", (3, 2)),)


def test_particle_and_ordinary_measures_keep_separate_groups(samples):
    source, scalar, _ = samples
    q = source.coefficient("charge")
    c = ufl.Coefficient(scalar)
    form = q * ParticleMeasure(source) + c * ufl.dx + c * ufl.ds + c("+") * ufl.dS
    groups = {g.pointwise.integral_type: g for g in lower_form(form).groups}
    assert set(groups) == {"particle", "cell", "exterior_facet", "interior_facet"}
    assert groups["particle"].particle_samples is source
    assert all(g.particle_samples is None for kind, g in groups.items() if kind != "particle")


def test_particle_measure_rejects_bad_sources_and_unsupported_algebra(samples):
    source, scalar, _ = samples
    second = ParticleSamples(source.domain, {"charge": ()})
    different_mesh = ufl.Mesh(source.domain.ufl_coordinate_element())
    foreign = ParticleSamples(different_mesh, {"charge": ()})
    q = source.coefficient("charge")
    p, v = ufl.TrialFunction(scalar), ufl.TestFunction(scalar)
    dp = ParticleMeasure(source)

    with pytest.raises(FormLoweringError, match="own source"):
        lower_form(q * ParticleMeasure(second))
    with pytest.raises(FormLoweringError, match="only one ParticleMeasure source"):
        lower_form(q * dp + second.coefficient("charge") * ParticleMeasure(second))
    with pytest.raises(FormLoweringError, match="foreign"):
        lower_form(v * ParticleMeasure(foreign))
    with pytest.raises(FormLoweringError, match="own source"):
        lower_form(q * ufl.dx)
    with pytest.raises(FormLoweringError, match="Spatial derivatives"):
        lower_form(q.dx(0) * dp)
    with pytest.raises(FormLoweringError, match="rank-one"):
        lower_form(q * p * v * dp)
    with pytest.raises(FormLoweringError, match="selectors or quadrature metadata"):
        lower_form(q * dp(degree=2))
    with pytest.raises(FormLoweringError, match="Unsupported integral type"):
        lower_form(1 * ufl.Measure("custom", domain=source.domain))
    with pytest.raises(ValueError, match="free indices"):
        source.coefficient("force")[ufl.Index()] * dp
    with pytest.raises(ValueError, match="shape"):
        ParticleSamples(source.domain, {"bad": (2, 0)})
    with pytest.raises(KeyError):
        source.coefficient("missing")
