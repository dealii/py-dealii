"""UFL symbols for named discrete samples on a particle source."""

from dataclasses import dataclass

import ufl

from .ir import ParticleProperty


@dataclass(frozen=True)
class _SampleElement(ufl.AbstractFiniteElement):
    _cell: ufl.Cell
    _shape: tuple[int, ...]

    pullback = ufl.identity_pullback
    sobolev_space = ufl.L2
    # UFL must retain requested derivatives so the compiler can reject them.
    embedded_superdegree = 1
    embedded_subdegree = 1
    sub_elements = ()

    @property
    def cell(self):
        return self._cell

    @property
    def reference_value_shape(self):
        return self._shape

    def __str__(self):
        return repr(self)


class _ParticlePropertySpace(ufl.FunctionSpace):
    """Keep provenance if UFL recreates a coefficient in the same space."""

    def __init__(self, source, property):
        self.source = source
        self.property = property
        super().__init__(
            source.domain, _SampleElement(source.domain.ufl_cell(), property.shape),
            label=property.name,
        )


class ParticleSamples:
    """Describe particle properties on one mesh without storing numerical samples.

    Create one source per runtime particle handler. Distinct sources on the
    same mesh remain distinct. Property shapes are tuples with up to two
    positive extents, with an empty tuple denoting a scalar.
    """

    def __init__(self, domain, properties):
        if not isinstance(domain, ufl.Mesh):
            raise TypeError("ParticleSamples requires a UFL Mesh domain")
        self._domain = domain
        self._coefficients = {}
        for name, shape in properties.items():
            if not isinstance(name, str) or not name:
                raise ValueError("A particle property name must be a nonempty string")
            if (not isinstance(shape, tuple) or len(shape) > 2
                    or any(type(n) is not int or n <= 0 for n in shape)):
                raise ValueError("Expected a scalar, vector or tensor particle property shape")
            property = ParticleProperty(name, shape)
            self._coefficients[name] = ufl.Coefficient(_ParticlePropertySpace(self, property))

    @property
    def domain(self):
        """Return the UFL mesh domain."""
        return self._domain

    def coefficient(self, name):
        """Return the UFL coefficient symbol for the named particle property."""
        return self._coefficients[name]


def ParticleMeasure(samples):
    """Build a UFL point-sum measure for one particle sample source."""
    if not isinstance(samples, ParticleSamples):
        raise TypeError("ParticleMeasure requires a ParticleSamples source")
    return ufl.Measure("custom", domain=samples.domain, subdomain_data=samples)


def _particle_property_space(coefficient):
    space = coefficient.ufl_function_space()
    return space if isinstance(space, _ParticlePropertySpace) else None
