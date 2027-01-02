"""Symbolic source and test domains for integration on a common refinement."""

from dataclasses import dataclass

import ufl


@dataclass(frozen=True)
class CommonDomains:
    source: ufl.Mesh
    test: ufl.Mesh

    def __post_init__(self):
        source, test = self.source, self.test
        if not isinstance(source, ufl.Mesh) or not isinstance(test, ufl.Mesh):
            raise TypeError("CommonMeasure requires two UFL Mesh domains")
        if source == test:
            raise ValueError("CommonMeasure requires distinct source and test domains")
        if (source.ufl_cell(), source.geometric_dimension) != (
            test.ufl_cell(), test.geometric_dimension
        ):
            raise ValueError("CommonMeasure requires matching reference cells and dimensions")

    def role(self, domain):
        """Return the domain's role in this ordered measure."""
        if domain == self.source:
            return "source"
        if domain == self.test:
            return "test"
        raise ValueError("Domain is outside the CommonMeasure pair")


def CommonMeasure(source, test, *, metadata=None):
    """Create a measure with distinct, ordered UFL source and test meshes."""
    domains = CommonDomains(source, test)
    return ufl.Measure("custom", domain=test, subdomain_data=domains, metadata=metadata)
