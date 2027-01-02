"""Test-only ordered element descriptor for the hp feasibility pilot."""

from dataclasses import dataclass

import ufl


@dataclass(frozen=True)
class Entry:
    family: str
    degree: int
    continuity: str
    components: tuple = ()
    pullback_name: str = "identity"

    @property
    def shape(self):
        return (len(self.components),) if self.components else ()

    @property
    def bounds(self):
        if self.family == "FE_Nothing":
            return -1, 0
        if self.components:
            ranges = [component.bounds for component in self.components]
            return min(low for low, _ in ranges), max(high for _, high in ranges)
        return self.degree, self.degree


@dataclass(frozen=True)
class Family(ufl.AbstractFiniteElement):
    """Test-only ordered element descriptor with conservative embedded bounds."""

    entries: tuple[Entry, ...]

    def __post_init__(self):
        if not self.entries or len({entry.shape for entry in self.entries}) != 1:
            raise ValueError("An hp family needs entries with a common value shape")
        if {entry.pullback_name for entry in self.entries} != {"identity"}:
            raise ValueError("The hp pilot requires compatible identity pullbacks")

    def __str__(self):
        return repr(self)

    cell = ufl.quadrilateral
    pullback = ufl.identity_pullback

    @property
    def reference_value_shape(self):
        return self.entries[0].shape

    @property
    def embedded_subdegree(self):
        return min(entry.bounds[0] for entry in self.entries)

    @property
    def embedded_superdegree(self):
        return max(entry.bounds[1] for entry in self.entries)

    @property
    def sobolev_space(self):
        if all(entry.continuity == "H1" for entry in self.entries):
            return ufl.H1
        return ufl.L2

    @property
    def sub_elements(self):
        if not self.reference_value_shape:
            return ()
        return tuple(
            Family(tuple(entry.components[i] for entry in self.entries))
            for i in range(self.reference_value_shape[0])
        )
