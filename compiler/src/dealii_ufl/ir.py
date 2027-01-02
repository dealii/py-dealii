"""Pointwise expression and slot types shared by form analysis and code generation."""

from dataclasses import dataclass
from typing import Literal


def _is_supported_expression_shape(shape):
    return (
        type(shape) is tuple
        and len(shape) <= 2
        and all(type(extent) is int and extent > 0 for extent in shape)
        and (len(shape) < 2 or shape[0] == shape[1])
    )


@dataclass(frozen=True)
class Slot:
    """One value or physical derivative component, optionally tied to a face side.

    A Hessian slot uses axis for the inner derivative and second_axis for
    the outer derivative, in physical coordinates. A mixed argument slot has
    a parent-local field number and, for vector values, a field-local component.
    """

    quantity: str
    component: tuple[int, ...] = ()
    axis: int | None = None
    side: Literal["+", "-"] | None = None
    second_axis: int | None = None
    field: int | None = None


@dataclass(frozen=True)
class Input:
    """A scalar sample of a field, constant, geometry value or particle property."""

    source: str
    number: int
    slot: Slot


@dataclass(frozen=True)
class Expr:
    """A scalar expression. Literals and input indices carry a value.

    A conditional takes a comparison (lt, le, gt or ge), then its two
    scalar branches. Comparisons are only valid as conditional predicates.
    """

    op: str
    args: tuple["Expr", ...] = ()
    value: float | int | None = None


@dataclass(frozen=True)
class MixedField:
    """One child of a mixed parent argument in its UFL component order."""

    path: tuple[int, ...]
    component_offset: int
    shape: tuple[int, ...]
    pullback: Literal["contravariant_piola", "identity"]


@dataclass(frozen=True)
class MixedArgumentLayout:
    """Field metadata ordered by argument number (test, then trial)."""

    arguments: tuple[tuple[MixedField, ...], ...]


@dataclass(frozen=True)
class ParticleProperty:
    """The name and shape of one discrete particle property."""

    name: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class DiscontinuousField:
    """The row-major value shape of one nonscalar L² form operand."""

    source: Literal["argument", "coefficient"]
    number: int
    shape: tuple[int, ...]


@dataclass(frozen=True)
class PointwiseForm:
    """One integrand after factoring out the test and trial arguments.

    Outputs have one entry for rank zero and one per test slot for rank one.
    Rank two uses a dense row-major array with test rows and trial columns.
    Interior facet slots list the plus side before the minus side on each axis.
    UFL lowering sets the reference cell and topological dimension. The
    existing dim argument describes the geometric dimension. Manually
    constructed forms default to a full-dimensional cell layout. The
    integration metadata describes the caller's dispatch for this kernel. Particle
    input numbers index the structural names and shapes in particle_properties.
    """

    dim: int
    rank: int
    inputs: tuple[Input, ...]
    test_slots: tuple[Slot, ...]
    trial_slots: tuple[Slot, ...]
    outputs: tuple[Expr, ...]
    reference_cell: str | None = None
    topological_dimension: int | None = None
    integral_type: Literal["cell", "exterior_facet", "interior_facet", "particle"] = "cell"
    subdomain_id: int | Literal["everywhere"] = "everywhere"
    quadrature_degree: int | None = None
    particle_properties: tuple[ParticleProperty, ...] = ()
    mixed_layout: MixedArgumentLayout | None = None
    scalar_type: Literal["float64", "complex128"] = "float64"
    discontinuous_fields: tuple[DiscontinuousField, ...] = ()

    def __post_init__(self):
        if self.topological_dimension is None:
            object.__setattr__(self, "topological_dimension", self.geometric_dimension)

    @property
    def geometric_dimension(self) -> int:
        """The number of physical coordinate axes and scalar gradient slots."""
        return self.dim


@dataclass(frozen=True)
class PointwiseExpression:
    """A physical expression with one scalar instruction per output component.

    Scalars have shape () and one output. Vectors have shape (n,) and n
    outputs in UFL component order. Square matrices have shape (n, n)
    and n*n outputs in row-major order. Outputs include structural zeros.
    """

    topological_dimension: int
    geometric_dimension: int
    reference_cell: str
    inputs: tuple[Input, ...]
    output_shape: tuple[int, ...]
    outputs: tuple[Expr, ...]
