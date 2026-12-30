"""Pointwise expression and slot types shared by form analysis and code generation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    """One value or physical derivative component of a field."""

    quantity: str
    component: tuple[int, ...] = ()
    axis: int | None = None


@dataclass(frozen=True)
class Input:
    """A slot of an operand in the coefficient, constant or coordinate buffer."""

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
class PointwiseForm:
    """One integrand after factoring out the test and trial arguments.

    Outputs have one entry for rank zero and one per test slot for rank one.
    Rank two uses a dense row-major array with test rows and trial columns.
    UFL lowering sets the reference cell; manually constructed forms may omit it.
    """

    dim: int
    rank: int
    inputs: tuple[Input, ...]
    test_slots: tuple[Slot, ...]
    trial_slots: tuple[Slot, ...]
    outputs: tuple[Expr, ...]
    reference_cell: str | None = None
