"""Cell-local geometry, shape functions and field evaluation."""

from numbers import Integral

from .assembly import QGauss, _resolve_mapping
from .dimensions import _check_dimensions
from .model import FunctionSpace
from .model.objects import _native


_UPDATE_FLAGS = (
    "update_values", "update_gradients", "update_quadrature_points",
    "update_JxW_values", "update_hessians",
)


def FEValues(space_or_mapping, element_or_rule=None, quadrature=None, *, mapping=None, flags=None):
    """Create a cell evaluator from (space, rule) or (mapping, element, rule).

    Call reinit(cell) before reading data. Array results are independent,
    read-only snapshots, with quadrature first and derivatives in physical
    coordinates. Vector shapes place the component axis after the local DoF.
    """
    _check_dimensions("FEValues", space_or_mapping, element_or_rule, mapping)
    native = _native()
    layout = vector = None
    if isinstance(space_or_mapping, FunctionSpace):
        space = space_or_mapping
        if element_or_rule is not None:
            if quadrature is not None:
                raise TypeError("FEValues expects one quadrature argument")
            quadrature = element_or_rule
        space.validate_layout()
        mapping = _resolve_mapping(space.triangulation, mapping)
        element = space.finite_element
        layout = space.dof_handler._handle
        vector = bool(space.ufl_element().reference_value_shape)
    else:
        if mapping is not None:
            raise TypeError("FEValues expects one mapping argument")
        mapping, element = space_or_mapping, element_or_rule
        if not isinstance(mapping, native.Mapping):
            raise TypeError("Expected a dealii Mapping or FunctionSpace")
        if not isinstance(element, native.FiniteElement):
            raise TypeError("Expected a dealii finite element")

    if not isinstance(quadrature, QGauss):
        raise TypeError("FEValues expects a QGauss quadrature rule")
    if flags is None:
        flags = native._fe_values_default_flags
    elif isinstance(flags, bool) or not isinstance(flags, Integral):
        raise TypeError("FEValues flags must be an integer combination of update flags")
    if not 0 <= flags <= 0xFFFFFFFF:
        raise ValueError("unsupported FEValues update flags")
    return native._FEValues(mapping, element, quadrature.n, int(flags), layout, vector)


def __getattr__(name):
    if name in _UPDATE_FLAGS:
        return getattr(_native(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
