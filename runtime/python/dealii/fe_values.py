"""Cell and facet geometry, shape functions and field evaluation."""

from numbers import Integral

from .assembly import _resolve_mapping
from .dimensions import _check_dimensions
from .model import FunctionSpace
from .model.objects import _native
from .quadrature import _native_quadrature


_UPDATE_FLAGS = (
    "update_values", "update_gradients", "update_quadrature_points",
    "update_JxW_values", "update_hessians", "update_normal_vectors",
)


def FEValues(space_or_mapping, element_or_rule=None, quadrature=None, *, mapping=None, flags=None):
    """Create a cell evaluator from (space, rule) or (mapping, element, rule).

    Call reinit(cell) to resolve the rule on the cell before reading data.
    Array results are independent read-only snapshots, with quadrature first
    and derivatives in physical coordinates. Vector shapes place the
    component axis after the local DoF. Sampled vector gradients have shape
    (n_points, n_components, dim), with the physical derivative axis last.
    Multigrid level cells support geometry and basis evaluation, including on
    refined parents.
    Use evaluate(expression) to sample a real scalar UFL coordinate expression
    in quadrature order. Coordinate inputs require update_quadrature_points.
    """
    return _evaluator("FEValues", space_or_mapping, element_or_rule, quadrature, mapping, flags)


def FEFaceValues(space_or_mapping, element_or_rule=None, quadrature=None, *, mapping=None, flags=None):
    """Create a face evaluator from (space, rule) or (mapping, element, rule).

    Call reinit(cell, face_no). The one-dimensional rule yields physical
    points, weights and outward unit normals in addition to shape and field data.
    Use evaluate(expression) to sample a real scalar UFL expression of the
    current points and normals. Coordinate and normal inputs require their
    respective update flags. Samples are returned in quadrature order.
    """
    return _evaluator("FEFaceValues", space_or_mapping, element_or_rule, quadrature, mapping, flags)


def FESubfaceValues(space_or_mapping, element_or_rule=None, quadrature=None, *, mapping=None,
                    flags=None):
    """Create a subface evaluator from (space, rule) or (mapping, element, rule).

    Call reinit(coarse_cell, face_no, subface_no) on an active cell bordering
    a refined neighbor. The rule uses reference face coordinates. Normals
    point out of the coarse cell.
    """
    return _evaluator("FESubfaceValues", space_or_mapping, element_or_rule, quadrature, mapping, flags)


def _evaluator(name, space_or_mapping, element_or_rule, quadrature, mapping, flags):
    _check_dimensions(name, space_or_mapping, element_or_rule, mapping)
    native = _native()
    layout = vector = None
    geometry_only = False
    if isinstance(space_or_mapping, FunctionSpace):
        space = space_or_mapping
        if element_or_rule is not None:
            if quadrature is not None:
                raise TypeError(f"{name} expects one quadrature argument")
            quadrature = element_or_rule
        space.validate_layout()
        mapping = _resolve_mapping(space.triangulation, mapping, allow_curved=True)
        element = space.finite_element
        layout = space.dof_handler._handle
        vector = bool(space.ufl_element().reference_value_shape)
    else:
        if mapping is not None:
            raise TypeError(f"{name} expects one mapping argument")
        mapping, element = space_or_mapping, element_or_rule
        if not isinstance(mapping, native.Mapping):
            raise TypeError("Expected a dealii Mapping or FunctionSpace")
        if name != "FESubfaceValues":
            if element is None:
                element = native.FE_Nothing()
            elif quadrature is None and not isinstance(element, native.FiniteElement):
                quadrature, element = element, native.FE_Nothing()
        geometry_only = isinstance(element, native.FE_Nothing)
        if not isinstance(element, native.FiniteElement):
            raise TypeError("Expected a dealii finite element")

    rule = _native_quadrature(quadrature)
    if flags is None:
        if geometry_only:
            flags = native.update_quadrature_points | native.update_JxW_values
            if name != "FEValues":
                flags |= native.update_normal_vectors
        else:
            flags = (native._fe_values_default_flags if name == "FEValues"
                     else native._fe_face_values_default_flags)
    elif isinstance(flags, bool) or not isinstance(flags, Integral):
        raise TypeError(f"{name} flags must be an integer combination of update flags")
    if not 0 <= flags <= 0xFFFFFFFF:
        raise ValueError(f"unsupported {name} update flags")
    return getattr(native, f"_{name}")(mapping, element, rule, int(flags), layout, vector)


def __getattr__(name):
    if name in _UPDATE_FLAGS:
        return getattr(_native(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
