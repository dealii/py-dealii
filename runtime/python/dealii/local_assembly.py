"""Evaluate reusable UFL kernels on individual active cells."""

from threading import Lock

from .assembly import (
    _bind, _check_spaces, _mapping_for_forms, _native_kernel, _quadrature_size,
    _reference_space,
)
from .dimensions import _check_dimensions
from .model.objects import _native


class LocalAssembler:
    """Assemble raw cell tensors for a rank 0, 1 or 2 form or a (2, 1) pair.

    Bind kernels and choose a common mapping and quadrature at construction.
    Every call sees committed Function and Constant revisions. Unchanged
    inputs share a snapshot across cells, and a pair shares one coherent
    set of revisions for the whole evaluation. Keep inputs fixed across the
    loop if every cell must use the same coefficients.
    """

    def __init__(self, form, L=None, *, mapping=None, quadrature=None,
                 cache_dir=None, compiler="c++"):
        _check_dimensions("LocalAssembler", form, L, mapping)
        forms = (form,) if L is None else (form, L)
        self._mapping = _mapping_for_forms(*forms, mapping=mapping)
        self._forms = tuple(_bind(f, cache_dir, compiler) for f in forms)
        ranks = tuple(f.lowered.pointwise.rank for f in self._forms)
        if L is not None and ranks != (2, 1):
            raise ValueError("LocalAssembler expects a bilinear form and a linear form")
        first = self._forms[0]
        self._space = _reference_space(first)
        self._geometry_only = ranks == (0,) and not first.lowered.coefficients
        self._vector_space = bool(self._space.ufl_element().reference_value_shape)
        self._quadrature_order = _quadrature_size(self._forms, self._space, quadrature)
        self._operands = tuple({
            id(operand): operand
            for bound in self._forms
            for operand in (*bound.lowered.coefficients, *bound.lowered.constants)
        }.values())
        self._lock = Lock()
        self._revisions = None
        self._refresh()

    def _refresh(self):
        revisions = tuple(operand._assembly_revision() for operand in self._operands)
        if revisions == self._revisions:
            return

        prepared = tuple(form.prepare() for form in self._forms)
        # Monotonic revisions bracket all snapshots, including both forms of a pair.
        if revisions != tuple(operand._assembly_revision() for operand in self._operands):
            raise RuntimeError("Local assembly inputs changed while taking a snapshot")
        for form in prepared:
            _check_spaces(form, self._space, allow_vector=True)
        kernels = [_native_kernel(form, component_aware=self._vector_space)
                   for form in prepared]
        self._evaluator = _native()._LocalCellAssembly(
            self._space.dof_handler._handle, self._mapping, self._quadrature_order,
            kernels, self._geometry_only,
        )
        self._revisions = revisions

    def assemble(self, cell):
        """Return a float, writable vector or matrix, or writable (matrix, vector)."""
        _check_dimensions("LocalAssembler.assemble", cell)
        with self._lock:
            self._space.validate_layout()
            self._refresh()
            tensors = self._evaluator.assemble(cell)
        return tensors[0] if len(tensors) == 1 else tuple(tensors)
