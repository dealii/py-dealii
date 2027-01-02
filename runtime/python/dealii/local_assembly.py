"""Evaluate reusable UFL kernels on individual active cells and exterior faces."""

from numbers import Integral
from threading import Lock

import numpy as np

from .assembly import (
    AssembledSystem, _bind, _has_exterior_integrals, _has_interior_integrals,
    _integration_rules, _mapping_for_forms, _native_integral_batches, _reference_space,
)
from .dimensions import _check_dimensions
from .model.objects import _native


class LocalAssembler:
    """Assemble raw volume and exterior face tensors for a form or (2, 1) pair.

    Bind kernels and choose a common mapping at construction. Each call sees
    committed Function and Constant revisions. Unchanged inputs share a
    snapshot across calls, and a pair shares one coherent set of revisions
    per call. Keep inputs fixed across the loop to use the same coefficients
    on all entities. A supplied prescription must fit every integration
    entity in the form or pair. Custom point arrays for 2D cells and edges
    require two and one reference coordinates, respectively.
    """

    def __init__(self, form, L=None, *, mapping=None, quadrature=None,
                 cache_dir=None, compiler="c++"):
        _check_dimensions("LocalAssembler", form, L, mapping)
        forms = (form,) if L is None else (form, L)
        self._mapping = _mapping_for_forms(*forms, mapping=mapping)
        self._forms = tuple(_bind(f, cache_dir, compiler) for f in forms)
        self._ranks = tuple(f.lowered.rank for f in self._forms)
        if L is not None and self._ranks != (2, 1):
            raise ValueError("LocalAssembler expects a bilinear form and a linear form")
        first = self._forms[0]
        self._space = _reference_space(first)
        self._geometry_only = self._ranks == (0,) and not first.lowered.coefficients
        self._has_exterior = any(_has_exterior_integrals(f) for f in self._forms)
        self._has_interior = any(_has_interior_integrals(f) for f in self._forms)
        self._rules = _integration_rules(self._forms, self._space, quadrature)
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

        prepared = tuple(form.prepare_groups() for form in self._forms)
        # Monotonic revisions bracket all snapshots, including both forms of a pair.
        if revisions != tuple(operand._assembly_revision() for operand in self._operands):
            raise RuntimeError("Local assembly inputs changed while taking a snapshot")
        volume, exterior, interior = _native_integral_batches(prepared, self._rules, self._space)
        self._evaluator = _native()._LocalCellAssembly(
            self._space.dof_handler._handle, self._mapping, self._ranks,
            volume, exterior, self._geometry_only, interior,
        )
        self._revisions = revisions

    def _evaluate(self, method, cell, *args):
        _check_dimensions(f"LocalAssembler.{method}", cell)
        with self._lock:
            self._space.validate_layout()
            self._refresh()
            tensors = getattr(self._evaluator, method)(cell, *args)
        return tensors[0] if len(tensors) == 1 else tuple(tensors)

    def cell(self, cell):
        """Return the volume contribution as a float, writable array or pair."""
        return self._evaluate("cell", cell)

    def face(self, cell, face_no):
        """Return all matching exterior contributions on the given cell face."""
        if isinstance(face_no, bool) or not isinstance(face_no, Integral):
            raise TypeError("LocalAssembler.face expects an integer face index")
        if not 0 <= face_no < 2**63:
            raise IndexError("face index out of range")
        return self._evaluate("face", cell, int(face_no))

    def interior_face(self, face):
        """Return the joint global DoF indices and raw contribution on a dS face."""
        if not isinstance(face, _native().InteriorFace):
            raise TypeError("LocalAssembler.interior_face expects an InteriorFace")
        with self._lock:
            self._space.validate_layout()
            self._refresh()
            indices, tensors = self._evaluator.interior_face(
                face.plus_cell, face.plus_face, face.plus_subface,
                face.minus_cell, face.minus_face, face.minus_subface,
            )
        return tuple(indices), tensors[0] if len(tensors) == 1 else tuple(tensors)

    def assemble(self, cell):
        """Return the volume contribution for forms consisting of cell integrals."""
        if self._has_interior:
            raise ValueError("Use interior_face(face) for local interior facet integrals.")
        if self._has_exterior:
            raise ValueError(
                "LocalAssembler.assemble cannot include exterior integrals. "
                "Use cell(cell) and add face(cell, face_no) for each exterior face."
            )
        return self._evaluate("cell", cell)

    def assemble_workstream(self, constraints):
        """Assemble a bilinear/linear pair on the current layout with native threads.

        Pass a closed target from prepare_constraints using the same space and
        mapping. The call snapshots coefficients once, visits every active cell
        and matching exterior face, and returns a finalized AssembledSystem.
        Python callbacks must be resolved before entering this method.
        """
        _check_dimensions("LocalAssembler.assemble_workstream", constraints)
        if self._ranks != (2, 1):
            raise ValueError("WorkStream assembly requires a bilinear and a linear form")
        with self._lock:
            self._space.validate_layout()
            self._refresh()
            matrix, rhs, state = self._evaluator.assemble_workstream(constraints)
            return AssembledSystem._from_space(matrix, np.asarray(rhs), state, self._space)
