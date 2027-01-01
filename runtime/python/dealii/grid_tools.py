"""Modify native triangulations and inspect active-cell ownership."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ._mesh_motion import _motion_backend
from .assembly import _resolve_mapping
from .dimensions import Dimensions, _check_dimensions, _native_backend
from .model.objects import DoFHandler, Function, Triangulation, _native


def _mesh_handle(tria, operation):
    if not isinstance(tria, Triangulation):
        raise TypeError("Expected a dealii Triangulation")
    _check_dimensions(f"GridTools.{operation}", tria)
    return tria._handle


def _subdomain_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value < np.iinfo(np.uintc).max:
        raise ValueError(f"{name} is outside the native subdomain ID range")
    return int(value)


def _cell_diameter(tria, mapping, operation):
    if not isinstance(tria, Triangulation):
        raise TypeError("Expected a dealii Triangulation")
    _check_dimensions(f"GridTools.{operation}", tria, mapping)
    if not tria.n_active_cells():
        raise ValueError("Cell diameters require a triangulation with active cells")
    mapping = _resolve_mapping(tria, mapping, allow_curved=True)
    return getattr(tria._handle, f"_{operation}")(mapping)


class GridTools:
    """Measure and modify native meshes and assign subdomains on serial meshes."""

    @staticmethod
    def minimal_cell_diameter(tria, *, mapping=None):
        """Return the smallest active cell's native mapped-vertex diameter."""
        return _cell_diameter(tria, mapping, "minimal_cell_diameter")

    @staticmethod
    def maximal_cell_diameter(tria, *, mapping=None):
        """Return the largest active cell's native mapped-vertex diameter."""
        return _cell_diameter(tria, mapping, "maximal_cell_diameter")


    @staticmethod
    def available_partitioners():
        """Return the partitioner names supported by this deal.II build."""
        return tuple(_native()._available_partitioners())

    @staticmethod
    def partition_triangulation(n_partitions, tria):
        """Partition the active cells using deal.II's default METIS algorithm."""
        mesh = _mesh_handle(tria, "partition_triangulation")
        _native()._partition_triangulation(
            mesh, _subdomain_number(n_partitions, "n_partitions"), False, True,
        )

    @staticmethod
    def partition_triangulation_zorder(n_partitions, tria, *, group_siblings=True):
        """Partition the active cells in Z-order, grouping siblings by default."""
        mesh = _mesh_handle(tria, "partition_triangulation_zorder")
        if not isinstance(group_siblings, bool):
            raise TypeError("group_siblings must be a bool")
        _native()._partition_triangulation(
            mesh, _subdomain_number(n_partitions, "n_partitions"), True, group_siblings,
        )

    @staticmethod
    def get_subdomain_association(tria):
        """Return the owning subdomain ID of each active cell in native order."""
        mesh = _mesh_handle(tria, "get_subdomain_association")
        return np.asarray(_native()._get_subdomain_association(mesh), dtype=np.uintc)

    @staticmethod
    def count_cells_with_subdomain_association(tria, subdomain_id):
        """Count active cells attached to a subdomain."""
        mesh = _mesh_handle(tria, "count_cells_with_subdomain_association")
        return _native()._count_cells_with_subdomain_association(
            mesh, _subdomain_number(subdomain_id, "subdomain_id"),
        )

    @staticmethod
    def move(tria, du):
        """Add a compatible vector Q1 displacement once per used vertex.

        The function must belong to the same triangulation. Cell identity and
        DoF ordering are preserved. Reinitialize geometry-dependent evaluators
        and mappings before using their data on the moved mesh.
        """
        _check_dimensions("GridTools.move", tria, du)
        if not isinstance(tria, Triangulation) or not isinstance(du, Function):
            raise TypeError("GridTools.move expects a triangulation and a displacement Function")
        function_space = du.function_space
        if function_space.triangulation is not tria:
            raise ValueError("the displacement belongs to a different triangulation")
        native = _motion_backend(tria)
        with tria.edit_vertices() as points:
            _, coefficients = du.snapshot()
            proposed = native._displaced_vertices(
                tria._handle, function_space.dof_handler._handle, coefficients,
            )
            if len(points):
                points[:] = proposed


@dataclass(frozen=True, slots=True)
class _Partition:
    """A rank's view of the current partition of a replicated triangulation."""

    comm: object
    rank: int
    size: int
    _tria: Triangulation
    _mesh_generation: int
    _partition_generation: int

    def locally_owned_dofs(self, dh):
        """Return this rank's IndexSet on a current DoF layout for the mesh."""
        from ._communicator import _validate_communicator

        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        if dh.triangulation is not self._tria:
            raise ValueError("the DoF handler belongs to a different triangulation")
        if (self._tria.generation != self._mesh_generation
                or self._tria._handle._partition_generation != self._partition_generation):
            raise ValueError("the partition view is stale; repartition the current triangulation")
        _validate_communicator(self.comm)
        dims = Dimensions(self._tria.dim, self._tria.spacedim)
        return dims.DoFTools.locally_owned_dofs_per_subdomain(dh)[self.rank]


def _partition_for_communicator(tria, comm, method):
    from ._communicator import _resolve_communicator

    owners = () if tria.comm is None else (tria,)
    _resolve_communicator(comm, owners=owners)
    if comm is None:
        raise ValueError("partition requires a live mpi4py communicator")
    if not isinstance(method, str) or method not in ("metis", "zorder"):
        raise ValueError("partition method must be 'metis' or 'zorder'")
    pair = tria.dim, tria.spacedim
    native = _native_backend(pair)
    partition = getattr(native, "_partition_triangulation", None)
    if partition is None:
        raise NotImplementedError(f"partition is unavailable for dimensions {pair}")

    rank = comm.Get_rank()
    size = comm.Get_size()
    mesh_generation = tria.generation
    partition_generation = partition(tria._handle, size, method == "zorder", True)
    return _Partition(comm, rank, size, tria, mesh_generation, partition_generation)
