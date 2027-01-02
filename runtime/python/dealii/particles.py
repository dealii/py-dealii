"""Serial particle storage and checked access on a fixed mesh."""

from collections.abc import Mapping
from math import prod
from numbers import Integral
from types import MappingProxyType

import numpy as np

from .assembly import _resolve_mapping
from .dimensions import _check_dimensions, _current_dimensions, _native_backend
from .model.objects import Triangulation, _real_array


def _backend(operation):
    pair = _current_dimensions()
    native = _native_backend(pair)
    if not hasattr(native, "_ParticleHandler"):
        raise NotImplementedError(f"{operation} is unavailable for dimensions {pair}")
    return native


def _particle_id(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("particle IDs must be integers")
    if not 0 <= value < np.iinfo(np.uint64).max:
        raise ValueError("particle ID exceeds the supported integer range")
    return int(value)


def _values(value, shape, description):
    array = _real_array(value)
    if array.shape != shape:
        raise ValueError(f"{description} must have shape {shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{description} must be finite")
    return array


def _property_layout(properties):
    if not isinstance(properties, Mapping):
        raise TypeError("properties must be a mapping from names to shapes")
    layout = {}
    count = 0
    for name, shape in properties.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("particle property names must be nonempty strings")
        if not isinstance(shape, tuple) or any(
            isinstance(axis, bool) or not isinstance(axis, Integral) or axis <= 0 for axis in shape
        ):
            raise ValueError("particle property shapes must be tuples of positive integers")
        shape = tuple(map(int, shape))
        end = count + prod(shape)
        if end > np.iinfo(np.uintc).max:
            raise ValueError("particle property slot count exceeds the native range")
        layout[name] = (shape, slice(count, end))
        count = end
    return layout, count


class Particle:
    """A detached native particle with an explicit ID and two coordinate pairs."""

    def __init__(self, location, reference_location, id, properties=()):
        native = _backend("Particle")
        raw = _real_array(properties)
        if raw.ndim != 1 or not np.isfinite(raw).all():
            raise ValueError("detached particle properties must be a finite vector")
        x = _values(location, (2,), "particle position")
        ref = _values(reference_location, (2,), "particle reference position")
        self._handle = native._Particle(x.tolist(), ref.tolist(), _particle_id(id), raw.tolist())

    @property
    def id(self):
        return self._handle.id

    @property
    def location(self):
        return np.asarray(self._handle.location, dtype=np.float64)

    @property
    def reference_location(self):
        return np.asarray(self._handle.reference_location, dtype=np.float64)

    @property
    def properties(self):
        """Return a float64 snapshot of the detached particle's slots."""
        return np.asarray(self._handle.properties(), dtype=np.float64)


class ParticleAccessor:
    """A checked reference to a stored particle.

    Insertion invalidates existing accessors. The ID persists but the local
    storage index is only valid for the current generation. Arrays returned
    from this accessor are copies. Assign through properties or set_property
    to update the native storage without invalidating other accessors.
    """

    def __init__(self, handle, layout, count):
        self._handle = handle
        self._layout = layout
        self._count = count

    @property
    def id(self):
        return self._handle.id

    @property
    def local_index(self):
        return self._handle.local_index

    @property
    def location(self):
        return np.asarray(self._handle.location, dtype=np.float64)

    @property
    def reference_location(self):
        return np.asarray(self._handle.reference_location, dtype=np.float64)

    @property
    def cell(self):
        """Return the active triangulation cell containing this particle."""
        return self._handle.cell

    @property
    def properties(self):
        """Read all native property slots as an independent float64 vector."""
        return np.asarray(self._handle.properties(), dtype=np.float64)

    @properties.setter
    def properties(self, value):
        raw = _values(value, (self._count,), "particle properties")
        self._handle.set_properties(raw.tolist())

    def get_property(self, name):
        """Read one property with its declared shape, or a float for a scalar."""
        shape, slots = self._layout[name]
        values = self.properties[slots].reshape(shape)
        return values if shape else values.item()

    def set_property(self, name, value):
        """Write one property through the slots shared with raw access."""
        shape, slots = self._layout[name]
        raw = self.properties
        raw[slots] = _values(value, shape, f"property {name!r}").ravel()
        self.properties = raw


class ParticleHandler:
    """Store particles on a fixed serial triangulation.

    A named schema maps each field to a shape, using () for scalars. Native
    double slots follow declaration order and flatten each field in NumPy
    C order. Traversal follows native cell and storage order; batch insertion
    returns accessors in input order. Mesh adaptation or movement invalidates
    the handler. Keep the mesh fixed while its particles exist.
    """

    def __init__(self, tria, mapping=None, n_properties=None, *, properties=None):
        _check_dimensions("ParticleHandler", tria, mapping)
        native = _backend("ParticleHandler")
        if not isinstance(tria, Triangulation):
            raise TypeError("ParticleHandler expects a Triangulation")
        if n_properties is not None and properties is not None:
            raise TypeError("n_properties and properties are mutually exclusive")
        if properties is None:
            count = 0 if n_properties is None else n_properties
            if isinstance(count, bool) or not isinstance(count, Integral):
                raise TypeError("n_properties must be an integer")
            if not 0 <= count <= np.iinfo(np.uintc).max:
                raise ValueError("n_properties exceeds the native slot count range")
            layout = {}
        else:
            layout, count = _property_layout(properties)
        mapping = _resolve_mapping(tria, mapping, allow_curved=True)
        self._native = native
        self._count = int(count)
        self._layout = MappingProxyType(layout)
        self._handle = native._ParticleHandler(tria._handle, mapping, self._count)

    @property
    def n_properties(self):
        """Number of raw property slots per particle."""
        return self._count

    @property
    def properties(self):
        """Read-only mapping of property names to their declared shapes."""
        return MappingProxyType({name: shape for name, (shape, _) in self._layout.items()})

    @property
    def generation(self):
        """Storage generation checked by accessors and later batch operations."""
        return self._handle.generation

    def _accessor(self, handle):
        return ParticleAccessor(handle, self._layout, self._count)

    def __iter__(self):
        return iter(map(self._accessor, self._handle.particles()))

    def __len__(self):
        return self.n_locally_owned_particles()

    def n_locally_owned_particles(self):
        return self._handle.n_locally_owned_particles()

    def n_global_particles(self):
        return self._handle.n_global_particles()

    def get_next_free_particle_index(self):
        """Return one past the largest current persistent ID, or zero when empty."""
        return self._handle.get_next_free_particle_index()

    def update_cached_numbers(self):
        """Refresh native count and next-ID caches without invalidating accessors."""
        self._handle.update_cached_numbers()

    def _checked_cell(self, cell):
        if not isinstance(cell, self._native.TriangulationCell):
            raise TypeError("particle operations expect an active triangulation cell")
        return cell

    def n_particles_in_cell(self, cell):
        return self._handle.n_particles_in_cell(self._checked_cell(cell))

    def particles_in_cell(self, cell):
        return iter(map(self._accessor, self._handle.particles_in_cell(self._checked_cell(cell))))

    def _property_rows(self, properties, count):
        if properties is None:
            return np.zeros((count, self._count), dtype=np.float64)
        if not isinstance(properties, Mapping):
            return _values(properties, (count, self._count), "raw particle properties")
        if set(properties) != set(self._layout):
            raise ValueError("named particle property arrays must match the handler schema")
        rows = np.empty((count, self._count), dtype=np.float64)
        for name, (shape, slots) in self._layout.items():
            field = _values(properties[name], (count,) + shape, f"property {name!r}")
            rows[:, slots] = field.reshape(count, slots.stop - slots.start)
        return rows

    def insert_particle(self, particle, cell):
        """Insert a detached particle in an explicitly selected active cell."""
        if not isinstance(particle, Particle):
            raise TypeError("insert_particle expects a detached Particle")
        properties = particle.properties
        handle, = self.insert_particles(
            [particle.location], ids=[particle.id],
            properties=properties[None, :] if properties.size else None,
            cells=[cell], reference_locations=[particle.reference_location],
        )
        return handle

    def insert_particles(self, positions, *, properties=None, ids=None,
                         cells=None, reference_locations=None):
        """Insert one local batch and return accessors in input order.

        Supply both cells and reference_locations to select cell traces
        explicitly. Otherwise deal.II locates each point in the local mesh;
        on shared interfaces either matching cell may be selected. Named
        property arrays have shape (n,) followed by the declared field shape.
        IDs are persistent integers checked against the native particle index.
        """
        positions = _real_array(positions)
        if positions.shape == (0,):
            positions = positions.reshape(0, 2)
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("particle positions must have shape (n, 2)")
        count = len(positions)
        rows = self._property_rows(properties, count)
        indices = [] if ids is None else [_particle_id(value) for value in ids]
        if ids is not None and len(indices) != count:
            raise ValueError("particle ID count must match the number of positions")
        if (cells is None) != (reference_locations is None):
            raise ValueError("provide both cells and reference_locations for known-cell insertion")
        if cells is None:
            cells, references = [], []
        else:
            cells = [self._checked_cell(cell) for cell in cells]
            if len(cells) != count:
                raise ValueError("particle cell count must match the number of positions")
            references = _real_array(reference_locations)
            if references.shape == (0,):
                references = references.reshape(0, 2)
            references = _values(references, (count, 2), "reference positions").tolist()
        handles = self._handle.insert(positions.tolist(), indices, rows.tolist(), cells, references)
        return [self._accessor(handle) for handle in handles]


class Particles:
    """Native particle types in the planar serial runtime."""

    Particle = Particle
    ParticleAccessor = ParticleAccessor
    ParticleHandler = ParticleHandler
