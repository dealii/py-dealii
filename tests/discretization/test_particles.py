"""Check native fixed-mesh insertion, indexing and shared property slots."""

import gc

import numpy as np
import pytest

import dealii as d


def mesh_and_cells():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    return mesh, sorted(mesh.active_cells(), key=lambda cell: cell.center[0])


def test_constructor_counts_known_cathode_and_raw_property_update():
    mesh, (left, right) = mesh_and_cells()
    api = d.Dimensions(2)
    handler = api.Particles.ParticleHandler(mesh, api.MappingQ1(), n_properties=2)
    assert api.ParticleHandler is api.Particles.ParticleHandler
    assert len(handler) == handler.n_global_particles() == 0
    assert handler.get_next_free_particle_index() == 0
    assert list(handler) == list(handler.particles_in_cell(left)) == []
    cathode = api.Particles.Particle((0., .5), (0., .5), 13, (2., -3.))
    particle = handler.insert_particle(cathode, left)
    assert cathode.id == particle.id == 13
    np.testing.assert_array_equal(particle.location, [0., .5])
    np.testing.assert_array_equal(particle.reference_location, [0., .5])
    assert particle.cell.id == left.id
    assert handler.n_particles_in_cell(left) == len(handler) == handler.n_global_particles() == 1
    assert handler.n_particles_in_cell(right) == 0
    assert handler.get_next_free_particle_index() == 14
    assert [entry.id for entry in handler.particles_in_cell(left)] == [13]
    assert [entry.id for entry in handler] == [13]
    np.testing.assert_array_equal(particle.properties, [2., -3.])

    view = next(iter(handler))
    detached = view.properties
    detached[:] = 9.
    np.testing.assert_array_equal(particle.properties, [2., -3.])
    view.properties = [4., 7.]
    np.testing.assert_array_equal(particle.properties, [4., 7.])
    handler.update_cached_numbers()
    assert view.local_index == particle.local_index
    del mesh, handler, left, right
    gc.collect()
    assert view.cell.id == particle.cell.id


def test_named_and_raw_batch_slots_align_after_cell_grouping():
    mesh, cells = mesh_and_cells()
    handler = d.ParticleHandler(mesh, properties={"velocity": (2,), "charge": (), "stress": (2, 2)})
    reference = np.array([[.4, .25], [.2, .5], [.1, .6]])
    positions = reference + [[1., 0.], [0., 0.], [1., 0.]]
    velocities = np.array([[1., 2.], [3., 4.], [5., 6.]])
    charges = np.array([-1., -2., -3.])
    stresses = np.arange(12.).reshape(3, 2, 2)
    raw = np.column_stack((velocities, charges, stresses.reshape(3, 4)))
    batch = handler.insert_particles(
        positions, ids=[40, 4, 17], properties={
            "stress": stresses, "velocity": velocities, "charge": charges,
        },
    )
    specified = d.ParticleHandler(mesh, n_properties=7)
    for position, unit, cell, id, values in zip(
        positions, reference, [cells[1], cells[0], cells[1]], [40, 4, 17], raw, strict=True,
    ):
        specified.insert_particle(d.Particle(position, unit, id, values), cell)

    assert [particle.id for particle in batch] == [40, 4, 17]
    assert handler.get_next_free_particle_index() == 41
    assert [handler.n_particles_in_cell(cell) for cell in cells] == [1, 2]
    oracle = {particle.id: particle for particle in specified}
    for i, particle in enumerate(batch):
        expected = oracle[particle.id]
        assert particle.cell.id == expected.cell.id
        np.testing.assert_allclose(particle.reference_location, expected.reference_location, atol=1e-14)
        np.testing.assert_array_equal(particle.properties, raw[i])
        np.testing.assert_array_equal(particle.properties, expected.properties)
        np.testing.assert_array_equal(particle.get_property("stress"), stresses[i])
        assert particle.get_property("charge") == charges[i]
    batch[0].set_property("velocity", [9., -9.])
    np.testing.assert_array_equal(batch[0].properties[:2], [9., -9.])
    batch[0].properties = np.arange(7.)
    assert batch[0].get_property("charge") == 2.
    np.testing.assert_array_equal(batch[0].get_property("stress"), [[3., 4.], [5., 6.]])

    generation = handler.generation
    assert handler.insert_particles([]) == []
    assert handler.generation == generation
    kept, = handler.insert_particles([[1.1, .7]], cells=[cells[1]], reference_locations=[[.1, .7]])
    assert kept.id == 41
    with pytest.raises(ValueError, match="stale"):
        _ = batch[0].id


def test_batch_validation_leaves_storage_and_generation_unchanged():
    mesh, cells = mesh_and_cells()
    handler = d.ParticleHandler(mesh, properties={"q": ()})
    first, = handler.insert_particles([[.2, .2]], ids=[9], properties={"q": [4.]})
    generation = handler.generation
    other_mesh, other_cells = mesh_and_cells()

    for kwargs, message in (
        ({"ids": [10, 10]}, "unique"),
        ({"ids": [10, 9]}, "unique"),
        ({"ids": [10]}, "ID count"),
        ({"cells": cells}, "both cells"),
        ({"cells": [cells[0], other_cells[1]], "reference_locations": [[.2, .2], [.1, .7]]},
         "different triangulation"),
        ({"cells": cells, "reference_locations": [[.2, .2], [.7, .7]]}, "disagree"),
        ({"properties": {"q": [[1.], [2.]]}}, "shape"),
        ({"properties": {"other": [1., 2.]}}, "schema"),
    ):
        with pytest.raises(ValueError, match=message):
            handler.insert_particles([[.2, .2], [1.1, .7]], **kwargs)
    with pytest.raises(ValueError, match="outside the local mesh"):
        handler.insert_particles([[.3, .3], [3., 2.]])
    with pytest.raises(ValueError, match="finite"):
        handler.insert_particles([[np.inf, .3]])
    assert len(handler) == 1 and handler.generation == generation
    assert first.id == 9 and first.get_property("q") == 4.
    assert handler.get_next_free_particle_index() == 10

    with pytest.raises(TypeError, match="mutually exclusive"):
        d.ParticleHandler(mesh, n_properties=1, properties={"q": ()})
    with pytest.raises(ValueError, match="positive integers"):
        d.ParticleHandler(mesh, properties={"q": (0,)})
    with pytest.raises(ValueError, match="integer range"):
        d.Particle((.1, .1), (.1, .1), 2**64 - 1)
    assert other_mesh.n_active_cells() == 2


@pytest.mark.parametrize("change", ["refine", "translate"])
def test_accessors_reject_changed_mesh_and_preserve_detached_data(change):
    mesh, _ = mesh_and_cells()
    handler = d.ParticleHandler(mesh)
    particle, = handler.insert_particles([[.2, .4]])
    position = particle.location
    if change == "refine":
        mesh.refine_global(1)
    else:
        with mesh.edit_vertices() as coordinates:
            coordinates += [.2, -.4]
    with pytest.raises(ValueError, match="particle mesh changed"):
        _ = particle.location
    with pytest.raises(ValueError, match="particle mesh changed"):
        len(handler)
    np.testing.assert_array_equal(position, [.2, .4])
