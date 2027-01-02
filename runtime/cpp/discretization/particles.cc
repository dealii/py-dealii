#include "particles.h"
#include "triangulation_cells.h"

#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/particles/particle_handler.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using Handler = dealii::Particles::ParticleHandler<2>;
    using Iterator = Handler::particle_iterator;
    using Cell = dealii::Triangulation<2>::active_cell_iterator;
    using ParticleId = dealii::types::particle_index;
    using Point = dealii::Point<2>;

    constexpr double reference_tolerance = 1.e-10;

    Point checked_point(const CellPoint &coordinates)
    {
      if (!std::isfinite(coordinates[0]) || !std::isfinite(coordinates[1]))
        throw std::invalid_argument("particle coordinates must be finite");
      return Point(coordinates[0], coordinates[1]);
    }

    CellPoint coordinates(const Point &point)
    {
      return {point[0], point[1]};
    }

    ParticleId checked_id(const std::uint64_t id)
    {
      if (id >= std::numeric_limits<ParticleId>::max())
        throw std::invalid_argument("particle ID exceeds the native particle index range");
      return static_cast<ParticleId>(id);
    }

    class Particle
    {
    public:
      Particle(const CellPoint &location, const CellPoint &reference, const std::uint64_t id,
               const std::vector<double> &properties)
        : pool(static_cast<unsigned int>(properties.size()))
        , particle(checked_point(location), checked_point(reference), checked_id(id))
      {
        if (!std::all_of(properties.begin(), properties.end(),
                         [](const double value) { return std::isfinite(value); }))
          throw std::invalid_argument("particle properties must be finite");
        particle.set_property_pool(pool);
        if (!properties.empty())
          particle.set_properties(dealii::make_array_view(properties));
      }

      ParticleId id() const { return particle.get_id(); }
      CellPoint location() const { return coordinates(particle.get_location()); }
      CellPoint reference_location() const { return coordinates(particle.get_reference_location()); }

      std::vector<double> properties() const
      {
        const auto values = particle.get_properties();
        if (values.empty())
          return {};
        return {values.begin(), values.end()};
      }

    private:
      dealii::Particles::PropertyPool<2, 2> pool;
      dealii::Particles::Particle<2, 2> particle;
    };

    struct ParticleStorage
    {
      ParticleStorage(std::shared_ptr<Mesh> mesh,
                      std::shared_ptr<const dealii::Mapping<2>> mapping,
                      const unsigned int property_count)
        : mesh(std::move(mesh))
        , mapping(std::move(mapping))
        , topology(this->mesh->generation())
        , geometry(this->mesh->geometry_generation())
        , handler(this->mesh->native(), *this->mapping, property_count)
      {}

      void validate() const
      {
        if (mesh->generation() != topology || mesh->geometry_generation() != geometry)
          throw std::invalid_argument("The particle mesh changed; construct a new ParticleHandler");
      }

      Cell active_cell(const TriangulationCell &cell) const
      {
        if (cell.triangulation() != mesh)
          throw std::invalid_argument("particle cell belongs to a different triangulation");
        const auto &native = cell.native();
        if (!native->is_active())
          throw std::invalid_argument("particle insertion requires a locally owned active cell");
        return Cell(native);
      }

      void validate_properties(const std::vector<double> &properties) const
      {
        if (properties.size() != handler.n_properties_per_particle())
          throw std::invalid_argument("particle properties must match the handler's slot count");
        if (!std::all_of(properties.begin(), properties.end(),
                         [](const double value) { return std::isfinite(value); }))
          throw std::invalid_argument("particle properties must be finite");
      }

      std::shared_ptr<Mesh> mesh;
      std::shared_ptr<const dealii::Mapping<2>> mapping;
      std::uint64_t topology;
      std::uint64_t geometry;
      std::uint64_t generation = 0;
      Handler handler;
    };

    class CheckedParticle
    {
    public:
      CheckedParticle(std::shared_ptr<ParticleStorage> storage, const Iterator &iterator)
        : storage(std::move(storage))
        , iterator(iterator)
        , generation(this->storage->generation)
      {}

      decltype(auto) accessor() const
      {
        storage->validate();
        if (storage->generation != generation)
          throw std::invalid_argument("particle accessor is stale after storage changed");
        return *iterator;
      }

      ParticleId id() const { return accessor().get_id(); }
      auto local_index() const { return accessor().get_local_index(); }
      CellPoint location() const { return coordinates(accessor().get_location()); }
      CellPoint reference_location() const { return coordinates(accessor().get_reference_location()); }

      TriangulationCell cell() const
      {
        return {storage->mesh, accessor().get_surrounding_cell(), storage->topology};
      }

      std::vector<double> properties() const
      {
        const auto values = accessor().get_properties();
        if (values.empty())
          return {};
        return {values.begin(), values.end()};
      }

      void set_properties(const std::vector<double> &properties)
      {
        accessor();
        storage->validate_properties(properties);
        iterator->set_properties(properties);
      }

    private:
      std::shared_ptr<ParticleStorage> storage;
      Iterator iterator;
      std::uint64_t generation;
    };

    class ParticleHandler
    {
    public:
      ParticleHandler(const std::shared_ptr<Mesh> &mesh,
                      const std::shared_ptr<const dealii::Mapping<2>> &mapping,
                      const unsigned int property_count)
      {
        mesh->validate_mapping_compatibility(*mapping);
        storage = std::make_shared<ParticleStorage>(mesh, mapping, property_count);
      }

      std::uint64_t generation() const { storage->validate(); return storage->generation; }
      ParticleId count() const { storage->validate(); return storage->handler.n_locally_owned_particles(); }
      ParticleId cached_count() const { storage->validate(); return storage->handler.n_global_particles(); }
      ParticleId next_id() const { storage->validate(); return storage->handler.get_next_free_particle_index(); }
      void refresh() { storage->validate(); storage->handler.update_cached_numbers(); }

      ParticleId count_in_cell(const TriangulationCell &cell) const
      {
        storage->validate();
        return storage->handler.n_particles_in_cell(storage->active_cell(cell));
      }

      std::vector<CheckedParticle> particles() const
      {
        storage->validate();
        return collect(storage->handler.begin(), storage->handler.end());
      }

      std::vector<CheckedParticle> particles_in_cell(const TriangulationCell &cell) const
      {
        storage->validate();
        const auto range = storage->handler.particles_in_cell(storage->active_cell(cell));
        return collect(range.begin(), range.end());
      }

      std::vector<CheckedParticle> insert(
        const std::vector<CellPoint> &positions, const std::vector<std::uint64_t> &ids,
        const std::vector<std::vector<double>> &properties,
        const std::vector<TriangulationCell> &cells,
        const std::vector<CellPoint> &references)
      {
        storage->validate();
        if ((!ids.empty() && ids.size() != positions.size()) || properties.size() != positions.size())
          throw std::invalid_argument("particle batch arrays must have matching lengths");
        const bool known = !cells.empty() || !references.empty();
        if (known && (cells.size() != positions.size() || references.size() != positions.size()))
          throw std::invalid_argument("known insertion requires matching cells and reference points");
        if (positions.empty())
          return {};

        std::unordered_set<ParticleId> seen;
        for (auto it = storage->handler.begin(); it != storage->handler.end(); ++it)
          seen.insert(it->get_id());
        constexpr auto max_id = std::numeric_limits<ParticleId>::max() - 1;
        const std::uint64_t first = next_id();
        if (ids.empty() && (first > max_id || positions.size() - 1 > max_id - first))
          throw std::invalid_argument("particle IDs exceed the native particle index range");
        std::unique_ptr<dealii::GridTools::Cache<2, 2>> cache;
        if (!known)
          cache = std::make_unique<dealii::GridTools::Cache<2, 2>>(
            storage->mesh->native(), *storage->mapping);

        struct Input
        {
          Point point;
          Point reference;
          ParticleId id;
          Cell cell;
        };
        std::vector<Input> inputs;
        inputs.reserve(positions.size());
        for (std::size_t i = 0; i < positions.size(); ++i)
          {
            const auto candidate = ids.empty() ? first + i : ids[i];
            const auto id = checked_id(candidate);
            if (!seen.insert(id).second)
              throw std::invalid_argument("particle IDs must be unique");
            storage->validate_properties(properties[i]);
            const auto point = checked_point(positions[i]);

            auto [cell, reference] = known ?
              std::make_pair(storage->active_cell(cells[i]), checked_point(references[i])) :
              dealii::GridTools::find_active_cell_around_point(*cache, point);
            if (cell.state() != dealii::IteratorState::valid || !cell->is_locally_owned())
              throw std::invalid_argument("particle position is outside the local mesh");
            const auto reference_cell = cell->reference_cell();
            if (!reference_cell.contains_point(reference, reference_tolerance))
              throw std::invalid_argument("particle reference position is outside the cell");
            if (known)
              {
                const auto mapped = storage->mapping->transform_unit_to_real_cell(cell, reference);
                const double scale = std::max({cell->diameter(), mapped.norm(), point.norm()});
                if (mapped.distance(point) > reference_tolerance * scale)
                  throw std::invalid_argument("particle physical and reference positions disagree");
              }
            inputs.push_back({point, reference, id, cell});
          }

        ++storage->generation;
        for (std::size_t i = 0; i < inputs.size(); ++i)
          {
            const auto &[point, reference, id, cell] = inputs[i];
            storage->handler.insert_particle(point, reference, id, cell,
                                             dealii::make_array_view(properties[i]));
          }
        refresh();

        std::unordered_map<ParticleId, Iterator> inserted;
        for (auto it = storage->handler.begin(); it != storage->handler.end(); ++it)
          inserted.emplace(it->get_id(), it);
        std::vector<CheckedParticle> result;
        result.reserve(inputs.size());
        for (const auto &input : inputs)
          result.emplace_back(storage, inserted.at(input.id));
        return result;
      }

    private:
      std::vector<CheckedParticle> collect(Iterator first, const Iterator &last) const
      {
        std::vector<CheckedParticle> result;
        for (; first != last; ++first)
          result.emplace_back(storage, first);
        return result;
      }

      std::shared_ptr<ParticleStorage> storage;
    };
  }

  void register_particles(nb::module_ &module)
  {
    nb::class_<Particle>(module, "_Particle")
      .def(nb::init<const CellPoint &, const CellPoint &, std::uint64_t,
                    const std::vector<double> &>())
      .def_prop_ro("id", &Particle::id)
      .def_prop_ro("location", &Particle::location)
      .def_prop_ro("reference_location", &Particle::reference_location)
      .def("properties", &Particle::properties);
    nb::class_<CheckedParticle>(module, "_ParticleAccessor")
      .def_prop_ro("id", &CheckedParticle::id)
      .def_prop_ro("local_index", &CheckedParticle::local_index)
      .def_prop_ro("location", &CheckedParticle::location)
      .def_prop_ro("reference_location", &CheckedParticle::reference_location)
      .def_prop_ro("cell", &CheckedParticle::cell)
      .def("properties", &CheckedParticle::properties)
      .def("set_properties", &CheckedParticle::set_properties);
    nb::class_<ParticleHandler>(module, "_ParticleHandler")
      .def(nb::init<const std::shared_ptr<Mesh> &,
                    const std::shared_ptr<const dealii::Mapping<2>> &, unsigned int>())
      .def_prop_ro("generation", &ParticleHandler::generation)
      .def("n_locally_owned_particles", &ParticleHandler::count)
      .def("n_global_particles", &ParticleHandler::cached_count)
      .def("get_next_free_particle_index", &ParticleHandler::next_id)
      .def("update_cached_numbers", &ParticleHandler::refresh)
      .def("n_particles_in_cell", &ParticleHandler::count_in_cell)
      .def("particles_in_cell", &ParticleHandler::particles_in_cell)
      .def("particles", &ParticleHandler::particles)
      .def("insert", &ParticleHandler::insert);
  }
}
