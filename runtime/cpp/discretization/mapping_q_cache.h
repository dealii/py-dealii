#ifndef PY_DEALII_MAPPING_Q_CACHE_H
#define PY_DEALII_MAPPING_Q_CACHE_H

#include "discretization/native_types.h"

#include <deal.II/fe/mapping_q_cache.h>
#include <boost/signals2/connection.hpp>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace py_dealii
{
  // Restrict the native cache to vertex-preserving MappingQ on a serial 2D
  // quadrilateral mesh. The native cache itself accepts displaced geometry.
  class CheckedMappingQCache : public dealii::MappingQCache<2, 2>
  {
  public:
    using Mesh = TriangulationHandle<2, 2>;
    using Source = dealii::MappingQ<2, 2>;

    explicit CheckedMappingQCache(const unsigned int degree)
      : dealii::MappingQCache<2, 2>(degree)
    {}

    CheckedMappingQCache(const CheckedMappingQCache &) = delete;
    CheckedMappingQCache &operator=(const CheckedMappingQCache &) = delete;

    void initialize_checked(std::shared_ptr<const Source> mapping,
                            std::shared_ptr<const Mesh> mesh)
    {
      if (!mapping || !mesh)
        throw std::invalid_argument("MappingQCache requires a source mapping and triangulation");
      if (dynamic_cast<const dealii::MappingQCache<2, 2> *>(mapping.get()))
        throw std::invalid_argument("MappingQCache requires an uncached MappingQ source");
      if (mapping->get_degree() != get_degree())
        throw std::invalid_argument("MappingQCache and its source must have the same degree");
      mesh->validate_mapping_compatibility(*mapping);

      native_valid = false;
      invalidation.disconnect();
      dealii::MappingQCache<2, 2>::initialize(*mapping, mesh->native());
      // The native cache drops its support points on any_change. Track
      // the same signal so callers fail before entering native evaluation.
      invalidation = mesh->native().signals.any_change.connect([this] { native_valid = false; });
      source = std::move(mapping);
      owner = std::move(mesh);
      topology = owner->generation();
      geometry = owner->geometry_generation();
      ++revision;
      native_valid = true;
    }

    void validate_initialized() const
    {
      if (!owner)
        throw std::invalid_argument("initialize MappingQCache before evaluating it");
      if (!native_valid || topology != owner->generation() ||
          geometry != owner->geometry_generation())
        throw std::invalid_argument("MappingQCache is stale; reinitialize it after the mesh change");
    }

    std::uint64_t checked_revision(const Mesh &mesh) const
    {
      validate_initialized();
      if (owner.get() != &mesh)
        throw std::invalid_argument("MappingQCache belongs to a different triangulation");
      return revision;
    }

  private:
    std::shared_ptr<const Source> source;
    std::shared_ptr<const Mesh> owner;
    std::uint64_t topology = 0;
    std::uint64_t geometry = 0;
    std::uint64_t revision = 0;
    bool native_valid = false;
    boost::signals2::scoped_connection invalidation;
  };
} // namespace py_dealii

#endif
