#include "discretization/mapping_q_cache.h"
#include "discretization/native_types.templates.h"

#include <memory>
#include <stdexcept>
#include <string_view>

int main()
{
  using Cache = py_dealii::CheckedMappingQCache;
  auto mesh = std::make_shared<Cache::Mesh>();
  mesh->subdivided_hyper_rectangle({2, 1}, {0., 0.}, {1., 1.}, false);
  auto source = std::make_shared<Cache::Source>(3);
  auto cache = std::make_unique<Cache>(3);
  cache->initialize_checked(source, mesh);
  const auto initial_revision = cache->checked_revision(*mesh);
  const auto mesh_revision = mesh->generation();

  // Exercise an upstream mutation that bypasses the wrapper's generation.
  auto &native = const_cast<Cache::Mesh::Native &>(mesh->native());
  native.refine_global(1);
  if (mesh->generation() != mesh_revision)
    throw std::runtime_error("native refinement unexpectedly changed the wrapper generation");
  try
    {
      cache->checked_revision(*mesh);
      throw std::runtime_error("native refinement did not invalidate MappingQCache");
    }
  catch (const std::invalid_argument &error)
    {
      if (std::string_view(error.what()).find("stale") == std::string_view::npos)
        throw;
    }

  cache->initialize_checked(source, mesh);
  if (cache->checked_revision(*mesh) <= initial_revision)
    throw std::runtime_error("reinitialization did not replace the cache revision");

  const std::weak_ptr<Cache::Mesh> mesh_owner = mesh;
  const std::weak_ptr<Cache::Source> source_owner = source;
  mesh.reset();
  source.reset();
  if (mesh_owner.expired() || source_owner.expired())
    throw std::runtime_error("MappingQCache did not retain both inputs");
  cache.reset();
  if (!mesh_owner.expired() || !source_owner.expired())
    throw std::runtime_error("MappingQCache kept the inputs alive past destruction");
}
