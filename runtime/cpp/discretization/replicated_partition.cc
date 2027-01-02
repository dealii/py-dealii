#include "discretization/native_types.h"
#include "discretization/replicated_partition.h"

#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/grid/grid_tools.h>

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace py_dealii
{
  namespace nb = nanobind;

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::partition_active_cells(
    const unsigned int n_parts, const bool zorder, const bool group_siblings)
  {
    if (n_parts == 0 || n_parts >= dealii::numbers::invalid_subdomain_id)
      throw std::invalid_argument("the number of partitions is outside the native subdomain range");
    if (triangulation.n_active_cells() == 0)
      throw std::invalid_argument("partitioning requires a populated triangulation");
#ifndef DEAL_II_WITH_METIS
    if (!zorder && n_parts > 1)
      throw std::runtime_error("deal.II was built without METIS; use Z-order partitioning");
#endif

    // Invalidate prior ownership data once native mutation can begin.
    ++partition_revision;
    partition_mesh_generation.reset();
    if (zorder)
      dealii::GridTools::partition_triangulation_zorder(n_parts, triangulation, group_siblings);
    else
      dealii::GridTools::partition_triangulation(n_parts, triangulation);
    n_partitions = n_parts;
    partition_mesh_generation = mesh_generation;
  }

  template <int dim, int spacedim>
  unsigned int
  TriangulationHandle<dim, spacedim>::partition_size() const
  {
    if (partition_revision != 0 && partition_mesh_generation != mesh_generation)
      throw std::invalid_argument("the mesh partition is stale; repartition the current triangulation");
    return n_partitions;
  }

  template <int dim, int spacedim>
  std::vector<dealii::types::global_dof_index>
  DofLayoutHandle<dim, spacedim>::subdomain_wise()
  {
    mesh->partition_size();
    const auto &dofs = native();
    std::vector<dealii::types::global_dof_index> permutation(dofs.n_dofs());
    if (permutation.empty())
      return permutation;
    dealii::DoFRenumbering::compute_subdomain_wise(permutation, dofs);
    apply_renumbering(permutation);
    return permutation;
  }

  template <int dim>
  void register_replicated_partition(nb::module_ &module,
                                      nb::class_<TriangulationHandle<dim, dim>> &triangulation)
  {
    using Mesh = TriangulationHandle<dim, dim>;
    using Layout = DofLayoutHandle<dim, dim>;

    module.def("_available_partitioners", [] {
      std::vector<std::string> methods{"zorder"};
#ifdef DEAL_II_WITH_METIS
      methods.insert(methods.begin(), "metis");
#endif
      return methods;
    });
    module.def("_partition_triangulation", [](Mesh &mesh, const unsigned int n_parts,
                                              const bool zorder, const bool group_siblings) {
      mesh.partition_active_cells(n_parts, zorder, group_siblings);
      return mesh.partition_generation();
    });
    triangulation.def_prop_ro("_partition_generation", &Mesh::partition_generation);
    module.def("_get_subdomain_association", [](const Mesh &mesh) {
      mesh.partition_size();
      std::vector<dealii::types::subdomain_id> owners(mesh.native().n_active_cells());
      dealii::GridTools::get_subdomain_association(mesh.native(), owners);
      return owners;
    });
    module.def("_count_cells_with_subdomain_association", [](const Mesh &mesh,
                                                            dealii::types::subdomain_id id) {
      mesh.partition_size();
      return dealii::GridTools::count_cells_with_subdomain_association(mesh.native(), id);
    });
    module.def("_subdomain_wise", &Layout::subdomain_wise);
    module.def("_locally_owned_dofs_per_subdomain", [](const Layout &layout) {
      const auto n_parts = layout.triangulation()->partition_size();
      const auto &dofs = layout.native();
      if (dofs.n_dofs() == 0)
        return std::vector<dealii::IndexSet>(n_parts);
      auto sets = dealii::DoFTools::locally_owned_dofs_per_subdomain(dofs);
      // The serial native routine only reports up to the largest occupied ID.
      if (sets.size() > n_parts)
        throw std::logic_error("a cell subdomain exceeds the recorded partition count");
      sets.resize(n_parts, dealii::IndexSet(dofs.n_dofs()));
      return sets;
    });
  }

  template void register_replicated_partition<2>(
    nb::module_ &, nb::class_<TriangulationHandle<2, 2>> &);
  template void register_replicated_partition<3>(
    nb::module_ &, nb::class_<TriangulationHandle<3, 3>> &);
}
