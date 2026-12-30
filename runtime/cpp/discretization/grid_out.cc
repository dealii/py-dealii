#include "grid_out.h"
#include "native_types.h"

#include <deal.II/grid/grid_out.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;

namespace
{
  struct VtkMesh
  {
    std::vector<double> points;
    std::vector<std::int64_t> offsets{0};
    std::vector<std::int64_t> connectivity;
    std::vector<std::uint8_t> types;
    std::vector<std::int64_t> materials;
    std::vector<std::int64_t> manifolds;
  };

  void
  check_conforming(const py_dealii::Mesh::Native &tria, const char *message)
  {
    for (const auto &cell : tria.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        if (face->has_children())
          throw std::invalid_argument(message);
  }

  nb::tuple
  vtk_mesh(const py_dealii::Mesh &mesh)
  {
    const auto reference_cell = mesh.native_reference_cell();
    const auto &tria = mesh.native();
    check_conforming(tria, "VTK object export requires a conforming mesh without hanging nodes");

    auto vtk = std::make_unique<VtkMesh>();
    std::vector<std::int64_t> point_ids(tria.get_vertices().size(), -1);
    vtk->points.reserve(3 * static_cast<std::size_t>(tria.n_used_vertices()));
    vtk->connectivity.reserve(static_cast<std::size_t>(tria.n_active_cells()) *
                              reference_cell.n_vertices());
    const auto append = [&](const auto &cell, const std::int64_t material) {
      const auto reference = cell->reference_cell();
      for (const auto i : cell->vertex_indices())
        {
          const auto index = cell->vertex_index(reference.vtk_vertex_to_deal_vertex(i));
          auto &point_id = point_ids[index];
          if (point_id == -1)
            {
              const auto &point = tria.get_vertices()[index];
              point_id = vtk->points.size() / 3;
              vtk->points.insert(vtk->points.end(), {point[0], point[1], 0.});
            }
          vtk->connectivity.push_back(point_id);
        }
      vtk->offsets.push_back(vtk->connectivity.size());
      vtk->types.push_back(reference.vtk_linear_type());
      vtk->materials.push_back(material);
      const auto manifold = cell->manifold_id();
      vtk->manifolds.push_back(manifold == dealii::numbers::flat_manifold_id ?
                               -1 : static_cast<std::int64_t>(manifold));
    };

    for (const auto &cell : tria.active_cell_iterators())
      append(cell, cell->material_id());
    for (const auto &face : tria.active_face_iterators())
      if (face->manifold_id() != dealii::numbers::flat_manifold_id ||
          (face->at_boundary() && face->boundary_id() != 0))
        append(face, face->at_boundary() ? static_cast<std::int64_t>(face->boundary_id()) : -1);

    const auto *data = vtk.get();
    nb::capsule owner(vtk.get(), [](void *ptr) noexcept { delete static_cast<VtkMesh *>(ptr); });
    vtk.release();
    return nb::make_tuple(
      nb::ndarray<nb::numpy, const double>(data->points.data(), {data->points.size() / 3, 3}, owner),
      nb::ndarray<nb::numpy, const std::int64_t>(data->offsets.data(), {data->offsets.size()}, owner),
      nb::ndarray<nb::numpy, const std::int64_t>(data->connectivity.data(),
                                               {data->connectivity.size()}, owner),
      nb::ndarray<nb::numpy, const std::uint8_t>(data->types.data(), {data->types.size()}, owner),
      nb::ndarray<nb::numpy, const std::int64_t>(data->materials.data(), {data->materials.size()}, owner),
      nb::ndarray<nb::numpy, const std::int64_t>(data->manifolds.data(), {data->manifolds.size()}, owner));
  }

  template <typename Writer>
  void
  write_file(const std::filesystem::path &path, const Writer &write)
  {
    std::ofstream out(path);
    if (!out)
      throw std::runtime_error("Could not open grid output file: " + path.string());

    // deal.II can flush during writing. Check errors there and on close.
    out.exceptions(std::ios::badbit | std::ios::failbit);
    try
      {
        out.imbue(std::locale::classic());
        write(out);
        out.close();
      }
    catch (const std::ios_base::failure &)
      {
        throw std::runtime_error("Could not write grid output file: " + path.string());
      }
  }
}

namespace py_dealii
{
  void
  register_grid_out(nb::module_ &module)
  {
    nb::class_<dealii::GridOut>(module, "GridOut")
      .def(nb::init<>())
      .def("_vtk_mesh", [](const dealii::GridOut &, const Mesh &mesh) { return vtk_mesh(mesh); },
           nb::arg("tria"))
      .def("write_vtk",
           [](const dealii::GridOut &grid_out,
              const Mesh &mesh,
              const std::filesystem::path &path) {
             mesh.native_reference_cell();
             check_conforming(mesh.native(),
                              "GridOut.write_vtk requires a conforming mesh without hanging nodes");
             write_file(path, [&](std::ostream &out) {
               out.precision(std::numeric_limits<double>::max_digits10);
               grid_out.write_vtk(mesh.native(), out);
             });
           },
           nb::arg("tria"), nb::arg("path"))
      .def("write_vtu",
           [](const dealii::GridOut &,
              const Mesh &mesh,
              const std::filesystem::path &path,
              const bool serialize_triangulation) {
             mesh.native_reference_cell();
             dealii::GridOut grid_out;
             grid_out.set_flags(dealii::GridOutFlags::Vtu(serialize_triangulation));
             write_file(path, [&](std::ostream &out) {
               grid_out.write_vtu(mesh.native(), out);
             });
           },
           nb::arg("tria"), nb::arg("path"), nb::arg("serialize_triangulation") = false)
      .def("write_svg",
           [](const dealii::GridOut &grid_out,
              const Mesh &mesh,
              const std::filesystem::path &path) {
             mesh.native_reference_cell();
             write_file(path, [&](std::ostream &out) {
               grid_out.write_svg(mesh.native(), out);
             });
           },
           nb::arg("tria"), nb::arg("path"))
      .def("write_gnuplot",
           [](const dealii::GridOut &grid_out,
              const Mesh &mesh,
              const std::filesystem::path &path,
              const dealii::Mapping<2> &mapping) {
             // The deal.II 2D Gnuplot writer uses quadrilateral connectivity.
             if (!mesh.native_reference_cell().is_hyper_cube())
               throw std::invalid_argument("GridOut.write_gnuplot requires quadrilateral cells");
             mesh.validate_mapping(mapping);
             write_file(path, [&](std::ostream &out) {
               out.precision(std::numeric_limits<double>::max_digits10);
               grid_out.write_gnuplot(mesh.native(), out, &mapping);
             });
           },
           nb::arg("tria"), nb::arg("path"), nb::arg("mapping"));
  }
}
