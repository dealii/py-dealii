#include "grid_out.h"
#include "native_types.h"

#include <deal.II/grid/grid_out.h>

#include <nanobind/stl/filesystem.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <stdexcept>

namespace nb = nanobind;

namespace
{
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
