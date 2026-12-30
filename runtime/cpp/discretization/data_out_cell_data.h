#ifndef PY_DEALII_DATA_OUT_CELL_DATA_H
#define PY_DEALII_DATA_OUT_CELL_DATA_H

#include <deal.II/base/data_out_base.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py_dealii::detail
{
  // Rows follow native patch order. Each patch in this exporter produces one
  // VTK cell, including the quadratic Lagrange patches.
  using VtkCellData = std::vector<std::pair<std::string, std::vector<double>>>;

  inline void
  append_vtu_cell_data(const std::filesystem::path &path, const VtkCellData &fields)
  {
    if (fields.empty())
      return;

    // deal.II writes a single Piece with inline arrays. Insert the cell
    // arrays at the end of that Piece, leaving the native mesh and point
    // arrays byte-for-byte intact. Verify the suffix before modifying it.
    std::ostringstream closing;
    closing << " </Piece>\n";
    dealii::DataOutBase::write_vtu_footer(closing);
    const auto suffix = closing.str();

    std::fstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.imbue(std::locale::classic());
    stream.precision(std::numeric_limits<double>::max_digits10);
    stream.open(path, std::ios::in | std::ios::out | std::ios::binary);
    stream.seekg(-static_cast<std::streamoff>(suffix.size()), std::ios::end);
    const auto insertion = stream.tellg();
    std::string actual(suffix.size(), '\0');
    stream.read(actual.data(), actual.size());
    if (actual != suffix)
      throw std::runtime_error("unexpected native VTU footer while writing CellData");

    stream.seekp(insertion);
    stream << "  <CellData>\n";
    for (const auto &[name, values] : fields)
      {
        stream << "    <DataArray type=\"Float64\" Name=\"" << name
               << "\" format=\"ascii\">\n";
        for (const auto value : values)
          stream << value << '\n';
        stream << "    </DataArray>\n";
      }
    stream << "  </CellData>\n" << suffix;
    stream.close();
  }
}

#endif
