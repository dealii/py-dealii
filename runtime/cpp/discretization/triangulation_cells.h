#ifndef PY_DEALII_TRIANGULATION_CELLS_H
#define PY_DEALII_TRIANGULATION_CELLS_H

#include "native_types.h"

#include <functional>
#include <utility>

namespace py_dealii
{
  // Use native iterator types for both supported reference cells.
  using NativeTriangulation = dealii::Triangulation<2>;
  using CellPoint = std::array<double, 2>;

  std::vector<std::array<CellPoint, 2>>
  active_face_segments(const Mesh &owner);

  void
  check_triangulation_generation(const Mesh &owner, std::uint64_t generation);

  unsigned int
  checked_subface(const NativeTriangulation::cell_iterator &cell,
                  unsigned int face, std::int64_t subface);

  class TriangulationFace
  {
  public:
    TriangulationFace(std::shared_ptr<Mesh> owner,
                      const NativeTriangulation::face_iterator &face,
                      std::uint64_t generation);

    CellPoint center() const;
    bool at_boundary() const;
    unsigned int n_children() const;
    dealii::types::boundary_id boundary_id() const;
    void set_boundary_id(std::uint64_t boundary_id) const;

    static void mark_boundary(const std::shared_ptr<Mesh> &owner,
                              const std::function<bool(const CellPoint &)> &predicate,
                              std::uint64_t boundary_id);

  private:
    const NativeTriangulation::face_iterator &native() const;

    std::shared_ptr<Mesh> owner;
    NativeTriangulation::face_iterator face;
    std::uint64_t generation;
  };

  class TriangulationCell
  {
  public:
    TriangulationCell(std::shared_ptr<Mesh> owner,
                      const NativeTriangulation::cell_iterator &cell,
                      std::uint64_t generation);
    virtual ~TriangulationCell() = default;

    const NativeTriangulation::cell_iterator &native() const;
    const std::shared_ptr<Mesh> &triangulation() const { return owner; }
    std::string id() const;
    int level() const;
    dealii::types::global_cell_index active_cell_index() const;
    CellPoint center() const;
    std::vector<CellPoint> vertices() const;
    double diameter() const;
    double measure() const;
    dealii::types::material_id material_id() const;
    bool has_children() const;
    std::vector<TriangulationCell> children() const;

    std::vector<TriangulationFace> faces() const;
    TriangulationFace face(std::int64_t index) const;
    std::optional<TriangulationCell> neighbor(std::int64_t index) const;
    bool neighbor_is_coarser(std::int64_t index) const;
    unsigned int neighbor_face_no(std::int64_t index) const;
    std::pair<unsigned int, unsigned int>
    neighbor_of_coarser_neighbor(std::int64_t index) const;
    TriangulationCell neighbor_child_on_subface(std::int64_t face,
                                               std::int64_t subface) const;

    bool refine_flag() const;
    bool coarsen_flag() const;
    void set_refine_flag() const;
    void clear_refine_flag() const;
    void set_coarsen_flag() const;
    void clear_coarsen_flag() const;

  protected:
    virtual void validate_layout() const {}

  private:
    const NativeTriangulation::cell_iterator &active_cell() const;

    std::shared_ptr<Mesh> owner;
    NativeTriangulation::cell_iterator cell;
    std::uint64_t generation;
  };
} // namespace py_dealii

#endif
