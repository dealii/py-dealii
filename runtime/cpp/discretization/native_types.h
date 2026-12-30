#ifndef PY_DEALII_NATIVE_TYPES_H
#define PY_DEALII_NATIVE_TYPES_H

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe.h>
#include <deal.II/grid/reference_cell.h>
#include <deal.II/grid/tria.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace py_dealii
{
  using Element = dealii::FiniteElement<2>;

  class Mesh
  {
  public:
    void
    generate_unit_square(unsigned int nx, unsigned int ny, bool colorize);

    void
    subdivided_hyper_rectangle(const std::vector<unsigned int> &repetitions,
                               const std::array<double, 2> &p1,
                               const std::array<double, 2> &p2,
                               bool colorize);

    void
    subdivided_hyper_rectangle_with_simplices(
      const std::vector<unsigned int> &repetitions,
      const std::array<double, 2> &p1,
      const std::array<double, 2> &p2,
      bool colorize);

    void
    hyper_ball(const std::array<double, 2> &center, double radius);

    void
    hyper_cube(double left, double right, bool colorize);

    void
    hyper_shell(const std::array<double, 2> &center,
                double inner_radius, double outer_radius,
                unsigned int n_cells, bool colorize);

    dealii::ReferenceCell<2>
    native_reference_cell() const;

    std::string
    reference_cell() const;

    void
    validate_mapping(const dealii::Mapping<2> &mapping) const;

    bool
    has_affine_cells() const;

    void
    refine_global(unsigned int steps);

    bool
    prepare_coarsening_and_refinement();

    void
    execute_coarsening_and_refinement();

    // Flag changes invalidate prepared transfer data without invalidating cells.
    void
    note_flags_change();

    std::uint64_t
    marking_generation() const;

    // All topology changes go through this wrapper and advance generation().
    const dealii::Triangulation<2> &
    native() const;

    std::uint64_t
    generation() const;

    std::vector<dealii::types::boundary_id>
    boundary_ids() const;

  private:
    void
    validate_local_adaptation() const;

    void
    generate_rectangle(const std::vector<unsigned int> &repetitions,
                       const std::array<double, 2> &p1,
                       const std::array<double, 2> &p2,
                       bool colorize,
                       bool with_simplices);

    dealii::Triangulation<2> triangulation;
    std::uint64_t mesh_generation = 0;
    std::uint64_t flags_generation = 0;
  };

  class DofLayout
  {
  public:
    explicit DofLayout(std::shared_ptr<Mesh> triangulation);

    void
    distribute_dofs(std::shared_ptr<Element> element);

    const dealii::DoFHandler<2> &
    native() const;

    const std::shared_ptr<Mesh> &
    triangulation() const;

    const std::shared_ptr<Element> &
    finite_element() const;

    std::uint64_t
    layout_generation() const;

  private:
    // The handler must be destroyed before its triangulation.
    std::shared_ptr<Mesh> mesh;
    std::shared_ptr<Element> element;
    dealii::DoFHandler<2> handler;
    std::uint64_t distribution_count = 0;
    std::optional<std::uint64_t> distributed_mesh_generation;
  };
} // namespace py_dealii

#endif
