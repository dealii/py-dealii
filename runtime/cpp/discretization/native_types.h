#ifndef PY_DEALII_NATIVE_TYPES_H
#define PY_DEALII_NATIVE_TYPES_H

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe.h>
#include <deal.II/grid/reference_cell.h>
#include <deal.II/grid/tria.h>

#include <array>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace py_dealii
{
  struct TaggedConnectivity;

  template <int dim, int spacedim>
  class TriangulationHandle
  {
  public:
    using Native = dealii::Triangulation<dim, spacedim>;

    static constexpr int dimension = Native::dimension;
    static constexpr int space_dimension = Native::space_dimension;

    TriangulationHandle()
      : TriangulationHandle(std::make_shared<Native>())
    {}

    explicit TriangulationHandle(std::shared_ptr<Native> owner)
      : native_owner(std::move(owner))
      , triangulation(*native_owner)
    {}

    TriangulationHandle(const TriangulationHandle &) = delete;
    TriangulationHandle &operator=(const TriangulationHandle &) = delete;

    void
    copy_triangulation(const TriangulationHandle &source);

    void
    generate_unit_square(unsigned int nx, unsigned int ny, bool colorize);

    void
    subdivided_hyper_rectangle(const std::vector<unsigned int> &repetitions,
                               const std::array<double, spacedim> &p1,
                               const std::array<double, spacedim> &p2,
                               bool colorize);

    void
    subdivided_hyper_rectangle_with_simplices(
      const std::vector<unsigned int> &repetitions,
      const std::array<double, spacedim> &p1,
      const std::array<double, spacedim> &p2,
      bool colorize);

    void
    hyper_ball(const std::array<double, spacedim> &center, double radius);

    void
    hyper_cube(double left, double right, bool colorize);

    void
    hyper_L(double left, double right, bool colorize);

    void
    line_segment(const std::array<double, spacedim> &start,
                 const std::array<double, spacedim> &end);

    void
    hyper_shell(const std::array<double, spacedim> &center,
                double inner_radius, double outer_radius,
                unsigned int n_cells, bool colorize);

    void
    parallelogram(const std::array<double, spacedim> &origin,
                  const std::array<double, spacedim> &edge_u,
                  const std::array<double, spacedim> &edge_v);

    void
    hyper_sphere(const std::array<double, spacedim> &center, double radius);

    void
    create_triangulation_with_removed_cells(
      const TriangulationHandle &source,
      const std::set<typename Native::active_cell_iterator> &removed);

    dealii::ReferenceCell<dim>
    native_reference_cell() const;

    std::string
    reference_cell() const;

    void
    validate_mapping(const dealii::Mapping<dim, spacedim> &mapping) const;

    void
    validate_mapping_compatibility(const dealii::Mapping<dim, spacedim> &mapping) const;

    bool
    has_affine_cells() const;

    void
    create_from_tagged_connectivity(const TaggedConnectivity &data);

    void
    read_ucd(std::istream &input);

    void
    read_msh(std::istream &input);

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

    // Identify the current preparation and the one used by the last topology
    // change, if that change successfully executed a prepared local adaptation.
    std::optional<std::uint64_t>
    prepared_marking_generation() const;

    std::optional<std::uint64_t>
    executed_marking_generation() const;

    // All topology changes go through this wrapper and advance generation().
    const Native &
    native() const;

    std::uint64_t
    generation() const;

    // Geometry-only changes can invalidate mappings without changing DoF layouts.
    std::uint64_t
    geometry_generation() const
    {
      return manifold_generation;
    }

    std::vector<std::array<double, spacedim>>
    used_vertex_coordinates() const;

    void
    commit_vertex_coordinates(const std::vector<std::array<double, spacedim>> &coordinates,
                              std::uint64_t expected_topology,
                              std::uint64_t expected_geometry);

    void
    read_vtk(std::istream &input);

    void
    read_vtu(std::istream &input);

    std::vector<dealii::types::boundary_id>
    boundary_ids() const;

    void
    set_manifold(dealii::types::manifold_id id,
                 const dealii::Manifold<dim, spacedim> &manifold);

    void
    set_all_manifold_ids_on_boundary(dealii::types::manifold_id id);

  private:
    friend class CellData;
    friend class TriangulationFace;

    void
    validate_local_adaptation() const;

    void
    generate_rectangle(const std::vector<unsigned int> &repetitions,
                       const std::array<double, spacedim> &p1,
                       const std::array<double, spacedim> &p2,
                       bool colorize,
                       bool with_simplices);

    // A reference to the owned native grid preserves virtual dispatch through
    // the existing geometry and DoF lifecycle operations.
    std::shared_ptr<Native> native_owner;
    Native &triangulation;
    std::uint64_t mesh_generation = 0;
    std::uint64_t manifold_generation = 0;
    std::uint64_t flags_generation = 0;
    bool evaluating_boundary_predicate = false;
    std::optional<std::uint64_t> prepared_marking;
    std::optional<std::uint64_t> executed_marking;
  };

  template <int dim, int spacedim>
  class DofLayoutHandle
  {
  public:
    using Mesh = TriangulationHandle<dim, spacedim>;
    using Element = dealii::FiniteElement<dim, spacedim>;
    using Native = dealii::DoFHandler<dim, spacedim>;

    static constexpr int dimension = Native::dimension;
    static constexpr int space_dimension = Native::space_dimension;

    explicit DofLayoutHandle(std::shared_ptr<Mesh> triangulation);

    void
    distribute_dofs(std::shared_ptr<Element> element);

    void
    distribute_mg_dofs();

    unsigned int
    checked_mg_level(std::int64_t level) const;

    std::uint64_t
    mg_generation() const;

    std::vector<dealii::types::global_dof_index>
    cuthill_mckee();

    std::vector<dealii::types::global_dof_index>
    component_wise(const std::vector<unsigned int> &target_component);

    std::vector<dealii::types::global_dof_index>
    block_wise();

    const Native &
    native() const;

    const std::shared_ptr<Mesh> &
    triangulation() const;

    const std::shared_ptr<Element> &
    finite_element() const;

    std::uint64_t
    layout_generation() const;

  private:
    void
    apply_renumbering(const std::vector<dealii::types::global_dof_index> &permutation);

    template <class Renumber>
    void
    change_numbering(Renumber &&renumber);

    template <class Renumber>
    std::vector<dealii::types::global_dof_index>
    renumber_and_capture(Renumber &&renumber);

    // The handler must be destroyed before its triangulation.
    std::shared_ptr<Mesh> mesh;
    std::shared_ptr<Element> element;
    Native handler;
    std::uint64_t layout_revision = 0;
    std::uint64_t mg_revision = 0;
    bool mg_distributed = false;
    std::optional<std::uint64_t> distributed_mesh_generation;
  };

  // These existing grid operations are supplied by the (2, 2) pair.
  template <>
  void TriangulationHandle<2, 2>::read_vtk(std::istream &);

  template <>
  void TriangulationHandle<2, 2>::read_vtu(std::istream &);

  template <>
  void TriangulationHandle<2, 2>::read_ucd(std::istream &);

  template <>
  void TriangulationHandle<2, 2>::read_msh(std::istream &);

  template <>
  void TriangulationHandle<2, 2>::copy_triangulation(const TriangulationHandle<2, 2> &);

  template <>
  void TriangulationHandle<2, 2>::generate_unit_square(unsigned int, unsigned int, bool);

  template <>
  void TriangulationHandle<2, 2>::subdivided_hyper_rectangle_with_simplices(
    const std::vector<unsigned int> &, const std::array<double, 2> &,
    const std::array<double, 2> &, bool);

  template <>
  void TriangulationHandle<2, 2>::hyper_ball(const std::array<double, 2> &, double);

  template <>
  void TriangulationHandle<2, 2>::hyper_cube(double, double, bool);

  template <>
  void TriangulationHandle<2, 2>::hyper_L(double, double, bool);

  template <>
  void TriangulationHandle<2, 2>::hyper_shell(const std::array<double, 2> &,
                                           double, double, unsigned int, bool);

  template <>
  void TriangulationHandle<2, 2>::create_triangulation_with_removed_cells(
    const TriangulationHandle<2, 2> &,
    const std::set<dealii::Triangulation<2>::active_cell_iterator> &);

  template <>
  bool TriangulationHandle<2, 2>::has_affine_cells() const;

  template <>
  void TriangulationHandle<2, 2>::set_manifold(dealii::types::manifold_id,
                                               const dealii::Manifold<2, 2> &);

  template <>
  void TriangulationHandle<2, 2>::set_all_manifold_ids_on_boundary(dealii::types::manifold_id);

  template <>
  bool TriangulationHandle<3, 3>::has_affine_cells() const;

  template <>
  void TriangulationHandle<2, 2>::create_from_tagged_connectivity(const TaggedConnectivity &);

  using Mesh = TriangulationHandle<2, 2>;
  using DofLayout = DofLayoutHandle<2, 2>;
  using Element = DofLayout::Element;
} // namespace py_dealii

#endif
