#include <deal.II/base/function_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string_view>
#include <vector>

namespace
{
  class CoordinateValues : public dealii::Function<2>
  {
  public:
    double
    value(const dealii::Point<2> &point, const unsigned int = 0) const override
    {
      return 2. * point[0] * point[0] + point[1] * point[1] - point[1];
    }
  };

  class VectorSign : public dealii::Function<2>
  {
  public:
    VectorSign()
      : dealii::Function<2>(2)
    {}

    double value(const dealii::Point<2> &point, const unsigned int component) const override
    {
      if (component == 1 || point[0] == 0.)
        return 0.;
      return point[0] < 0. ? -1. : 1.;
    }
  };

  void
  print_vector_values()
  {
    using namespace dealii;
    Triangulation<2> mesh;
    GridGenerator::subdivided_hyper_rectangle(
      mesh, {2, 1}, Point<2>(-1., 0.), Point<2>(1., 1.), true);
    DoFHandler<2> dofs(mesh);
    const FESystem<2> element(FE_Q<2>(2), 2);
    dofs.distribute_dofs(element);
    std::map<types::global_dof_index, double> expected;
    VectorTools::interpolate_boundary_values(MappingQ1<2>(), dofs, 3, VectorSign(), expected);
    for (const auto &[index, value] : expected)
      std::cout << index << ' ' << value << '\n';
  }

  void
  print_coordinate_values(const bool simplex, const unsigned int degree)
  {
    using namespace dealii;
    Triangulation<2> tria;
    const Point<2> lower(-1., -2.), upper(2., 1.);
    const FE_Q<2> tensor_element(degree);
    const FE_SimplexP<2> simplex_element(degree);
    const FiniteElement<2> *element = &tensor_element;
    if (simplex)
      {
        GridGenerator::subdivided_hyper_rectangle_with_simplices(
          tria, {2, 3}, lower, upper, true);
        element = &simplex_element;
      }
    else
      GridGenerator::subdivided_hyper_rectangle(tria, {2, 3}, lower, upper, true);

    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(*element);
    const auto &mapping = get_default_linear_mapping(tria);
    for (const auto boundary : tria.get_boundary_ids())
      {
        std::map<types::global_dof_index, double> expected;
        VectorTools::interpolate_boundary_values(mapping, dofs, boundary,
                                                 CoordinateValues(), expected);
        std::cout << (simplex ? "P" : "Q") << ' ' << degree << ' ' << boundary
                  << ' ' << dofs.n_dofs();
        for (const auto &[index, prescribed] : expected)
          std::cout << ' ' << index << ' ' << prescribed;
        std::cout << '\n';
      }
  }

  void
  print_values(const unsigned int degree,
               const unsigned int refinements,
               const bool colorize,
               const dealii::types::boundary_id boundary,
               const double value)
  {
    dealii::Triangulation<2> tria;
    dealii::GridGenerator::hyper_cube(tria, -1., 1., colorize);
    tria.refine_global(refinements);
    const dealii::FE_Q<2> element(degree);
    dealii::DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);
    std::map<dealii::types::global_dof_index, double> expected;
    dealii::VectorTools::interpolate_boundary_values(
      dealii::MappingQ1<2>(), dofs, boundary, dealii::Functions::ConstantFunction<2>(value), expected);

    std::cout << degree << ' ' << refinements << ' ' << colorize << ' ' << boundary
              << ' ' << value << ' ' << dofs.n_dofs();
    for (const auto &[index, prescribed] : expected)
      std::cout << ' ' << index << ' ' << prescribed;
    std::cout << '\n';
  }
  void
  print_boundary_indices(const bool disk, const unsigned int degree)
  {
    using namespace dealii;
    Triangulation<2> tria;
    if (disk)
      GridGenerator::hyper_ball(tria);
    else
      GridGenerator::hyper_cube(tria, -1., 1., true);
    tria.refine_global(1);
    const FE_Q<2> element(degree);
    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);
    DoFRenumbering::Cuthill_McKee(dofs);

    // Independent face traversal. The binding itself uses DoFTools extraction.
    const std::vector<std::set<types::boundary_id>> selections{{}, {0}, {0, 2}, {42}};
    for (unsigned int selection = 0; selection < selections.size(); ++selection)
      {
        const auto &selected = selections[selection];
        std::set<types::global_dof_index> indices;
        std::vector<types::global_dof_index> scratch(element.n_dofs_per_face());
        for (const auto &cell : dofs.active_cell_iterators())
          for (const auto &face : cell->face_iterators())
            if (face->at_boundary() &&
                (selected.empty() || selected.count(face->boundary_id()) != 0))
              {
                face->get_dof_indices(scratch);
                indices.insert(scratch.begin(), scratch.end());
              }

        std::cout << disk << ' ' << degree << ' ' << selection << ' ' << dofs.n_dofs();
        for (const auto index : indices)
          std::cout << ' ' << index;
        std::cout << '\n';
      }
  }

}

int
main(int argc, char **argv)
{
  if (argc == 2 && std::string_view(argv[1]) == "--vector-sign")
    {
      print_vector_values();
      return 0;
    }

  if (argc == 2 && std::string_view(argv[1]) == "--index-sets")
    {
      for (const auto degree : {1U, 2U})
        for (const auto disk : {false, true})
          print_boundary_indices(disk, degree);
      return 0;
    }

  std::cout << std::setprecision(17);
  print_values(1, 5, false, 0, 0.);
  print_values(2, 1, false, 0, -2.25);
  for (const auto degree : {1U, 2U})
    for (const auto boundary : {0U, 1U, 2U, 3U})
      print_values(degree, 1, true, boundary, boundary % 2 == 0 ? 0. : 3.125);
  for (const auto degree : {1U, 2U})
    {
      print_coordinate_values(false, degree);
      print_coordinate_values(true, degree);
    }
}
