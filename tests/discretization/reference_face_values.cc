#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>

using namespace dealii;

namespace
{
  class PatchField : public Function<2>
  {
  public:
    PatchField(const bool quadratic)
      : quadratic(quadratic)
    {}

    double value(const Point<2> &p, const unsigned int = 0) const override
    {
      const auto x = p[0];
      const auto y = p[1];
      return 1 + 2 * x - 3 * y + 4 * std::max(x - 1, 0.0) +
             (quadratic ? x * y + y * y : 0.0);
    }

  private:
    const bool quadratic;
  };

  void print_samples(const FEFaceValuesBase<2> &face,
                     const DoFHandler<2>::active_cell_iterator &cell,
                     const unsigned int face_no, const int subface_no,
                     const Vector<double> &u)
  {
    std::vector<double> values(face.n_quadrature_points);
    std::vector<Tensor<1, 2>> gradients(face.n_quadrature_points);
    face.get_function_values(u, values);
    face.get_function_gradients(u, gradients);
    for (const auto q : face.quadrature_point_indices())
      {
        const auto point = face.quadrature_point(q);
        const auto normal = face.normal_vector(q);
        std::cout << cell->active_cell_index() << ' ' << face_no << ' ' << subface_no << ' '
                  << point[0] << ' ' << point[1] << ' ' << face.JxW(q) << ' '
                  << normal[0] << ' ' << normal[1] << ' ' << values[q] << ' '
                  << gradients[q][0] << ' ' << gradients[q][1] << '\n';
      }
  }
  void print_dg_interfaces()
  {
    Triangulation<2> tria;
    GridGenerator::subdivided_hyper_rectangle(
      tria, {2, 1}, Point<2>(0, 0), Point<2>(2, 1));
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->center()[0] > 1)
        cell->set_refine_flag();
    tria.execute_coarsening_and_refinement();

    const MappingQ1<2> mapping;
    const FE_DGQ<2> element(1);
    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);
    Vector<double> field(dofs.n_dofs());
    std::vector<types::global_dof_index> indices(element.n_dofs_per_cell());
    for (const auto &cell : dofs.active_cell_iterators())
      {
        cell->get_dof_indices(indices);
        for (unsigned int j = 0; j < element.n_dofs_per_cell(); ++j)
          {
            const auto point = mapping.transform_unit_to_real_cell(cell, element.unit_support_point(j));
            field[indices[j]] = 2. + cell->active_cell_index() + point[0] - point[1];
          }
      }

    const QGauss<1> rule(3);
    const auto flags = update_values | update_gradients | update_quadrature_points |
                       update_JxW_values | update_normal_vectors;
    FEInterfaceValues<2> evaluator(mapping, element, rule, flags);
    const auto whole = numbers::invalid_unsigned_int;
    const auto print = [&](const auto &cell, const unsigned int face, const unsigned int subface,
                           const auto &neighbor, const unsigned int neighbor_face) {
      evaluator.reinit(cell, face, subface, neighbor, neighbor_face, whole);
      std::vector<double> jumps(rule.size()), averages(rule.size());
      std::vector<Tensor<1, 2>> gradients(rule.size());
      evaluator.get_jump_in_function_values(field, jumps);
      evaluator.get_average_of_function_values(field, averages);
      evaluator.get_average_of_function_gradients(field, gradients);
      for (const auto q : evaluator.quadrature_point_indices())
        {
          const auto point = evaluator.quadrature_point(q);
          const auto normal = evaluator.normal_vector(q);
          std::cout << cell->active_cell_index() << ' ' << face << ' '
                    << (subface == whole ? -1 : static_cast<int>(subface)) << ' '
                    << neighbor->active_cell_index() << ' ' << neighbor_face << ' '
                    << point[0] << ' ' << point[1] << ' ' << evaluator.JxW(q) << ' '
                    << normal[0] << ' ' << normal[1] << ' ' << jumps[q] << ' ' << averages[q] << ' '
                    << gradients[q][0] << ' ' << gradients[q][1] << '\n';
        }
    };

    // Independent traversal from the coarse side on a hanging interface.
    std::cout << std::setprecision(17);
    for (const auto &cell : dofs.active_cell_iterators())
      for (const auto face : cell->face_indices())
        {
          if (cell->at_boundary(face) || cell->neighbor_is_coarser(face))
            continue;
          const auto neighbor = cell->neighbor(face);
          if (neighbor->has_children())
            for (unsigned int subface = 0; subface < cell->face(face)->n_children(); ++subface)
              {
                const auto child = cell->neighbor_child_on_subface(face, subface);
                for (const auto neighbor_face : child->face_indices())
                  if (child->face(neighbor_face) == cell->face(face)->child(subface))
                    print(cell, face, subface, child, neighbor_face);
              }
          else if (cell->active_cell_index() < neighbor->active_cell_index())
            print(cell, face, whole, neighbor, cell->neighbor_face_no(face));
        }
  }

}

int main(int argc, char **argv)
{
  if (argc != 2)
    return 2;

  if (std::string(argv[1]) == "--dg-interface")
    {
      print_dg_interfaces();
      return 0;
    }
  const unsigned int degree = std::stoi(argv[1]);
  Triangulation<2> tria;
  GridGenerator::subdivided_hyper_rectangle(
    tria, {2, 1}, Point<2>(0, 0), Point<2>(2, 1));
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->center()[0] > 1)
      cell->set_refine_flag();
  tria.execute_coarsening_and_refinement();

  const MappingQ1<2> mapping;
  const FE_Q<2> fe(degree);
  DoFHandler<2> dofs(tria);
  dofs.distribute_dofs(fe);
  Vector<double> u(dofs.n_dofs());
  VectorTools::interpolate(mapping, dofs, PatchField(degree == 2), u);

  const QGauss<1> rule(3);
  const auto flags = update_values | update_gradients | update_quadrature_points |
                     update_JxW_values | update_normal_vectors;
  FEFaceValues<2> face_values(mapping, fe, rule, flags);
  FEInterfaceValues<2> interface_values(mapping, fe, rule, flags);
  std::vector<double> contributions(tria.n_active_cells());
  const auto full_face = numbers::invalid_unsigned_int;
  const auto integrate = [&](const auto &cell, const unsigned int f, const unsigned int s,
                             const auto &neighbor, const unsigned int neighbor_face) {
    interface_values.reinit(cell, f, s, neighbor, neighbor_face, full_face);
    std::vector<Tensor<1, 2>> jumps(rule.size());
    interface_values.get_jump_in_function_gradients(u, jumps);
    double integral = 0;
    for (const auto q : interface_values.quadrature_point_indices())
      {
        const double jump = jumps[q] * interface_values.normal_vector(q);
        integral += jump * jump * interface_values.JxW(q);
      }
    contributions[cell->active_cell_index()] += 0.5 * integral;
    contributions[neighbor->active_cell_index()] += 0.5 * integral;
  };

  std::cout << std::setprecision(17);
  for (const auto &cell : dofs.active_cell_iterators())
    for (const auto f : cell->face_indices())
      {
        face_values.reinit(cell, f);
        print_samples(face_values, cell, f, -1, u);
        if (cell->at_boundary(f) || cell->neighbor_is_coarser(f))
          continue;
        const auto neighbor = cell->neighbor(f);
        if (neighbor->has_children())
          for (unsigned int s = 0; s < cell->face(f)->n_children(); ++s)
            {
              const auto child = cell->neighbor_child_on_subface(f, s);
              unsigned int child_face = numbers::invalid_unsigned_int;
              for (const auto g : child->face_indices())
                if (child->face(g) == cell->face(f)->child(s))
                  child_face = g;
              AssertThrow(child_face != numbers::invalid_unsigned_int, ExcInternalError());
              integrate(cell, f, s, child, child_face);
              print_samples(interface_values.get_fe_face_values(0), cell, f, s, u);
            }
        else if (cell->active_cell_index() < neighbor->active_cell_index())
          integrate(cell, f, full_face, neighbor, cell->neighbor_face_no(f));
      }

  std::cout << "indicators";
  for (const auto contribution : contributions)
    std::cout << ' ' << contribution;
  std::cout << '\n';
}
