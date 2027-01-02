#include "discretization/hp_collections.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>

#include <stdexcept>

namespace
{
  void check(const bool valid)
  {
    if (!valid)
      throw std::runtime_error("hp collection reference mismatch");
  }
}

int main()
{
  using namespace dealii;
  py_dealii::hp::FECollection wrapped;
  hp::FECollection<2> expected;
  for (unsigned int degree = 2; degree <= 7; ++degree)
    {
      wrapped.append(FE_Q<2>(degree));
      expected.push_back(FE_Q<2>(degree));
    }
  const auto pinned = wrapped.snapshot();
  const auto old_element = wrapped.at(1);
  wrapped.append(FE_DGQ<2>(3));
  check(pinned->size() == expected.size() && wrapped.size() == expected.size() + 1);
  for (unsigned int i = 0; i < expected.size(); ++i)
    {
      check((*pinned)[i].get_name() == expected[i].get_name());
      check(pinned->next_in_hierarchy(i) == expected.next_in_hierarchy(i));
      check(pinned->previous_in_hierarchy(i) == expected.previous_in_hierarchy(i));
    }
  check(old_element->degree == wrapped.at(-1)->degree);
  check(old_element->get_name() != wrapped.at(-1)->get_name());

  py_dealii::hp::MappingCollection mappings;
  mappings.append(MappingQ1<2>());
  check(mappings.snapshot(wrapped.size())->size() == 1);
  mappings.append(MappingQ1<2>());
  bool insufficient = false;
  try
    {
      mappings.snapshot(wrapped.size());
    }
  catch (const std::invalid_argument &)
    {
      insufficient = true;
    }
  check(insufficient);

  using Rule = py_dealii::QuadratureRule;
  py_dealii::hp::QCollection rules;
  rules.append({Rule::Named{Rule::Kind::gauss, 3}});
  const auto singleton = rules.resolve(ReferenceCells::Quadrilateral, wrapped.size());
  rules.append({Rule::Named{Rule::Kind::gauss, 8}});
  const auto cells = rules.resolve(ReferenceCells::Quadrilateral, 2);
  const auto faces = rules.resolve(ReferenceCells::Line, 2);
  check(singleton->size() == 1 && (*singleton)[0] == QGauss<2>(3));
  check(cells->size() == 2 && (*cells)[0] == QGauss<2>(3) && (*cells)[1] == QGauss<2>(8));
  check(faces->size() == 2 && (*faces)[0] == QGauss<1>(3) && (*faces)[1] == QGauss<1>(8));
}
