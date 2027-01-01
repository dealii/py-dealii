#include "fe_point_evaluation.h"
#include "dof_cells.h"
#include "assembly/field_mapping.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/matrix_free/fe_point_evaluation.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using Point = dealii::Point<2>;
    using ScalarEvaluation = dealii::FEPointEvaluation<1, 2>;
    using VectorEvaluation = dealii::FEPointEvaluation<2, 2>;
    using ReferencePoints = std::vector<std::array<double, 2>>;
    using Samples = std::pair<std::vector<double>, std::vector<double>>;

    class PointEvaluator
    {
    public:
      PointEvaluator(std::shared_ptr<DofLayout> layout,
                     std::shared_ptr<const dealii::Mapping<2>> mapping,
                     const unsigned int flags)
        : layout(std::move(layout))
        , mapping(std::move(mapping))
        , generation(this->layout->layout_generation())
      {
        const unsigned int allowed = dealii::update_values | dealii::update_gradients;
        if (!flags || (flags & ~allowed))
          throw std::invalid_argument("FEPointEvaluation flags must request values or gradients");
        if (flags & dealii::update_values)
          evaluation_flags |= dealii::EvaluationFlags::values;
        if (flags & dealii::update_gradients)
          evaluation_flags |= dealii::EvaluationFlags::gradients;
        assembly::validate_field_mapping(*this->layout, *this->mapping);
        const auto &element = this->layout->native().get_fe();
        const auto updates = static_cast<dealii::UpdateFlags>(flags);
        if (dynamic_cast<const dealii::FE_Q<2> *>(&element))
          evaluator = std::make_unique<ScalarEvaluation>(*this->mapping, element, updates);
        else if (const auto *system = dynamic_cast<const dealii::FESystem<2> *>(&element);
                 system && system->n_base_elements() == 1 &&
                 dynamic_cast<const dealii::FE_Q<2> *>(&system->base_element(0)))
          {
            if (element.n_components() == 1)
              evaluator = std::make_unique<ScalarEvaluation>(*this->mapping, element, updates);
            else if (element.n_components() == 2)
              evaluator = std::make_unique<VectorEvaluation>(*this->mapping, element, updates);
            else
              throw std::invalid_argument("FEPointEvaluation requires a scalar or vector FE_Q element");
          }
        else
          throw std::invalid_argument("FEPointEvaluation requires a scalar or vector FE_Q element");
      }

      void reinit(const DoFCell &cell, const ReferencePoints &reference_points)
      {
        check_dof_generation(*layout, generation);
        if (cell.dof_handler() != layout)
          throw std::invalid_argument("FEPointEvaluation cell belongs to a different DoF layout");
        const auto &native_cell = cell.native_dof_cell();
        if (!native_cell->is_active() || !native_cell->reference_cell().is_hyper_cube())
          throw std::invalid_argument("FEPointEvaluation requires an active quadrilateral DoF cell");
        assembly::validate_field_mapping(*layout, *mapping);
        std::vector<Point> points;
        points.reserve(reference_points.size());
        for (const auto &point : reference_points)
          {
            for (const auto coordinate : point)
              if (!std::isfinite(coordinate) || coordinate < 0. || coordinate > 1.)
                throw std::invalid_argument("reference points must be finite and inside [0, 1]^2");
            points.emplace_back(point[0], point[1]);
          }

        auto indices = cell.dof_indices();
        initialized = false;
        if (!points.empty())
          std::visit([&](auto &op) { op->reinit(native_cell, dealii::make_array_view(points)); },
                     evaluator);
        dof_indices = std::move(indices);
        point_count = points.size();
        geometry = layout->triangulation()->geometry_generation();
        initialized = true;
      }

      void check_current() const
      {
        check_dof_generation(*layout, generation);
        if (!initialized)
          throw std::invalid_argument("Call FEPointEvaluation.reinit before evaluating");
        if (layout->triangulation()->geometry_generation() != geometry)
          throw std::invalid_argument("Mesh geometry changed; call FEPointEvaluation.reinit again");
      }

      Samples evaluate(const std::vector<double> &source) const
      {
        check_current();
        if (source.size() != layout->native().n_dofs())
          throw std::invalid_argument("FEPointEvaluation source does not match the DoF layout");
        std::vector<double> local;
        local.reserve(dof_indices.size());
        for (const auto index : dof_indices)
          local.push_back(source[index]);
        return evaluate_local(local);
      }

      std::vector<Samples> evaluate_batch(
        const std::vector<std::pair<DoFCell, ReferencePoints>> &cells,
        const std::vector<double> &source)
      {
        std::vector<Samples> result;
        result.reserve(cells.size());
        for (const auto &[cell, points] : cells)
          {
            reinit(cell, points);
            result.push_back(evaluate(source));
          }
        return result;
      }

      Samples evaluate_local(const std::vector<double> &source) const
      {
        check_current();
        if (source.size() != dof_indices.size())
          throw std::invalid_argument("FEPointEvaluation requires one value per local DoF");
        Samples result;
        if (point_count == 0)
          return result;
        std::visit([&](const auto &op) {
          using Evaluation = typename std::decay_t<decltype(op)>::element_type;
          op->evaluate(dealii::make_array_view(source), evaluation_flags);
          for (std::size_t p = 0; p < point_count; ++p)
            {
              if (evaluation_flags & dealii::EvaluationFlags::values)
                {
                  const auto value = op->get_value(p);
                  if constexpr (std::is_same_v<Evaluation, ScalarEvaluation>)
                    result.first.push_back(value);
                  else
                    for (unsigned int component = 0; component < 2; ++component)
                      result.first.push_back(value[component]);
                }
              if (evaluation_flags & dealii::EvaluationFlags::gradients)
                {
                  const auto gradient = op->get_gradient(p);
                  if constexpr (std::is_same_v<Evaluation, ScalarEvaluation>)
                    for (unsigned int axis = 0; axis < 2; ++axis)
                      result.second.push_back(gradient[axis]);
                  else
                    for (unsigned int component = 0; component < 2; ++component)
                      for (unsigned int axis = 0; axis < 2; ++axis)
                        result.second.push_back(gradient[component][axis]);
                }
            }
        }, evaluator);
        return result;
      }

    private:
      std::shared_ptr<DofLayout> layout;
      std::shared_ptr<const dealii::Mapping<2>> mapping;
      std::uint64_t generation;
      std::uint64_t geometry = 0;
      dealii::EvaluationFlags::EvaluationFlags evaluation_flags = dealii::EvaluationFlags::nothing;
      std::variant<std::unique_ptr<ScalarEvaluation>, std::unique_ptr<VectorEvaluation>> evaluator;
      std::vector<dealii::types::global_dof_index> dof_indices;
      std::size_t point_count = 0;
      bool initialized = false;
    };
  }

  void register_fe_point_evaluation(nb::module_ &module)
  {
    nb::class_<PointEvaluator>(module, "_FEPointEvaluation")
      .def(nb::init<std::shared_ptr<DofLayout>, std::shared_ptr<const dealii::Mapping<2>>,
                    unsigned int>())
      .def("reinit", &PointEvaluator::reinit)
      .def("check_current", &PointEvaluator::check_current)
      .def("evaluate", &PointEvaluator::evaluate)
      .def("evaluate_local", &PointEvaluator::evaluate_local)
      .def("evaluate_batch", &PointEvaluator::evaluate_batch);
  }
}
