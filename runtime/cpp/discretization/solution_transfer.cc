#include "solution_transfer.h"

#include "native_types.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/solution_transfer.h>

#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py_dealii
{
  namespace
  {
    struct PreparedTransfer
    {
      PreparedTransfer(const dealii::DoFHandler<2> &handler,
                       const std::uint64_t marking,
                       const std::vector<std::vector<double>> &values)
        : marking(marking)
        , input(copy_fields(values))
        , transfer(handler)
      {
        transfer.prepare_for_coarsening_and_refinement(input);
      }

      const std::uint64_t marking;
      const std::vector<dealii::Vector<double>> input;
      // On 9.8 and development the unified SolutionTransfer registers a
      // callback capturing this and offers no cancellation before unpacking.
      // The serial implementation owns its prepared data without registering
      // callbacks, so abandonment and exceptions are safe at either stage.
      dealii::Legacy::SolutionTransfer<2> transfer;

    private:
      static std::vector<dealii::Vector<double>>
      copy_fields(const std::vector<std::vector<double>> &values)
      {
        std::vector<dealii::Vector<double>> fields;
        fields.reserve(values.size());
        for (const auto &field : values)
          fields.emplace_back(field.begin(), field.end());
        return fields;
      }
    };

    class SolutionTransfer
    {
    public:
      explicit SolutionTransfer(std::shared_ptr<DofLayout> layout)
        : layout(std::move(layout))
        , element(this->layout->finite_element())
        , mesh_generation(mesh().generation())
        , layout_generation(this->layout->layout_generation())
      {
        this->layout->native();
        const auto *simplex = dynamic_cast<const dealii::FE_SimplexP<2> *>(element.get());
        const auto *system = dynamic_cast<const dealii::FESystem<2> *>(element.get());
        const bool vector_q = system && system->n_base_elements() == 1 &&
                              dynamic_cast<const dealii::FE_Q<2> *>(&system->base_element(0));
        if (!dynamic_cast<const dealii::FE_Q<2> *>(element.get()) && !vector_q &&
            !(simplex && (simplex->degree == 1 || simplex->degree == 2)))
          throw std::invalid_argument(
            "SolutionTransfer requires scalar FE_Q or P1/P2, or a homogeneous vector FE_Q element");
      }

      void
      prepare(const std::vector<double> &values)
      {
        prepare_many({values});
      }

      void
      prepare_many(const std::vector<std::vector<double>> &values)
      {
        if (prepared || consumed)
          throw std::invalid_argument("SolutionTransfer can only be prepared once");
        if (mesh().generation() != mesh_generation ||
            layout->layout_generation() != layout_generation)
          throw std::invalid_argument("The source SolutionTransfer layout is stale");
        const auto marking = mesh().prepared_marking_generation();
        if (!marking)
          throw std::invalid_argument("Prepare current triangulation flags before SolutionTransfer");
        const auto &handler = layout->native();
        if (values.empty() || !std::all_of(values.begin(), values.end(), [&](const auto &field) {
              return field.size() == handler.n_dofs();
            }))
          throw std::invalid_argument("Source values must match the DoF layout");
        prepared = std::make_unique<PreparedTransfer>(handler, *marking, values);
      }

      void
      validate_destination(const DofLayout &destination) const
      {
        if (consumed)
          throw std::invalid_argument("SolutionTransfer has already been consumed");
        if (!prepared)
          throw std::invalid_argument("Prepare SolutionTransfer before interpolation");
        if (destination.triangulation() != layout->triangulation())
          throw std::invalid_argument("SolutionTransfer requires the original triangulation");
        if (&destination != layout.get())
          throw std::invalid_argument("SolutionTransfer requires the original DoF handler");
        if (mesh().generation() != mesh_generation + 1 ||
            mesh().executed_marking_generation() != prepared->marking)
          throw std::invalid_argument("SolutionTransfer requires one matching executed adaptation");
        if (layout->layout_generation() != layout_generation + 1)
          throw std::invalid_argument("Redistribute the original DoF handler exactly once");
        if (layout->finite_element() != element)
          throw std::invalid_argument("SolutionTransfer requires the original finite element");
        layout->native();
      }

      std::vector<double>
      interpolate(const DofLayout &destination)
      {
        if (prepared && prepared->input.size() != 1)
          throw std::invalid_argument("Interpolate all prepared fields together");
        auto result = interpolate_many(destination);
        return std::move(result.front());
      }

      std::vector<std::vector<double>>
      interpolate_many(const DofLayout &destination)
      {
        validate_destination(destination);
        std::vector<dealii::Vector<double>> output(
          prepared->input.size(), dealii::Vector<double>(layout->native().n_dofs()));
        consumed = true;
        const auto data = std::move(prepared);
        data->transfer.interpolate(data->input, output);
        std::vector<std::vector<double>> result;
        result.reserve(output.size());
        for (const auto &field : output)
          result.emplace_back(field.begin(), field.end());
        return result;
      }

    private:
      const Mesh &
      mesh() const
      {
        return *layout->triangulation();
      }

      const std::shared_ptr<DofLayout> layout;
      const std::shared_ptr<Element> element;
      const std::uint64_t mesh_generation;
      const std::uint64_t layout_generation;
      std::unique_ptr<PreparedTransfer> prepared;
      bool consumed = false;
    };
  }

  void
  register_solution_transfer(nanobind::module_ &module)
  {
    namespace nb = nanobind;
    nb::class_<SolutionTransfer>(module, "_SolutionTransfer")
      .def(nb::init<std::shared_ptr<DofLayout>>(), nb::arg("layout"))
      .def("prepare", &SolutionTransfer::prepare, nb::arg("values"))
      .def("_prepare_many", &SolutionTransfer::prepare_many, nb::arg("values"))
      .def("validate_destination", &SolutionTransfer::validate_destination,
           nb::arg("layout"))
      .def("interpolate", &SolutionTransfer::interpolate, nb::arg("layout"))
      .def("_interpolate_many", &SolutionTransfer::interpolate_many, nb::arg("layout"));
  }
}
