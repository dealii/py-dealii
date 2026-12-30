#ifndef PY_DEALII_DATA_OUT_EXPRESSION_H
#define PY_DEALII_DATA_OUT_EXPRESSION_H

#include "assembly/evaluation_error.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_postprocessor.h>

#include <nanobind/ndarray.h>
#include <dlfcn.h>

#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace py_dealii::data_out
{
  using Values = nanobind::ndarray<nanobind::numpy, const double, nanobind::ndim<1>,
                                   nanobind::c_contig, nanobind::device::cpu>;
  using InputDescriptor = std::tuple<std::string, unsigned int, unsigned int>;
  using ExpressionData = std::tuple<std::string, unsigned int, std::vector<Values>,
                                    std::vector<InputDescriptor>, std::vector<double>>;

  template <int dim, int spacedim>
  class ExpressionPostprocessor : public dealii::DataPostprocessor<spacedim>
  {
  public:
    using Handler = dealii::DoFHandler<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;

    ExpressionPostprocessor(const std::string &name,
                            const ExpressionData &data,
                            const Handler &handler,
                            const Mapping &mapping,
                            const unsigned int subdivisions)
      : name(name)
      , components(std::get<1>(data))
      , mapping(mapping)
      , constants(std::get<4>(data))
      , library(dlopen(std::get<0>(data).c_str(), RTLD_NOW | RTLD_LOCAL))
    {
      if (!library)
        throw std::runtime_error("DataOut field " + name + ": could not load kernel: " + dlerror());
      if (handler.get_fe().n_components() != 1 || (components != 1 && components != spacedim))
        throw std::invalid_argument("DataOut expressions need a scalar layout and scalar or spatial vector output");

      const auto &coefficients = std::get<2>(data);
      const auto &descriptors = std::get<3>(data);
      const auto input_count = symbol<Count>("dealii_ufl_input_count_v1")();
      const auto output_count = symbol<Count>("dealii_ufl_output_count_v1")();
      if (input_count != descriptors.size() || input_count != constants.size() ||
          output_count != components)
        throw std::invalid_argument("DataOut field " + name + ": kernel buffer sizes do not match");
      batch = symbol<Batch>("dealii_ufl_batch_v1");

      // The first vector is sampled by DataOut. A coefficient-free expression
      // still needs an attached vector to register a native postprocessor.
      fields.resize(std::max(std::size_t(1), coefficients.size()));
      field_flags.resize(fields.size(), dealii::update_default);
      for (std::size_t i = 0; i < fields.size(); ++i)
        {
          fields[i].reinit(handler.n_dofs());
          if (i < coefficients.size())
            {
              const auto &values = coefficients[i];
              if (values.shape(0) != handler.n_dofs())
                throw std::invalid_argument("DataOut expression values do not match the DoF layout");
              std::copy_n(values.data(), values.shape(0), fields[i].begin());
            }
        }

      for (const auto &[source, field, axis] : descriptors)
        {
          if (source == "constant")
            inputs.push_back({Source::constant, 0, 0});
          else if (source == "coordinate" && axis < spacedim)
            {
              inputs.push_back({Source::coordinate, 0, axis});
              flags |= dealii::update_quadrature_points;
            }
          else if (field < coefficients.size() && source == "value")
            {
              inputs.push_back({Source::value, field, 0});
              field_flags[field] |= dealii::update_values;
            }
          else if (field < coefficients.size() && source == "gradient" && axis < spacedim)
            {
              inputs.push_back({Source::gradient, field, axis});
              field_flags[field] |= dealii::update_gradients;
            }
          else
            throw std::invalid_argument("DataOut field " + name + ": invalid kernel input");
        }
      flags |= field_flags.front();
      for (std::size_t i = 1; i < field_flags.size(); ++i)
        secondary_flags |= field_flags[i];
      if (secondary_flags != dealii::update_default)
        {
          // Use the reference points and ordering of native DataOut. Its
          // triangle sequence is vertices followed by edge midpoints for P2.
          if constexpr (dim == 2)
            if (handler.get_fe().reference_cell().is_simplex())
              {
                std::vector<dealii::Point<dim>> points{{0., 0.}, {1., 0.}, {0., 1.}};
                if (subdivisions == 2)
                  points.insert(points.end(), {{.5, 0.}, {.5, .5}, {0., .5}});
                secondary_rule = dealii::Quadrature<dim>(points);
                return;
              }
          secondary_rule = dealii::QIterated<dim>(dealii::QTrapezoid<1>(), subdivisions);
        }
    }

    const dealii::Vector<double> &
    primary_vector() const
    {
      return fields.front();
    }

    std::vector<std::string>
    get_names() const override
    {
      return std::vector<std::string>(components, name);
    }

    std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation>
    get_data_component_interpretation() const override
    {
      namespace interpretation = dealii::DataComponentInterpretation;
      const auto kind = components == 1 ? interpretation::component_is_scalar :
                                         interpretation::component_is_part_of_vector;
      return std::vector(components, kind);
    }

    dealii::UpdateFlags
    get_needed_update_flags() const override
    {
      return flags;
    }

    void
    evaluate_scalar_field(const dealii::DataPostprocessorInputs::Scalar<spacedim> &input,
                          std::vector<dealii::Vector<double>> &output) const override
    {
      // deal.II's WorkStream can terminate on an exception from its worker.
      // Defer propagation until build_patches() has joined all workers.
      try
        {
          evaluate(input, output);
        }
      catch (...)
        {
          std::lock_guard lock(failure_mutex);
          if (!failure)
            failure = std::current_exception();
        }
    }

    void
    rethrow_failure() const
    {
      if (failure)
        std::rethrow_exception(failure);
    }

  private:
    enum class Source { constant, coordinate, value, gradient };

    struct Input
    {
      Source source;
      unsigned int field;
      unsigned int axis;
    };

    struct Samples
    {
      std::vector<double> values;
      std::vector<dealii::Tensor<1, spacedim>> gradients;
    };

    struct LibraryClose
    {
      void operator()(void *handle) const { dlclose(handle); }
    };

    using Count = unsigned int (*)();
    using Batch = int (*)(int, const unsigned char *, const double *, double *);

    template <typename Signature>
    Signature
    symbol(const char *entry) const
    {
      dlerror();
      auto *address = dlsym(library.get(), entry);
      if (const char *error = dlerror())
        throw std::runtime_error("DataOut field " + name + ": incompatible kernel ABI: " + error);
      return reinterpret_cast<Signature>(address);
    }

    void
    evaluate(const dealii::DataPostprocessorInputs::Scalar<spacedim> &input,
             std::vector<dealii::Vector<double>> &output) const
    {
      const auto &cell = input.template get_cell<dim>();
      const auto n_points = output.size();
      std::vector<Samples> secondary(fields.size());
      if (secondary_flags != dealii::update_default)
        {
          if (secondary_rule.size() != n_points)
            throw std::runtime_error("DataOut patch points do not match the secondary field rule");
          dealii::FEValues<dim, spacedim> evaluator(
            mapping, cell->get_fe(), secondary_rule, secondary_flags);
          evaluator.reinit(cell);
          for (std::size_t i = 1; i < fields.size(); ++i)
            {
              if (field_flags[i] & dealii::update_values)
                {
                  secondary[i].values.resize(n_points);
                  evaluator.get_function_values(fields[i], secondary[i].values);
                }
              if (field_flags[i] & dealii::update_gradients)
                {
                  secondary[i].gradients.resize(n_points);
                  evaluator.get_function_gradients(fields[i], secondary[i].gradients);
                }
            }
        }

      // ABI v1 uses sample-major buffers and reports the first failing lane.
      // Supply an address even when a literal kernel has zero input columns.
      std::vector<double> packed(std::max(std::size_t(1), n_points * inputs.size()));
      for (std::size_t q = 0; q < n_points; ++q)
        for (std::size_t i = 0; i < inputs.size(); ++i)
          {
            const auto &[source, field, axis] = inputs[i];
            double &sample = packed[q * inputs.size() + i];
            switch (source)
              {
                case Source::constant:
                  sample = constants[i];
                  break;
                case Source::coordinate:
                  sample = input.evaluation_points[q][axis];
                  break;
                case Source::value:
                  sample = field == 0 ? input.solution_values[q] : secondary[field].values[q];
                  break;
                case Source::gradient:
                  sample = field == 0 ? input.solution_gradients[q][axis] :
                                       secondary[field].gradients[q][axis];
                  break;
              }
          }
      const std::vector<unsigned char> active(n_points, 1);
      std::vector<double> result(n_points * components);
      if (const int status = batch(n_points, active.data(), packed.data(), result.data()))
        throw assembly::PointwiseEvaluationError(
          "DataOut field '" + name + "', cell " + cell->id().to_string() +
          ", patch point " + std::to_string(status - 1) + ": non-finite result or invalid domain");
      for (std::size_t q = 0; q < n_points; ++q)
        for (unsigned int component = 0; component < components; ++component)
          output[q][component] = result[q * components + component];
    }

    const std::string name;
    const unsigned int components;
    const Mapping &mapping;
    const std::vector<double> constants;
    const std::unique_ptr<void, LibraryClose> library;
    Batch batch;
    std::vector<Input> inputs;
    std::vector<dealii::Vector<double>> fields;
    std::vector<dealii::UpdateFlags> field_flags;
    dealii::UpdateFlags flags = dealii::update_default;
    dealii::UpdateFlags secondary_flags = dealii::update_default;
    dealii::Quadrature<dim> secondary_rule;
    mutable std::mutex failure_mutex;
    mutable std::exception_ptr failure;
  };
}

#endif
