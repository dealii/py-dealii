#ifndef PY_DEALII_FE_TRANSFER_MATRICES_H
#define PY_DEALII_FE_TRANSFER_MATRICES_H

#include <deal.II/fe/fe_q.h>
#include <deal.II/lac/full_matrix.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace py_dealii
{
  namespace fe_transfer
  {
    namespace nb = nanobind;

    inline unsigned int
    checked_index(const nb::handle value, const unsigned int bound, const char *name)
    {
      if (PyBool_Check(value.ptr()) || !PyIndex_Check(value.ptr()))
        throw nb::type_error((std::string(name) + " must be an integer").c_str());
      const auto integer = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
      if (!integer.is_valid())
        nb::raise_python_error();
      unsigned int result = 0;
      if (!nb::try_cast(integer, result) || result >= bound)
        throw std::invalid_argument(std::string(name) + " is out of range");
      return result;
    }

    inline nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig>
    copy_matrix(const dealii::FullMatrix<double> &source)
    {
      const std::size_t rows = source.m(), columns = source.n();
      auto storage = std::make_unique<double[]>(rows * columns);
      for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < columns; ++j)
          storage[i * columns + j] = source(i, j);
      const nb::capsule owner(storage.get(), [](void *ptr) noexcept {
        delete[] static_cast<double *>(ptr);
      });
      auto *data = storage.release();
      return {data, {rows, columns}, owner};
    }

    template <int dim, int spacedim>
    void
    bind_matrices(nb::class_<dealii::FiniteElement<dim, spacedim>> &element)
    {
      using Element = dealii::FiniteElement<dim, spacedim>;
      using ScalarQ = dealii::FE_Q<dim, spacedim>;
      using Case = dealii::RefinementCase<dim>;
      const auto check_element = [](const Element &fe) {
        if (!dynamic_cast<const ScalarQ *>(&fe))
          throw std::invalid_argument("Local transfer matrices require scalar FE_Q elements");
      };
      const auto child_matrix = [check_element](const Element &fe, const nb::handle index,
                                                const nb::handle mask, const bool restriction) {
        check_element(fe);
        const unsigned int selection = mask.is_none() ? Case::isotropic_refinement
          : checked_index(mask, Case::isotropic_refinement + 1, "refinement_case");
        if (selection == Case::no_refinement)
          throw std::invalid_argument("refinement_case must refine at least one axis");
        const Case refinement(static_cast<std::uint8_t>(selection));
        const auto child = checked_index(index, fe.reference_cell().n_children(refinement), "child");
        return copy_matrix(restriction ? fe.get_restriction_matrix(child, refinement)
                                       : fe.get_prolongation_matrix(child, refinement));
      };
      element
        .def("get_prolongation_matrix",
             [child_matrix](const Element &fe, const nb::handle child, const nb::handle refinement) {
               return child_matrix(fe, child, refinement, false);
             }, nb::arg("child"), nb::arg("refinement_case").none() = nb::none())
        .def("get_restriction_matrix",
             [child_matrix](const Element &fe, const nb::handle child, const nb::handle refinement) {
               return child_matrix(fe, child, refinement, true);
             }, nb::arg("child"), nb::arg("refinement_case").none() = nb::none())
        .def("get_interpolation_matrix",
             [check_element](const Element &destination, const Element &source) {
               check_element(destination);
               check_element(source);
               dealii::FullMatrix<double> matrix(destination.n_dofs_per_cell(), source.n_dofs_per_cell());
               destination.get_interpolation_matrix(source, matrix);
               return copy_matrix(matrix);
             }, nb::arg("source"))
        .def("restriction_is_additive", [](const Element &fe, const nb::handle index) {
          return fe.restriction_is_additive(checked_index(index, fe.n_dofs_per_cell(), "index"));
        }, nb::arg("index"));
    }
  } // namespace fe_transfer
} // namespace py_dealii

#endif
