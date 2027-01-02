#include "discretization/hp_collections.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

namespace py_dealii
{
  namespace
  {
    namespace nb = nanobind;
    using namespace nb::literals;

    template <typename Collection>
    nb::class_<Collection> bind_collection(nb::module_ &module, const char *name)
    {
      using Entries = std::vector<std::shared_ptr<const typename Collection::Entry>>;
      return nb::class_<Collection>(module, name)
        .def(nb::init<>())
        .def(nb::init<const Entries &>(), "entries"_a)
        .def("push_back", &Collection::append, "entry"_a)
        .def("append", &Collection::append, "entry"_a)
        .def("__len__", &Collection::size)
        .def("__getitem__", &Collection::at, "index"_a)
        .def("__iter__", [](const Collection &collection) {
          nb::list entries;
          for (unsigned int i = 0; i < collection.size(); ++i)
            entries.append(collection.at(i));
          return entries.attr("__iter__")();
        });
    }
  }

  void register_hp_collections(nanobind::module_ &module)
  {
    auto submodule = module.def_submodule("_hp", "Native hp collection holders");
    bind_collection<hp::FECollection>(submodule, "FECollection")
      .def("next_in_hierarchy", [](const hp::FECollection &collection, const std::int64_t index) {
        return collection.snapshot()->next_in_hierarchy(
          hp::collection_index(index, collection.size(), false));
      }, "index"_a)
      .def("previous_in_hierarchy", [](const hp::FECollection &collection, const std::int64_t index) {
        return collection.snapshot()->previous_in_hierarchy(
          hp::collection_index(index, collection.size(), false));
      }, "index"_a);
    bind_collection<hp::MappingCollection>(submodule, "MappingCollection");
    nb::class_<hp::QCollection>(submodule, "_QCollection")
      .def(nb::init<>())
      .def("append", &hp::QCollection::append, "rule"_a);
  }
}
