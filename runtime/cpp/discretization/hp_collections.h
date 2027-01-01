#ifndef PY_DEALII_HP_COLLECTIONS_H
#define PY_DEALII_HP_COLLECTIONS_H

#include "discretization/quadrature_rule.h"

#include <deal.II/fe/fe.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace py_dealii
{
  namespace hp
  {
    inline unsigned int collection_index(std::int64_t index, const unsigned int size,
                                         const bool allow_negative = true)
    {
      if (allow_negative && index < 0)
        index += size;
      if (index < 0 || static_cast<std::uint64_t>(index) >= size)
        throw std::out_of_range("hp collection index out of range");
      return static_cast<unsigned int>(index);
    }

    inline void require_collection_entries(const unsigned int size, const unsigned int elements)
    {
      if (elements != 0 && size != 1 && size < elements)
        throw std::invalid_argument("hp collection needs a singleton or an entry for each finite element");
    }

    template <typename Collection, typename Item>
    class SnapshotCollection
    {
    public:
      using Entry = Item;

      SnapshotCollection() = default;

      explicit SnapshotCollection(const std::vector<std::shared_ptr<const Item>> &entries)
      {
        auto candidate = std::make_shared<Collection>();
        for (const auto &entry : entries)
          {
            if (!entry)
              throw std::invalid_argument("hp collection entries must be native objects");
            add_entry(*candidate, *entry);
          }
        value = std::move(candidate);
      }

      unsigned int size() const { return value->size(); }

      void append(const Item &entry)
      {
        // Consumers and references pin the former native collection.
        auto candidate = std::make_shared<Collection>(*value);
        add_entry(*candidate, entry);
        value = std::move(candidate);
      }

      std::shared_ptr<const Item> at(const std::int64_t index) const
      {
        const auto i = collection_index(index, size());
        if constexpr (std::is_same_v<Item, dealii::Mapping<2, 2>>)
          // Python can initialize a MappingQCache, so never expose the stored
          // clone as a mutable Python mapping from a pinned snapshot.
          return std::shared_ptr<const Item>((*value)[i].clone());
        else
          return {value, &(*value)[i]};
      }

      std::shared_ptr<const Collection> snapshot(const unsigned int elements = 0) const
      {
        require_collection_entries(size(), elements);
        return value;
      }

    private:
      static void add_entry(Collection &collection, const Item &entry)
      {
        if constexpr (std::is_same_v<Item, dealii::FiniteElement<2, 2>>)
          if (!collection.empty() && entry.n_components() != collection.n_components())
            throw std::invalid_argument("hp finite elements must have the same number of components");
        collection.push_back(entry);
      }

      std::shared_ptr<const Collection> value = std::make_shared<Collection>();
    };

    using FECollection = SnapshotCollection<dealii::hp::FECollection<2, 2>,
                                            dealii::FiniteElement<2, 2>>;
    using MappingCollection = SnapshotCollection<dealii::hp::MappingCollection<2, 2>,
                                                 dealii::Mapping<2, 2>>;

    class QCollection
    {
    public:
      unsigned int size() const { return static_cast<unsigned int>(rules.size()); }

      void append(const QuadratureRule &rule)
      {
        const auto *explicit_rule = std::get_if<QuadratureRule::Explicit>(&rule.data);
        if (explicit_rule &&
            (explicit_rule->integration_dimension < 1 || explicit_rule->integration_dimension > 2 ||
             (explicit_dimension && *explicit_dimension != explicit_rule->integration_dimension)))
          throw std::invalid_argument("explicit hp rules must share a cell or face dimension");
        rules.push_back(rule);
        if (explicit_rule)
          explicit_dimension = explicit_rule->integration_dimension;
      }

      template <int dim>
      std::shared_ptr<const dealii::hp::QCollection<dim>>
      resolve(const dealii::ReferenceCell<dim> &entity, const unsigned int elements = 0) const
      {
        require_collection_entries(size(), elements);
        auto collection = std::make_shared<dealii::hp::QCollection<dim>>();
        for (const auto &rule : rules)
          collection->push_back(resolve_quadrature(entity, rule));
        return collection;
      }

    private:
      std::vector<QuadratureRule> rules;
      std::optional<unsigned int> explicit_dimension;
    };
  }
}

#endif
