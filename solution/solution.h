#ifndef CPP_SOLUTION_H
#define CPP_SOLUTION_H

#include "rnndescent/IndexRNNDescent.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace rnndescent {
class MutableIndex;
} // namespace rnndescent

class Solution {
  public:
    using BuildConfig = rnndescent::RNNDescent::BuildConfig;
    using SearchConfig = rnndescent::RNNDescent::SearchConfig;
    using PCAConfig = rnndescent::IndexRNNDescent::PCAConfig;

    struct SearchResult {
        std::vector<int> ids;
        std::vector<float> distances;
    };

    Solution() noexcept;
    ~Solution();

    void build(int dimension, std::vector<float> base = {}, const BuildConfig &build_config = {},
               const SearchConfig &search_config = {}, const PCAConfig &pca_config = {});
    void reset();

    std::vector<int> insert(const std::vector<float> &vectors);
    std::size_t erase(const std::vector<int> &ids);
    void rebuild();
    std::size_t size() const;

    // Results use query-major order, with topk entries per query.
    [[nodiscard]] SearchResult search(const std::vector<float> &queries, int topk);
    void search(const std::vector<float> &queries, SearchResult &result, int topk);

    void search(const std::vector<float> &queries, std::vector<int> &ids, int topk);
    void search(const rnndescent::FloatMatrixView &queries, const rnndescent::SearchResultView &result);
    void search_batch(const std::vector<float> &queries, std::vector<int> &ids, int topk);
    // Distances from the overloads that return only IDs.
    const std::vector<float> &distance_buffer() const { return distances_; }

    // Apply to subsequent parallel single-query searches on the built index.
    void set_single_query_limits(int candidates_per_worker, int expansions_per_worker = 0);
    void flush_perf_stats();

  private:
    void search_vectors(const std::vector<float> &queries, std::vector<int> &ids, std::vector<float> &distances, int topk);
    rnndescent::MutableIndex &require_index();
    std::unique_ptr<rnndescent::MutableIndex> index_;
    std::vector<float> distances_;
};

#endif
