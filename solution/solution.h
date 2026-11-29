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
    Solution() noexcept;
    ~Solution();

    void build(int dimension, std::vector<float> base = {}, const rnndescent::RNNDescent::BuildConfig &build_config = {},
               const rnndescent::RNNDescent::SearchConfig &search_config = {},
               const rnndescent::IndexRNNDescent::PCAConfig &pca_config = {});
    void reset();

    std::vector<int> insert(const std::vector<float> &vectors);
    std::size_t erase(const std::vector<int> &ids);
    void rebuild();
    std::size_t size() const;

    void search(const std::vector<float> &queries, std::vector<int> &ids, int topk);
    void search(const rnndescent::FloatMatrixView &queries, const rnndescent::SearchResultView &result);
    void search_batch(const std::vector<float> &queries, std::vector<int> &ids, int topk);
    const std::vector<float> &distance_buffer() const { return distances_; }

    // Apply to subsequent parallel single-query searches on the built index.
    void set_single_query_limits(int candidates_per_worker, int expansions_per_worker = 0);
    void flush_perf_stats();

  private:
    rnndescent::MutableIndex &require_index();
    std::unique_ptr<rnndescent::MutableIndex> index_;
    std::vector<float> distances_;
};

#endif
