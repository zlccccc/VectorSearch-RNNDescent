#pragma once

#include "IndexRNNDescent.h"

#include <cstddef>

namespace rnndescent {

class MutableIndex {
  public:
    MutableIndex(int dimension, std::vector<float> base, const RNNDescent::BuildConfig &build_config,
                 const RNNDescent::SearchConfig &search_config, const IndexRNNDescent::PCAConfig &pca_config);

    int dimension() const { return dimension_; }
    std::size_t size() const { return static_cast<std::size_t>(main_->rows.live_count) + delta_.live_count; }
    std::vector<int> insert(const std::vector<float> &vectors);
    std::size_t erase(const std::vector<int> &ids);
    void rebuild();
    void search(const FloatMatrixView &queries, const SearchResultView &result);
    void set_single_query_limits(int candidates_per_worker, int expansions_per_worker);
    void flush_perf_stats();

  private:
    struct RowState {
        int id;
        bool deleted = false;
    };

    struct VectorRows {
        std::vector<float> values;
        // Metadata stays in storage order, sorted by public ID.
        std::vector<RowState> metadata;
        int live_count = 0;

        int row_count() const { return static_cast<int>(metadata.size()); }
        FloatMatrixView view(int dimension) const { return {values.data(), row_count(), dimension}; }
        bool erase(int id);
        void append_live_to(VectorRows &destination, int dimension) const;
        void compact(int dimension);
    };

    struct MainSnapshot {
        VectorRows rows;
        int entry_limit = 0;
        std::unique_ptr<IndexRNNDescent> graph;
        std::unique_ptr<MyDistanceComputer> exact;
        std::vector<SingleNeighbor> exact_candidates;

        MyDistanceComputer &prepare_exact_search(const FloatMatrixView &queries, bool graph_searched);
    };

    int checked_row_count(const std::vector<float> &vectors) const;
    std::unique_ptr<MainSnapshot> build_snapshot(VectorRows rows) const;
    void search_main(const FloatMatrixView &queries, const SearchResultView &result, int topk);
    void merge_delta(const FloatMatrixView &queries, const SearchResultView &result, int main_topk, int delta_topk);
    void prepare_delta(const FloatMatrixView &queries);

    int dimension_;
    RNNDescent::BuildConfig build_config_;
    RNNDescent::SearchConfig search_config_;
    IndexRNNDescent::PCAConfig pca_config_;
    int next_id_ = 0;
    std::unique_ptr<MainSnapshot> main_;
    VectorRows delta_;
    std::unique_ptr<CandidateReranker> delta_reranker_;
    std::vector<int> graph_ids_;
    std::vector<float> graph_distances_;
    std::vector<std::vector<SingleNeighbor>> candidate_buffers_;
};

} // namespace rnndescent
