#include "CandidateReranker.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <utility>

#include "../common/Assertions.h"
#include "../discomputer/PlatformSimdDistanceComputer.h"

namespace rnndescent {
namespace {

template <class Compare = std::less<SingleNeighbor>>
void keep_closest(std::vector<SingleNeighbor> &candidates, size_t count, Compare compare = {}) {
    if (count < candidates.size()) {
        std::nth_element(candidates.begin(), candidates.begin() + count, candidates.end(), compare);
        candidates.resize(count);
    }
}

} // namespace

CandidateReranker::CandidateReranker(const FloatMatrixView &base, int graph_dimension, int candidate_count,
                                     const config::SearchConfig &config,
                                     const int *graph_row_order)
    : CandidateReranker(SelectedDistanceComputerFactory::create_refine_search(base.data_ptr(), base.row_count(), base.dimension()), graph_dimension) {
    shortlist_enabled_ = config.rerank_quantization.has_value();
    // Byte navigation scores are already the original-dimensional byte
    // scores when PCA is disabled. Packed navigation uses a different
    // encoding from the affine packed reranker even in the original space.
    reuse_graph_scores_ = graph_dimension == base.dimension() &&
                         config.graph_quantization == QuantizedFormat::Byte &&
                         config.rerank_quantization == QuantizedFormat::Byte;
    if (!reuse_graph_scores_ && config.uses_coarse_shortlist(candidate_count)) {
        graph_ordered_codes_ = graph_row_order != nullptr;
        quantized_ = SelectedDistanceComputerFactory::create_quantized_refine(base.data_ptr(), base.row_count(),
                                                                             base.dimension(), graph_row_order,
                                                                             *config.rerank_quantization);
    }
}

CandidateReranker::CandidateReranker(std::unique_ptr<MyDistanceComputer> fp32, int graph_dimension,
                                     std::unique_ptr<MyDistanceComputer> quantized)
    : fp32_(std::move(fp32)), quantized_(std::move(quantized)), reuse_graph_scores_(fp32_->dimension() == graph_dimension) {}

void CandidateReranker::set_queries(const FloatMatrixView &queries) {
    fp32_->set_query(queries.data_ptr(), queries.row_count());
    if (quantized_)
        quantized_->set_query(queries.data_ptr(), queries.row_count());
}

void CandidateReranker::rerank(int query_id, std::vector<SingleNeighbor> &candidates, int fp32_limit, int topk,
                               const int *original_ids) const {
    const auto score = [&](MyDistanceComputer &computer, const int *row_order) {
        if (row_order) {
            for (auto &candidate : candidates)
                candidate.id = row_order[candidate.id];
        }
        computer.score_candidates(query_id, candidates.data(), candidates.size());
    };

    const size_t fp32_count = std::max(fp32_limit, topk);
    if (shortlist_enabled_ && fp32_limit > 0 && fp32_count < candidates.size()) {
        if (quantized_) {
            // BFS-ordered codes keep graph IDs until the shortlist is selected.
            score(*quantized_, graph_ordered_codes_ ? nullptr : original_ids);
            if (!graph_ordered_codes_)
                original_ids = nullptr;
        } else {
            RNNDESCENT_ASSERT_MSG(reuse_graph_scores_, "shortlisting requires compatible original-dimensional scores");
        }
        keep_closest(candidates, fp32_count);
    }

    score(*fp32_, original_ids);
    keep_closest(candidates, topk);
}

void CandidateReranker::rerank_flat(int query_id, std::vector<SingleNeighbor> &candidates, int fp32_limit, int topk) const {
    RNNDESCENT_ASSERT_MSG(quantized_, "flat reranking requires a quantized distance computer");
    quantized_->score_candidates(query_id, candidates.data(), candidates.size());
    keep_closest(candidates, std::max(fp32_limit, topk), SingleNeighbor::closer_by_distance_and_id);
    fp32_->score_candidates(query_id, candidates.data(), candidates.size());
    keep_closest(candidates, topk, SingleNeighbor::closer_by_distance_and_id);
}

void CandidateReranker::write_topk(std::vector<SingleNeighbor> &candidates, const SearchResultView &result) {
    const auto topk = static_cast<std::size_t>(result.topk());
    const auto kept = std::min(topk, candidates.size());
    if (kept < candidates.size())
        std::partial_sort(candidates.begin(), candidates.begin() + kept, candidates.end(), SingleNeighbor::closer_by_distance_and_id);
    else
        std::sort(candidates.begin(), candidates.end(), SingleNeighbor::closer_by_distance_and_id);

    for (std::size_t i = 0; i < kept; ++i) {
        result.indices_ptr()[i] = candidates[i].id;
        result.distances_ptr()[i] = candidates[i].distance;
    }
    std::fill_n(result.indices_ptr() + kept, topk - kept, -1);
    std::fill_n(result.distances_ptr() + kept, topk - kept, std::numeric_limits<float>::infinity());
}

} // namespace rnndescent
