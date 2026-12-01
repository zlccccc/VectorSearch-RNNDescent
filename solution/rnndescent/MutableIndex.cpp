#include "MutableIndex.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <omp.h>
#include <utility>

namespace rnndescent {
namespace {

void validate_finite(const float *data, std::size_t count) {
    // A bitwise reduction lets the compiler vectorize the check.
    int all_finite = 1;
    for (std::size_t i = 0; i < count; ++i)
        all_finite &= std::isfinite(data[i]);
    if (!all_finite)
        throw std::invalid_argument("mutable index vectors must contain finite values");
}

} // namespace

bool MutableIndex::VectorRows::erase(int id) {
    if (metadata.empty() || id < metadata.front().id || id > metadata.back().id)
        return false;

    const int first_id = metadata.front().id;
    const int offset = id - first_id;
    const int last_row = row_count() - 1;
    const int gaps = metadata.back().id - first_id - last_row;
    auto row = metadata.begin();
    if (gaps == 0) {
        row += offset;
    } else {
        auto first = metadata.begin();
        auto last = metadata.end();
        constexpr int max_narrow_search_gaps = 1024;
        if (gaps <= max_narrow_search_gaps) {
            // A matching row is at offset minus the number of missing IDs before it.
            first += std::max(0, offset - gaps);
            last = metadata.begin() + (std::min(offset, last_row) + 1);
        }
        row = std::lower_bound(first, last, id, [](const RowState &candidate, int id) { return candidate.id < id; });
    }
    if (row->id != id || row->deleted)
        return false;
    row->deleted = true;
    --live_count;
    return true;
}

void MutableIndex::VectorRows::append_live_to(VectorRows &destination, int dimension) const {
    const auto matrix = view(dimension);
    for (int row = 0; row < row_count(); ++row) {
        if (metadata[row].deleted)
            continue;
        const auto *vector = matrix.row_ptr(row);
        destination.values.insert(destination.values.end(), vector, vector + dimension);
        destination.metadata.push_back(metadata[row]);
    }
    destination.live_count += live_count;
}

void MutableIndex::VectorRows::compact(int dimension) {
    if (live_count == row_count())
        return;
    const auto matrix = view(dimension);
    int kept = 0;
    for (int row = 0; row < row_count(); ++row) {
        if (metadata[row].deleted)
            continue;
        if (kept != row) {
            std::copy_n(matrix.row_ptr(row), dimension, values.data() + static_cast<std::size_t>(kept) * dimension);
            metadata[kept] = metadata[row];
        }
        ++kept;
    }
    metadata.resize(kept);
    values.resize(static_cast<std::size_t>(kept) * dimension);
}

MutableIndex::MutableIndex(int dimension, std::vector<float> base, const RNNDescent::BuildConfig &build_config,
                           const RNNDescent::SearchConfig &search_config, const IndexRNNDescent::PCAConfig &pca_config)
    : dimension_(dimension), build_config_(build_config),
      search_config_(config::sanitize_search_config(search_config)), pca_config_(pca_config) {
    if (dimension_ <= 0 || dimension_ > SelectedSaveNeighborDiscomputer::max_dimension)
        throw std::invalid_argument("mutable index dimension is outside the 8-bit quantization range");
    VectorRows rows;
    rows.live_count = checked_row_count(base);
    rows.metadata.reserve(rows.live_count);
    for (int id = 0; id < rows.live_count; ++id)
        rows.metadata.push_back({id});
    next_id_ = rows.live_count;
    rows.values = std::move(base);
    main_ = build_snapshot(std::move(rows));
}

std::vector<int> MutableIndex::insert(const std::vector<float> &vectors) {
    const int count = checked_row_count(vectors);
    if (count == 0)
        return {};
    if (count > std::numeric_limits<int>::max() - next_id_)
        throw std::length_error("mutable index has exhausted vector IDs");

    std::vector<int> ids(count);
    const auto previous_count = delta_.metadata.size();
    delta_.metadata.resize(previous_count + count);
    // FP32 refinement holds a pointer into the delta matrix.
    delta_reranker_.reset();
    try {
        delta_.values.insert(delta_.values.end(), vectors.begin(), vectors.end());
    } catch (...) {
        delta_.metadata.resize(previous_count);
        throw;
    }
    for (int i = 0; i < count; ++i) {
        ids[i] = next_id_++;
        delta_.metadata[previous_count + i] = {ids[i]};
    }
    delta_.live_count += count;
    return ids;
}

std::size_t MutableIndex::erase(const std::vector<int> &ids) {
    std::size_t erased = 0;
    const int previous_main_live = main_->rows.live_count;
    const int previous_delta_live = delta_.live_count;
    for (int id : ids)
        erased += main_->rows.erase(id) || delta_.erase(id);
    if (previous_main_live != main_->rows.live_count)
        main_->exact_candidates.clear();
    if (previous_delta_live != delta_.live_count)
        delta_reranker_.reset();
    return erased;
}

void MutableIndex::rebuild() {
    if (main_->rows.live_count == main_->rows.row_count() && delta_.metadata.empty())
        return;
    VectorRows live;
    live.values.reserve(size() * dimension_);
    live.metadata.reserve(size());
    main_->rows.append_live_to(live, dimension_);
    delta_.append_live_to(live, dimension_);
    main_ = build_snapshot(std::move(live));
    delta_reranker_.reset();
    delta_ = {};
    candidate_buffers_.clear();
}

void MutableIndex::set_single_query_limits(int candidates_per_worker, int expansions_per_worker) {
    if (candidates_per_worker < 0 || expansions_per_worker < 0)
        throw std::runtime_error("single-query limits must be non-negative");
    if (main_->graph)
        main_->graph->set_single_query_limits(candidates_per_worker, expansions_per_worker);
    search_config_.single_query_limits = {candidates_per_worker, expansions_per_worker};
}

void MutableIndex::flush_perf_stats() {
    if (main_->graph)
        main_->graph->flush_perf_stats();
}

void MutableIndex::search(const FloatMatrixView &queries, const SearchResultView &result) {
    queries.validate("query batch");
    result.validate();
    if (queries.dimension() != dimension_)
        throw std::invalid_argument("query dimension does not match index dimension");
    const int query_count = queries.row_count();
    validate_finite(queries.data_ptr(), static_cast<std::size_t>(query_count) * dimension_);

    const int topk = result.topk();
    const auto &main = main_->rows;
    if (topk <= main_->entry_limit && delta_.live_count == 0 && main.live_count == main.row_count()) {
        // The snapshot keeps rows in public ID order, including after a rebuild.
        const bool has_id_gaps = main.metadata.back().id != main.row_count() - 1;
        main_->graph->search(queries, result);
        if (has_id_gaps) {
            auto *ids = result.indices_ptr();
            const auto count = static_cast<std::size_t>(query_count) * topk;
            for (std::size_t i = 0; i < count; ++i)
                ids[i] = main.metadata[ids[i]].id;
        }
        return;
    }
    const int main_topk = std::min(topk, main.live_count);
    const int delta_topk = std::min(topk, delta_.live_count);
    const auto main_results = search_main(queries, main_topk);
    if (delta_topk == 0) {
        for (int q = 0; q < query_count; ++q) {
            const auto output = result.slice(q);
            if (main_results) {
                const auto row = main_results->slice(q);
                std::copy_n(row.indices_ptr(), main_topk, output.indices_ptr());
                std::copy_n(row.distances_ptr(), main_topk, output.distances_ptr());
            }
            output.pad_after(main_topk);
        }
        return;
    }

    prepare_delta(queries);
    const int fp32_budget = search_config_.fp32_refine_max > 0 ? search_config_.fp32_refine_max
                                                           : RNNDescent::SearchConfig{}.fp32_refine_max;
    // The graph search already dispatched its workers. Run small delta scans on the caller.
    constexpr std::size_t min_parallel_scan_bytes = 2 * 1024 * 1024;
    const auto bytes_per_query = static_cast<std::size_t>(delta_.live_count) * dimension_;
    const auto parallel_threshold = (min_parallel_scan_bytes + query_count - 1) / query_count;
    const int workers = bytes_per_query >= parallel_threshold ? std::min(query_count, search_config_.num_threads) : 1;
    if (candidate_buffers_.size() < static_cast<std::size_t>(workers))
        candidate_buffers_.resize(workers);
    const auto capacity = std::max(static_cast<std::size_t>(delta_.live_count), static_cast<std::size_t>(main_topk) + delta_topk);
    for (int worker = 0; worker < workers; ++worker)
        candidate_buffers_[worker].reserve(capacity);

    const auto search_row = [&](int q, std::vector<SingleNeighbor> &candidates) {
        candidates.clear();
        for (int row = 0; row < delta_.live_count; ++row)
            candidates.emplace_back(row, 0.0f);
        delta_reranker_->rerank_flat(q, candidates, fp32_budget, delta_topk);
        for (auto &candidate : candidates)
            candidate.id = delta_.metadata[candidate.id].id;
        if (main_results) {
            const auto row = main_results->slice(q);
            for (int i = 0; i < main_topk; ++i)
                candidates.emplace_back(row.indices_ptr()[i], row.distances_ptr()[i]);
        }
        CandidateReranker::write_topk(candidates, result.slice(q));
    };
    if (workers == 1) {
        for (int q = 0; q < query_count; ++q)
            search_row(q, candidate_buffers_.front());
        return;
    }
#pragma omp parallel for num_threads(workers)
    for (int q = 0; q < query_count; ++q)
        search_row(q, candidate_buffers_[omp_get_thread_num()]);
}

int MutableIndex::checked_row_count(const std::vector<float> &vectors) const {
    if (vectors.size() % dimension_ != 0)
        throw std::invalid_argument("vector size must be divisible by index dimension");
    const auto count = vectors.size() / dimension_;
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("mutable index vector count exceeds the supported range");
    validate_finite(vectors.data(), vectors.size());
    return static_cast<int>(count);
}

std::unique_ptr<MutableIndex::MainSnapshot> MutableIndex::build_snapshot(VectorRows rows) const {
    auto snapshot = std::make_unique<MainSnapshot>();
    snapshot->rows = std::move(rows);
    const int count = snapshot->rows.row_count();
    if (count < 4 || (pca_config_.applies_to(dimension_) && count < pca_config_.out_dim))
        return snapshot;

    snapshot->entry_limit = config::sanitize_search_config(search_config_, 1, count).num_initialize;
    snapshot->graph = std::make_unique<IndexRNNDescent>(dimension_, false, build_config_, search_config_, pca_config_);
    snapshot->graph->build(snapshot->rows.view(dimension_));
    return snapshot;
}

MyDistanceComputer &MutableIndex::MainSnapshot::prepare_exact_search(const FloatMatrixView &queries, bool graph_searched) {
    if (!graph && !exact) {
        const auto matrix = rows.view(queries.dimension());
        exact = SelectedDistanceComputerFactory::create_refine_search(matrix.data_ptr(), matrix.row_count(), matrix.dimension());
    }
    auto &distance = graph ? graph->exact_distance_computer() : *exact;
    if (!graph_searched)
        distance.set_query(queries.data_ptr(), queries.row_count());

    if (exact_candidates.empty()) {
        exact_candidates.reserve(rows.live_count);
        for (int row = 0; row < rows.row_count(); ++row) {
            if (!rows.metadata[row].deleted)
                exact_candidates.emplace_back(row, 0.0f);
        }
    }
    return distance;
}

std::optional<SearchResultView> MutableIndex::search_main(const FloatMatrixView &queries, int topk) {
    if (topk == 0)
        return std::nullopt;
    const auto &rows = main_->rows;
    const int deleted = rows.row_count() - rows.live_count;
    const int fetch = topk <= main_->entry_limit ? std::min(main_->entry_limit, topk + std::min(topk, deleted)) : 0;
    const int stride = std::max(fetch, topk);
    const auto count = static_cast<std::size_t>(queries.row_count()) * stride;
    main_ids_.resize(count);
    main_distances_.resize(count);
    const auto results = SearchResultView::from_vectors(main_ids_, main_distances_, stride);
    if (fetch > 0)
        main_->graph->search(queries, results);

    auto &exact_candidates = main_->exact_candidates;
    MyDistanceComputer *exact = nullptr;
    std::vector<SingleNeighbor> exact_topk;
    for (int q = 0; q < queries.row_count(); ++q) {
        const auto result = results.slice(q);
        auto *ids = result.indices_ptr();
        auto *distances = result.distances_ptr();
        int found = 0;
        for (int i = 0; i < fetch && found < topk; ++i) {
            const auto &row = rows.metadata[ids[i]];
            if (!row.deleted) {
                ids[found] = row.id;
                distances[found++] = distances[i];
            }
        }
        if (found == topk)
            continue;
        if (!exact) {
            exact = &main_->prepare_exact_search(queries, fetch > 0);
            exact_topk.resize(topk);
        }
        exact->score_candidates(q, exact_candidates.data(), exact_candidates.size());
        // Leave the live rows in storage order for the next FP32 scan.
        std::partial_sort_copy(exact_candidates.begin(), exact_candidates.end(), exact_topk.begin(), exact_topk.end(),
                               SingleNeighbor::closer_by_distance_and_id);
        for (int i = 0; i < topk; ++i) {
            ids[i] = rows.metadata[exact_topk[i].id].id;
            distances[i] = exact_topk[i].distance;
        }
    }
    return results;
}

void MutableIndex::prepare_delta(const FloatMatrixView &queries) {
    if (!delta_reranker_) {
        delta_.compact(dimension_);
        const auto matrix = delta_.view(dimension_);
        auto quantized = SelectedDistanceComputerFactory::create_quantized_refine(matrix.data_ptr(), matrix.row_count(), dimension_);
        auto fp32 = SelectedDistanceComputerFactory::create_refine_search(matrix.data_ptr(), matrix.row_count(), dimension_);
        delta_reranker_ = std::make_unique<CandidateReranker>(std::move(fp32), dimension_, std::move(quantized));
    }
    delta_reranker_->set_queries(queries);
}

} // namespace rnndescent
