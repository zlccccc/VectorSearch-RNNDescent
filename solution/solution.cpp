#include "solution.h"
#include "rnndescent/MutableIndex.h"

#include <limits>
#include <stdexcept>
#include <utility>

using rnndescent::FloatMatrixView;
using rnndescent::MutableIndex;
using rnndescent::SearchResultView;

Solution::Solution() noexcept = default;
Solution::~Solution() = default;

void Solution::build(int dimension, std::vector<float> base, const BuildConfig &build_config,
                     const SearchConfig &search_config, const PCAConfig &pca_config) {
    index_ = std::make_unique<MutableIndex>(dimension, std::move(base), build_config, search_config, pca_config);
    distances_.clear();
}

void Solution::reset() {
    index_.reset();
    distances_.clear();
}

std::vector<int> Solution::insert(const std::vector<float> &vectors) {
    return require_index().insert(vectors);
}

std::size_t Solution::erase(const std::vector<int> &ids) {
    return require_index().erase(ids);
}

void Solution::rebuild() {
    require_index().rebuild();
}

std::size_t Solution::size() const {
    return index_ ? index_->size() : 0;
}

Solution::SearchResult Solution::search(const std::vector<float> &queries, int topk) {
    SearchResult result;
    search_vectors(queries, result.ids, result.distances, topk);
    return result;
}

void Solution::search(const std::vector<float> &queries, SearchResult &result, int topk) {
    search_vectors(queries, result.ids, result.distances, topk);
}

void Solution::search(const std::vector<float> &queries, std::vector<int> &ids, int topk) {
    search_vectors(queries, ids, distances_, topk);
}

void Solution::search_vectors(const std::vector<float> &queries, std::vector<int> &ids, std::vector<float> &distances, int topk) {
    auto &index = require_index();
    if (topk <= 0)
        throw std::runtime_error("search topk must be positive");
    const int dimension = index.dimension();
    if (queries.size() % dimension != 0)
        throw std::runtime_error("query size must be divisible by index dimension");
    const std::size_t rows = queries.size() / dimension;
    if (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("query row count exceeds the supported range");
    ids.resize(rows * topk);
    distances.resize(ids.size());
    if (rows != 0)
        index.search({queries.data(), static_cast<int>(rows), dimension}, {ids.data(), distances.data(), topk});
}

void Solution::search(const FloatMatrixView &queries, const SearchResultView &result) {
    auto &index = require_index();
    result.validate_capacity(queries.row_count());
    index.search(queries, result);
}

void Solution::search_batch(const std::vector<float> &queries, std::vector<int> &ids, int topk) {
    search(queries, ids, topk);
}

void Solution::set_single_query_limits(int candidates_per_worker, int expansions_per_worker) {
    require_index().set_single_query_limits(candidates_per_worker, expansions_per_worker);
}

void Solution::flush_perf_stats() {
    if (index_)
        index_->flush_perf_stats();
}

MutableIndex &Solution::require_index() {
    if (!index_)
        throw std::runtime_error("index has not been built");
    return *index_;
}
