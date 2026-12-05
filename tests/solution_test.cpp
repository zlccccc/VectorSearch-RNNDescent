#include "ReferenceDistance.h"
#include "solution/rnndescent/search/QueryWorkers.h"
#include "solution/solution.h"

#include <algorithm>
#include <array>
#include <gmock/gmock.h>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tests {
namespace {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

TEST(SolutionTest, ReturnsOwnedResultsAndReusesCallerResults) {
    Solution solution;
    solution.build(1, {0, 2, 5});
    std::vector<int> legacy_ids;
    solution.search({2}, legacy_ids, 1);
    EXPECT_THAT(legacy_ids, ::testing::ElementsAre(1));

    const auto result = solution.search({1, 5}, 4);
    const auto missing = std::numeric_limits<float>::infinity();
    EXPECT_THAT(result.ids, ::testing::ElementsAre(0, 1, 2, -1, 2, 1, 0, -1));
    EXPECT_THAT(result.distances, ::testing::ElementsAre(1, 1, 16, missing, 0, 9, 25, missing));
    EXPECT_THAT(solution.distance_buffer(), ::testing::ElementsAre(0));

    Solution::SearchResult reused;
    solution.search({1, 5}, reused, 4);
    EXPECT_EQ(reused.ids, result.ids);
    EXPECT_EQ(reused.distances, result.distances);
    solution.search({5}, reused, 1);
    EXPECT_THAT(reused.ids, ::testing::ElementsAre(2));
    EXPECT_THAT(reused.distances, ::testing::ElementsAre(0));
    solution.search({}, reused, 1);
    EXPECT_TRUE(reused.ids.empty());
    EXPECT_TRUE(reused.distances.empty());
    solution.reset();
    EXPECT_EQ(result.ids[4], 2);
    EXPECT_EQ(result.distances[5], 9);
}

TEST(SolutionTest, RejectsTooSmallResultVectorsBeforeWriting) {
    Solution solution;
    solution.build(1, {0, 2, 5});
    const std::vector<float> queries{0, 5};
    const auto query_view = rnndescent::FloatMatrixView::from_vector(queries, 1);
    std::vector<int> ids(4, -10);
    std::vector<float> distances(4, -10);
    const auto result = rnndescent::SearchResultView::from_vectors(ids, distances, 2);

    EXPECT_THROW(solution.search(query_view, result.slice(1)), std::runtime_error);
    EXPECT_THROW(result.slice(2), std::runtime_error);
    EXPECT_THAT(ids, ::testing::Each(-10));
    EXPECT_THAT(distances, ::testing::Each(-10));

    solution.search({queries.data() + 1, 1, 1}, result.slice(1));
    EXPECT_THAT(ids, ::testing::ElementsAre(-10, -10, 2, 1));
    EXPECT_THAT(distances, ::testing::ElementsAre(-10, -10, 0, 9));
}

TEST(MutableSolutionTest, AppliesBatchesAndPreservesIdsAcrossRebuildAndReset) {
    Solution solution;
    EXPECT_THROW(solution.insert({1.0f}), std::runtime_error);
    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = build.T2 = 1;
    build.num_threads = 2;
    build.random_init = false;
    rnndescent::RNNDescent::SearchConfig search;
    search.num_threads = 2;
    search.fp32_refine_max = 0;
    search.rerank_quantization = std::nullopt;
    solution.build(1, {0, 1, 2, 3, 4, 5}, build, search);
    ASSERT_EQ(solution.size(), 6);
    EXPECT_THROW(solution.insert({20, std::numeric_limits<float>::quiet_NaN()}), std::invalid_argument);
    EXPECT_EQ(solution.size(), 6);
    EXPECT_TRUE(solution.insert({}).empty());
    EXPECT_THAT(solution.insert({10, 21, 30}), ::testing::ElementsAre(6, 7, 8));
    EXPECT_EQ(solution.erase({3, 7, 3, 7, -1, 800}), 2);
    ASSERT_EQ(solution.size(), 7);

    const std::vector<float> queries{10, 30};
    std::vector<int> ids;
    solution.search_batch(queries, ids, 2);
    EXPECT_THAT(ids, ::testing::ElementsAre(6, 5, 8, 6));
    EXPECT_THAT(solution.distance_buffer(), ::testing::ElementsAre(0, 25, 0, 400));

    std::array<int, 16> result_ids{};
    std::array<float, 16> distances{};
    const rnndescent::FloatMatrixView query_view{queries.data(), 2, 1};
    const rnndescent::SearchResultView result_view{result_ids.data(), distances.data(), 8};
    solution.search(query_view, result_view);
    const auto mixed_ids = result_ids;
    const auto mixed_distances = distances;
    solution.rebuild();
    solution.search(query_view, result_view);
    EXPECT_EQ(result_ids, mixed_ids);
    EXPECT_EQ(distances, mixed_distances);
    EXPECT_THAT(result_ids, ::testing::ElementsAre(6, 5, 4, 2, 1, 0, 8, -1, 8, 6, 5, 4, 2, 1, 0, -1));
    EXPECT_EQ(distances[6], 400);
    EXPECT_EQ(distances[7], std::numeric_limits<float>::infinity());
    solution.search_batch({0, 4}, ids, 1);
    EXPECT_THAT(ids, ::testing::ElementsAre(0, 4));
    EXPECT_THAT(solution.distance_buffer(), ::testing::ElementsAre(0, 0));
    solution.search({10}, ids, 7);
    EXPECT_THAT(ids, ::testing::ElementsAre(6, 5, 4, 2, 1, 0, 8));
    solution.search({0}, ids, 4);
    EXPECT_THAT(ids, ::testing::ElementsAre(0, 1, 2, 4));
    EXPECT_EQ(solution.erase({3, 7, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}), 0);
    EXPECT_THAT(solution.insert({40}), ::testing::ElementsAre(9));
    EXPECT_EQ(solution.erase({0, 1, 2, 4, 5, 6, 8, 9}), 8);
    solution.rebuild();
    solution.search({40}, ids, 2);
    EXPECT_THAT(ids, ::testing::ElementsAre(-1, -1));
    EXPECT_THAT(solution.insert({42}), ::testing::ElementsAre(10));
    solution.search({42}, ids, 2);
    EXPECT_THAT(ids, ::testing::ElementsAre(10, -1));

    solution.reset();
    EXPECT_EQ(solution.size(), 0);
    EXPECT_THROW(solution.search({42}, ids, 2), std::runtime_error);
    solution.build(1);
    EXPECT_THAT(solution.insert({42}), ::testing::ElementsAre(0));
}

TEST(MutableSolutionTest, FillsTopKWhenDeletedRowsExhaustGraphCandidates) {
    std::vector<float> base(24);
    std::iota(base.begin(), base.end(), 0);
    Solution solution;
    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = build.T2 = 1;
    build.num_threads = 2;
    build.random_init = false;
    rnndescent::RNNDescent::SearchConfig search;
    search.num_initialize = search.search_L = search.refine_max = 4;
    search.num_threads = 2;
    solution.build(1, base, build, search);
    std::vector<int> deleted(20);
    std::iota(deleted.begin(), deleted.end(), 0);
    ASSERT_EQ(solution.erase(deleted), 20);

    std::vector<int> ids;
    solution.search_batch({0, 23}, ids, 2);
    EXPECT_THAT(ids, ::testing::ElementsAre(20, 21, 23, 22));
    EXPECT_THAT(solution.distance_buffer(), ::testing::ElementsAre(400, 441, 0, 1));

    ASSERT_EQ(solution.erase({20}), 1);
    solution.search({0}, ids, 2);
    EXPECT_THAT(ids, ::testing::ElementsAre(21, 22));
    solution.search_batch({0, 23}, ids, 4);
    const auto missing = std::numeric_limits<float>::infinity();
    EXPECT_THAT(ids, ::testing::ElementsAre(21, 22, 23, -1, 23, 22, 21, -1));
    EXPECT_THAT(solution.distance_buffer(), ::testing::ElementsAre(441, 484, 529, missing, 0, 1, 4, missing));
}

TEST(MutableSolutionTest, ReencodesDeltaAfterInsertAndAfterDeletingAnOutlier) {
    Solution solution;
    rnndescent::RNNDescent::SearchConfig search;
    search.fp32_refine_max = 1;
    solution.build(1, {}, {}, search);
    std::vector<int> ids;
    EXPECT_THAT(solution.insert({0.25f, 0.75f}), ::testing::ElementsAre(0, 1));
    solution.search({0.75f}, ids, 1);
    EXPECT_THAT(ids, ::testing::ElementsAre(1));
    EXPECT_THAT(solution.insert({2048}), ::testing::ElementsAre(2));
    solution.search({0.75f}, ids, 1);
    EXPECT_THAT(ids, ::testing::ElementsAre(0));
    EXPECT_EQ(solution.erase({2}), 1);
    solution.search({0.75f}, ids, 1);
    EXPECT_THAT(ids, ::testing::ElementsAre(1));
    EXPECT_THAT(solution.distance_buffer(), ::testing::ElementsAre(0));
}

TEST(MutableSolutionTest, UsesSmallMainSnapshotWhenPcaNeedsMoreRows) {
    Solution solution;
    const std::vector<float> base(6 * 8, 0);
    solution.build(8, base, {}, {}, {true, 7});
    EXPECT_THROW(solution.build(33287), std::invalid_argument);
    EXPECT_THROW(solution.insert({1}), std::invalid_argument);
    std::vector<int> ids;
    EXPECT_THROW(solution.search(std::vector<float>(8, std::numeric_limits<float>::infinity()), ids, 1), std::invalid_argument);
    solution.search(std::vector<float>(8), ids, 7);
    EXPECT_THAT(ids, ::testing::ElementsAre(0, 1, 2, 3, 4, 5, -1));
    solution.search({}, ids, 1);
    EXPECT_TRUE(ids.empty());
}

#ifndef RNNDESCENT_HAS_UINT4_KERNEL
TEST(MutableSolutionTest, FailedRebuildPreservesSearchableUpdates) {
    Solution solution;
    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = build.T2 = 1;
    build.num_threads = 2;
    rnndescent::RNNDescent::SearchConfig search;
    search.num_initialize = search.search_L = search.refine_max = 8;
    search.fp32_refine_max = 4;
    search.rerank_quantization = rnndescent::QuantizedFormat::UInt4;
    solution.build(1, {0, 1, 2, 3}, build, search);
    EXPECT_THAT(solution.insert({4, 5, 6, 7, 8}), ::testing::ElementsAre(4, 5, 6, 7, 8));
    EXPECT_EQ(solution.erase({1}), 1);
    std::vector<int> before, after;
    solution.search({8}, before, 9);
    EXPECT_THROW(solution.rebuild(), std::invalid_argument);
    EXPECT_EQ(solution.size(), 8);
    solution.search({8}, after, 9);
    EXPECT_THAT(after, ::testing::ElementsAre(8, 7, 6, 5, 4, 3, 2, 0, -1));
    EXPECT_EQ(after, before);
    EXPECT_THAT(solution.insert({9}), ::testing::ElementsAre(9));
}
#endif

TEST(RNNDescentTest, BoundsSmallGraphSamplingAndPadding) {
    const std::array<float, 7> base{0, 1, 2, 3, 4, 5, 6};
    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = build.T2 = 1;
    build.num_threads = 1;
    rnndescent::RNNDescent graph({base.data(), 7, 1}, false, build, {});
    EXPECT_EQ(graph.final_graph_neighbors.size(), base.size());
    EXPECT_THROW(graph.build({base.data(), 3, 1}, false, build, {}), std::invalid_argument);
    EXPECT_EQ(graph.final_graph_neighbors.size(), base.size());
}

TEST(SolutionTest, BuildsSearchesAndResetsWithPcaAndCache) {
    constexpr int dim = 65;
    constexpr int rows = 32;
    constexpr int topk = 5;
    constexpr int selected[] = {21, 2, 30, 5, 18};
    std::vector<float> base(rows * dim);
    for (int i = 0; i < rows; ++i)
        for (int k = 0; k < dim; ++k)
            base[i * dim + k] = float((41 * i + 13 * k + 5 * i * k + i * i) % 101 - 50) / 8;

    std::vector<float> queries;
    for (int id : selected) {
        queries.insert(queries.end(), base.begin() + id * dim, base.begin() + (id + 1) * dim);
        queries.back() += 0.25f;
    }
    Solution solution;
    std::vector<int> ids;
    EXPECT_THAT([&] { solution.search(queries, ids, topk); },
                ThrowsMessage<std::runtime_error>(HasSubstr("index has not been built")));

    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = 2;
    build.T2 = 2;
    build.S = 12;
    build.R = 16;
    build.K0 = 8;
    build.num_threads = 2;
    rnndescent::RNNDescent::SearchConfig search;
    search.num_threads = 2;
    search.beam_size = 2;
    // Refine every point so the expected IDs are independent of graph construction order.
    search.num_initialize = rows;
    search.search_L = rows;
    search.refine_max = rows;

    for (const auto &[pca, cache] : {std::pair{false, false}, std::pair{false, true},
                                     std::pair{true, false}, std::pair{true, true}}) {
        SCOPED_TRACE(::testing::Message() << "PCA=" << pca << ", cache=" << cache);
        build.neighbor_pool_size_limit_bytes = cache ? 1 << 20 : 0;
        solution.build(dim, base, build, search, {pca, pca ? 17 : 0});
        EXPECT_THAT([&] { solution.search({1, 2}, ids, topk); },
                    ThrowsMessage<std::runtime_error>(HasSubstr("query size must be divisible")));
        solution.search(queries, ids, rows + 1);
        EXPECT_EQ(ids.back(), -1);
        EXPECT_EQ(solution.distance_buffer().back(), std::numeric_limits<float>::infinity());
        solution.search(queries, ids, topk);
        const auto &distances = solution.distance_buffer();
        constexpr size_t queries_count = sizeof(selected) / sizeof(selected[0]);
        ASSERT_EQ(ids.size(), queries_count * topk);
        ASSERT_EQ(distances.size(), ids.size());
        for (size_t q = 0; q < queries_count; ++q) {
            std::array<std::pair<double, int>, rows> exact{};
            for (int i = 0; i < rows; ++i)
                exact[i] = {scalar_l2(base.data() + i * dim, queries.data() + q * dim, dim), i};
            std::sort(exact.begin(), exact.end());
            for (int i = 0; i < topk; ++i) {
                const size_t offset = q * topk + i;
                EXPECT_EQ(ids[offset], exact[i].second) << "query " << q << ", rank " << i;
                EXPECT_NEAR(distances[offset], exact[i].first, 1e-3) << "query " << q << ", rank " << i;
            }
        }
        solution.reset();
        EXPECT_THAT([&] { solution.search(queries, ids, topk); },
                    ThrowsMessage<std::runtime_error>(HasSubstr("index has not been built")));
    }
}

TEST(SolutionTest, QuantizedShortlistIsNeededOnlyBelowTheCandidateBudget) {
    constexpr int rows = 16, dimension = 5;
    std::vector<float> base(rows * dimension);
    for (int i = 0; i < rows; ++i)
        base[i * dimension] = static_cast<float>(i);
    const auto begin = base.begin() + 7 * dimension;
    const std::vector<float> query(begin, begin + dimension);

    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = build.T2 = 1;
    build.S = build.K0 = 8;
    build.num_threads = 1;
    rnndescent::RNNDescent::SearchConfig search;
    search.num_initialize = search.search_L = search.refine_max = rows + 4;
    search.rerank_quantization = rnndescent::QuantizedFormat::UInt4;
    search.fp32_refine_max = rows;

    Solution solution;
    solution.build(dimension, base, build, search);
    std::vector<int> ids;
    solution.search(query, ids, 1);
    EXPECT_EQ(ids, (std::vector<int>{7}));
    EXPECT_EQ(solution.distance_buffer(), (std::vector<float>{0}));

#ifndef RNNDESCENT_HAS_UINT4_KERNEL
    const std::vector<float> larger_base((rows + 4) * dimension);
    rnndescent::IndexRNNDescent index(dimension, false, build, search, {});
    index.build(rnndescent::FloatMatrixView::from_vector(base, dimension));
    index.reset();
    EXPECT_THAT([&] { index.build(rnndescent::FloatMatrixView::from_vector(larger_base, dimension)); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("uint4 quantization requires")));

    search.fp32_refine_max = rows - 1;
    EXPECT_THAT([&] { solution.build(dimension, base, build, search); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("uint4 quantization requires")));
#endif
}

TEST(SolutionTest, ReorderedQueryBatchReturnsResultsInInputOrder) {
    constexpr int rows = 64, dimension = 17, query_count = 32, topk = 5;
    std::mt19937 rng(57);
    std::vector<float> base(rows * dimension);
    for (float &value : base)
        value = static_cast<float>(rng() % 4096) / 2048.0f - 1.0f;

    std::vector<int> source_ids(query_count);
    std::vector<float> queries;
    for (int q = 0; q < query_count; ++q) {
        const int id = (17 * q + 9) % rows;
        source_ids[q] = id;
        const auto row = base.begin() + id * dimension;
        queries.insert(queries.end(), row, row + dimension);
    }

    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = build.T2 = 1;
    build.S = build.K0 = 8;
    build.R = 16;
    build.num_threads = 1;
    rnndescent::RNNDescent::SearchConfig search;
    search.search_L = search.refine_max = search.num_initialize = rows;
    search.fp32_refine_max = 0;
    search.num_threads = 4;

    Solution baseline, ordered;
    search.single_query_threads = 4;
    search.num_threads = 8;
    ordered.build(dimension, base, build, search, {true, 13});
    search.reorder_query_batch = false;
    search.single_query_threads = 1;
    search.persistent_query_workers = false;
    baseline.build(dimension, base, build, search, {true, 13});

    std::vector<int> expected, actual;
    baseline.search(queries, expected, topk);
    ordered.search_batch(queries, actual, topk);
    ASSERT_EQ(actual, expected);
    EXPECT_EQ(ordered.distance_buffer(), baseline.distance_buffer());
    ASSERT_EQ(actual.size(), query_count * topk);
    for (int q = 0; q < query_count; ++q)
        EXPECT_EQ(actual[q * topk], source_ids[q]);

    const std::pair<int, int> batches[] = {{0, 1}, {0, 2}, {0, 6}, {query_count - 1, 1},
                                         {0, 8}, {0, 15}, {0, 16}, {0, 17}, {0, 1}};
    for (const auto &[first, count] : batches) {
        SCOPED_TRACE(count);
        const auto query_begin = queries.begin() + first * dimension;
        const std::vector<float> subset(query_begin, query_begin + count * dimension);
        ordered.search(subset, actual, topk);
        const auto ids = expected.begin() + first * topk;
        const auto distances = baseline.distance_buffer().begin() + first * topk;
        EXPECT_EQ(actual, (std::vector<int>(ids, ids + count * topk)));
        EXPECT_EQ(ordered.distance_buffer(), (std::vector<float>(distances, distances + count * topk)));
    }
}

TEST(SolutionTest, ParallelSingleQueryMergesUniqueCandidatesAndResetsBetweenQueries) {
    constexpr int rows = 40, dimension = 17;
    std::vector<float> base(rows * dimension, 0.0f);
    for (int row = 0; row < rows; ++row)
        base[row * dimension] = static_cast<float>(row) / 8.0f;

    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = build.T2 = 1;
    build.S = build.K0 = 12;
    build.R = 16;
    build.num_threads = 1;
    rnndescent::RNNDescent::SearchConfig search;
    search.num_threads = 1;
    search.single_query_threads = 4;
    search.num_initialize = rows;
    search.search_L = rows / 2;
    search.refine_max = rows / 4;
    search.fp32_refine_max = 0;

    Solution solution;
    solution.build(dimension, base, build, search);
    EXPECT_THROW(solution.set_single_query_limits(-1, 1), std::runtime_error);
    for (int row : {7, 31, 7}) {
        if (row == 31)
            solution.set_single_query_limits(3, 1);
        else
            solution.set_single_query_limits(0);
        const auto begin = base.begin() + row * dimension;
        const std::vector<float> query(begin, begin + dimension);
        for (int topk : {5, rows}) {
            SCOPED_TRACE(::testing::Message() << "row=" << row << ", topk=" << topk);
            std::vector<int> ids;
            solution.search(query, ids, topk);
            ASSERT_EQ(ids.size(), topk);
            EXPECT_EQ(ids[0], row);
            auto unique = ids;
            std::sort(unique.begin(), unique.end());
            EXPECT_EQ(std::adjacent_find(unique.begin(), unique.end()), unique.end());
            const auto &distances = solution.distance_buffer();
            ASSERT_EQ(distances.size(), ids.size());
            EXPECT_TRUE(std::is_sorted(distances.begin(), distances.end()));
            for (int i = 0; i < topk; ++i) {
                ASSERT_GE(ids[i], 0);
                ASSERT_LT(ids[i], rows);
                EXPECT_EQ(distances[i], scalar_l2(query.data(), base.data() + ids[i] * dimension, dimension));
            }
        }
    }
}

TEST(QueryWorkersTest, ReusesWorkersWithDifferentActiveCountsAndRecoversAfterAnException) {
    using rnndescent::search::QueryWorkers;
    if (!QueryWorkers::can_run(4))
        GTEST_SKIP() << "Current OpenMP thread limits do not allow the fixed query team";
    auto team = QueryWorkers::create(2, 4);
    if (!team)
        GTEST_SKIP() << "Current OpenMP affinity does not allow the fixed query team";
    if (!team->matches(4))
        GTEST_SKIP() << "Current OpenMP places cannot host four query workers";

    std::array<std::thread::id, 4> ids{};
    auto identify = [&](int worker) { ids[worker] = std::this_thread::get_id(); };
    team->run(4, identify);
    const auto expected = ids;
    EXPECT_EQ(expected.front(), std::this_thread::get_id());
    auto unique = ids;
    std::sort(unique.begin(), unique.end());
    EXPECT_EQ(std::adjacent_find(unique.begin(), unique.end()), unique.end());

    auto fail_in_worker = [](int worker) {
        if (worker == 2)
            throw std::runtime_error("query worker failed");
    };
    EXPECT_THROW(team->run(3, fail_in_worker), std::runtime_error);
    for (int round = 0; round < 50; ++round) {
        for (int active : {2, 4, 3, 2}) {
            SCOPED_TRACE(active);
            ids = {};
            team->run(active, identify);
            for (int worker = 0; worker < 4; ++worker)
                EXPECT_EQ(ids[worker], worker < active ? expected[worker] : std::thread::id{});
        }
    }
}

TEST(SolutionTest, SeparatelyBuiltIndexesKeepTheirOwnNeighbors) {
    constexpr int first_dim = 65;
    constexpr int second_dim = 33;
    constexpr int rows = 128;
    constexpr int topk = 5;
    std::mt19937 rng(19);
    auto make_base = [&](int dim) {
        std::vector<float> base(rows * dim);
        for (float &coordinate : base)
            coordinate = static_cast<float>(rng() % 4096) / 2048.0f - 1.0f;
        return base;
    };
    const auto first_base = make_base(first_dim);
    const auto second_base = make_base(second_dim);
    const std::vector<float> first_queries(first_base.begin(), first_base.begin() + 16 * first_dim);
    const std::vector<float> second_queries(second_base.end() - 16 * second_dim, second_base.end());

    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = 2;
    build.T2 = 2;
    build.S = 16;
    build.R = 32;
    build.K0 = 12;
    build.num_threads = 1;
    rnndescent::RNNDescent::SearchConfig search;
    search.num_initialize = 16;
    search.search_L = 12;
    search.refine_max = 8;
    search.beam_size = 2;
    search.num_threads = 2;

    for (const bool first_cached : {false, true}) {
        SCOPED_TRACE(first_cached);
        Solution first, second;
        build.neighbor_pool_size_limit_bytes = first_cached ? 1 << 20 : 0;
        first.build(first_dim, first_base, build, search);
        std::vector<int> first_ids, second_ids, ids;
        first.search(first_queries, first_ids, topk);
        const auto first_distances = first.distance_buffer();

        build.neighbor_pool_size_limit_bytes = first_cached ? 0 : 1 << 20;
        second.build(second_dim, second_base, build, search);
        second.search(second_queries, second_ids, topk);
        const auto second_distances = second.distance_buffer();

        first.search(first_queries, ids, topk);
        EXPECT_EQ(ids, first_ids);
        EXPECT_EQ(first.distance_buffer(), first_distances);

        first.reset();
        second.search(second_queries, ids, topk);
        EXPECT_EQ(ids, second_ids);
        EXPECT_EQ(second.distance_buffer(), second_distances);
    }
}

TEST(SolutionTest, TwoStageRefinementReturnsOriginalFp32Distances) {
    constexpr int rows = 96, dim = 65;
    std::mt19937 rng(53);
    std::vector<float> base(rows * dim);
    for (auto &value : base)
        value = float(rng() % 4096) / 2048 - 1;
    const std::vector<float> queries(base.begin() + 17 * dim, base.begin() + 19 * dim);
    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = build.T2 = 1;
    build.S = build.K0 = 16;
    build.R = 32;
    build.num_threads = 1;
    rnndescent::RNNDescent::SearchConfig search;
    search.num_initialize = search.search_L = search.refine_max = rows;
    search.num_threads = 2;
    Solution solution;
    std::vector<int> ids;
    for (bool pca : {false, true}) {
        for (bool cache : {false, true}) {
            for (int limit : {0, 32}) {
                SCOPED_TRACE(::testing::Message() << "PCA=" << pca << ", cache=" << cache << ", FP32 limit=" << limit);
                build.neighbor_pool_size_limit_bytes = cache ? 1 << 20 : 0;
                search.search_L = limit == 0 ? rows : 24;
                search.fp32_refine_max = limit;
                solution.build(dim, base, build, search, {pca, pca ? 64 : 0});
                // Top K above 32 must expand the FP32 shortlist instead of truncating the output.
                for (int topk : {5, 40}) {
                    solution.search(queries, ids, topk);
                    const auto &distances = solution.distance_buffer();
                    ASSERT_EQ(ids.size(), 2 * topk);
                    ASSERT_EQ(distances.size(), ids.size());
                    for (int q = 0; q < 2; ++q) {
                        EXPECT_EQ(ids[q * topk], 17 + q);
                        std::vector<int> seen;
                        for (int k = 0; k < topk; ++k) {
                            const int id = ids[q * topk + k];
                            ASSERT_GE(id, 0);
                            ASSERT_LT(id, rows);
                            EXPECT_EQ(std::count(seen.begin(), seen.end(), id), 0);
                            seen.push_back(id);
                            const double expected = scalar_l2(queries.data() + q * dim, base.data() + id * dim, dim);
                            EXPECT_NEAR(distances[q * topk + k], expected, 1e-5 * expected + 1e-5);
                            if (k > 0)
                                EXPECT_LE(distances[q * topk + k - 1], distances[q * topk + k]);
                        }
                    }
                }
                solution.reset();
            }
        }
    }
}

TEST(RecallTest, ImprovesWithSearchBudgetAndMatchesWithCache) {
    constexpr int dim = 65;
    constexpr int rows = 768;
    constexpr int query_count = 128;
    constexpr int topk = 10;
    std::mt19937 rng(42);
    auto make_vectors = [&](int count) {
        std::vector<float> vectors(count * dim);
        for (int i = 0; i < count; ++i) {
            for (int k = 0; k < dim; ++k) {
                const int sample = static_cast<int>(rng() % 4096) - 2048;
                // Give the first 17 dimensions most of the signal.
                vectors[i * dim + k] = sample * (k < 17 ? 1.0f / 2048 : 1.0f / 16384);
            }
        }
        return vectors;
    };
    const auto base = make_vectors(rows);
    const auto queries = make_vectors(query_count);
    std::array<std::array<int, topk>, query_count> truth{};
    for (int q = 0; q < query_count; ++q) {
        std::vector<std::pair<double, int>> exact;
        exact.reserve(rows);
        for (int i = 0; i < rows; ++i)
            exact.emplace_back(scalar_l2(base.data() + i * dim, queries.data() + q * dim, dim), i);
        std::partial_sort(exact.begin(), exact.begin() + topk, exact.end());
        for (int k = 0; k < topk; ++k)
            truth[q][k] = exact[k].second;
    }

    rnndescent::RNNDescent::BuildConfig build;
    build.T1 = 2;
    build.T2 = 4;
    build.S = 24;
    build.R = 48;
    build.K0 = 16;
    // The same graph is built for both cache settings.
    build.num_threads = 1;

    auto run = [&](int entry_points, int search_l, int refine, bool cache, std::vector<int> &ids, double &recall) {
        SCOPED_TRACE(::testing::Message() << "search_L=" << search_l << ", cache=" << cache);
        rnndescent::RNNDescent::SearchConfig search;
        search.num_threads = 2;
        search.beam_size = 2;
        search.num_initialize = entry_points;
        search.search_L = search_l;
        search.refine_max = refine;
        build.neighbor_pool_size_limit_bytes = cache ? 1 << 20 : 0;

        Solution solution;
        solution.build(dim, base, build, search);
        solution.search(queries, ids, topk);
        const auto &distances = solution.distance_buffer();
        ASSERT_EQ(ids.size(), query_count * topk);
        ASSERT_EQ(distances.size(), ids.size());
        int hits = 0;
        for (int q = 0; q < query_count; ++q) {
            const auto first = ids.begin() + q * topk;
            for (int k = 0; k < topk; ++k) {
                const int id = first[k];
                const float distance = distances[q * topk + k];
                SCOPED_TRACE(::testing::Message() << "query=" << q << ", rank=" << k);
                ASSERT_GE(id, 0);
                ASSERT_LT(id, rows);
                EXPECT_TRUE(std::find(first, first + k, id) == first + k) << "duplicate ID " << id;
                if (k > 0)
                    EXPECT_LE(distances[q * topk + k - 1], distance);
                const double exact = scalar_l2(base.data() + id * dim, queries.data() + q * dim, dim);
                EXPECT_NEAR(distance, exact, 1e-5 * exact + 1e-6);
                hits += std::find(truth[q].begin(), truth[q].end(), id) != truth[q].end();
            }
        }
        recall = static_cast<double>(hits) / (query_count * topk);
    };

    std::vector<int> low_ids, cached_ids, high_ids;
    double low = 0, cached = 0, high = 0;
    ASSERT_NO_FATAL_FAILURE(run(16, 12, 10, false, low_ids, low));
    ASSERT_NO_FATAL_FAILURE(run(16, 12, 10, true, cached_ids, cached));
    ASSERT_NO_FATAL_FAILURE(run(96, 64, 48, false, high_ids, high));
    RecordProperty("recall_at_10_low", std::to_string(low));
    RecordProperty("recall_at_10_cached", std::to_string(cached));
    RecordProperty("recall_at_10_high", std::to_string(high));
    EXPECT_GE(low, 0.60);
    EXPECT_LE(low, 0.93) << "low-budget search should stay below saturation";
    EXPECT_EQ(low_ids, cached_ids);
    EXPECT_GE(high, 0.95);
    EXPECT_GE(high - low, 0.08);
}

} // namespace
} // namespace tests
