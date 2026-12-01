#pragma once

#include "BenchmarkTypes.h"
#include "../solution/rnndescent/common/Logger.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace benchmark {

using std::cout;
using std::endl;
using std::max;
using std::min;
using std::pair;
using std::priority_queue;
using std::unordered_set;
using std::vector;

inline float calc_l2_sqr(const float *lhs, int lhs_idx, const vector<float> &rhs, int rhs_idx, int dim) {
    float res = 0.0f;
    const size_t lhs_offset = 1ULL * lhs_idx * dim;
    const size_t rhs_offset = 1ULL * rhs_idx * dim;
    for (int i = 0; i < dim; i++) {
        const float diff = lhs[lhs_offset + i] - rhs[rhs_offset + i];
        res += diff * diff;
    }
    return res;
}

inline void randvector(std::mt19937 &rng, vector<float> &data, int row_idx, int dim) {
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float sum = 0.0f;
    const size_t offset = 1ULL * row_idx * dim;
    for (int i = 0; i < dim; i++) {
        data[offset + i] = dist(rng);
        sum += data[offset + i] * data[offset + i];
    }
    sum = std::sqrt(sum);
    for (int i = 0; i < dim; i++) {
        data[offset + i] /= sum;
    }
}

inline vector<pair<float, int>> exact_topk(const float *dataset, const vector<float> &query, int query_idx, int data_size, int dim, int topk) {
    priority_queue<pair<float, int>> heap;
    for (int i = 0; i < data_size; i++) {
        const float dist = calc_l2_sqr(dataset, i, query, query_idx, dim);
        if ((int)heap.size() < topk) {
            heap.push({dist, i});
        } else if (dist < heap.top().first || (dist == heap.top().first && i < heap.top().second)) {
            heap.pop();
            heap.push({dist, i});
        }
    }

    vector<pair<float, int>> result(heap.size());
    for (auto it = result.rbegin(); it != result.rend(); ++it) {
        *it = heap.top();
        heap.pop();
    }
    return result;
}

inline void print_sample_results(const float *dataset, const vector<float> &query, const vector<int> &result,
                                 const vector<float> &solution_distances, int dim, int topk, int output_iter) {
    const int query_count = (int)query.size() / dim;
    for (int i = 0; i < min(output_iter, query_count); i++) {
        for (int k = 0; k < topk; k++)
            cout << result[i * topk + k] << " ";
        rnndescent::Logger::line(" <- result id");
        for (int k = 0; k < topk; k++)
            cout << solution_distances[i * topk + k] << " ";
        rnndescent::Logger::line(" <- solution distance");
        for (int k = 0; k < topk; k++) {
            const float real = calc_l2_sqr(dataset, result[i * topk + k], query, i, dim);
            cout << real << " ";
        }
        rnndescent::Logger::line(" <- real distance");
    }
}

namespace detail {

template <class ReferenceRow>
AccuracyStats evaluate_accuracy(const float *dataset, const vector<float> &query, const vector<int> &result,
                                const vector<float> &solution_distances, int dim, int topk, int checked_queries, int recall_k,
                                const char *check_label, const char *gap_label, ReferenceRow reference_row) {
    if (checked_queries <= 0 || recall_k <= 0)
        return {};

    AccuracyStats stats;
    stats.checked_queries = checked_queries;
    stats.recall_k = recall_k;
    stats.top1_gap_label = gap_label;
    unordered_set<int> gt_ids;
    gt_ids.reserve(static_cast<size_t>(recall_k) * 2);
    for (int qi = 0; qi < checked_queries; ++qi) {
        gt_ids.clear();
        const auto [top1_distance, top1_id] = reference_row(qi, gt_ids);
        const auto offset = static_cast<size_t>(qi) * topk;
        for (int k = 0; k < topk; ++k) {
            const int id = result[offset + k];
            if (k < recall_k)
                stats.recallk += gt_ids.count(id);
            const float real = calc_l2_sqr(dataset, id, query, qi, dim);
            const double err = std::fabs(real - solution_distances[offset + k]);
            stats.max_distance_error = max(stats.max_distance_error, err);
            stats.avg_distance_error += err;
        }
        stats.recall1 += result[offset] == top1_id;
        stats.avg_top1_gap += solution_distances[offset] - top1_distance;
    }

    stats.recall1 /= checked_queries;
    stats.recallk /= static_cast<double>(checked_queries) * recall_k;
    stats.avg_distance_error /= static_cast<double>(checked_queries) * topk;
    stats.avg_top1_gap /= checked_queries;
    cout << check_label << " queries: " << stats.checked_queries << endl;
    cout << "recall@1: " << stats.recall1 << endl;
    if (recall_k > 1)
        cout << "recall@" << recall_k << ": " << stats.recallk << endl;
    cout << "avg returned distance abs error: " << stats.avg_distance_error << endl;
    cout << "max returned distance abs error: " << stats.max_distance_error << endl;
    cout << "avg top1 distance gap vs " << gap_label << ": " << stats.avg_top1_gap << endl;
    return stats;
}

} // namespace detail

inline AccuracyStats evaluate_accuracy_exact(const float *dataset, const vector<float> &query, const vector<int> &result,
                                             const vector<float> &solution_distances, int data_size, int dim, int topk, int checked_queries) {
    const int query_count = static_cast<int>(query.size() / dim);
    return detail::evaluate_accuracy(dataset, query, result, solution_distances, dim, topk, min(query_count, checked_queries),
                                     topk, "exact-check", "exact", [&](int qi, unordered_set<int> &ids) {
        const auto neighbors = exact_topk(dataset, query, qi, data_size, dim, topk);
        for (const auto &neighbor : neighbors)
            ids.insert(neighbor.second);
        return neighbors.front();
    });
}

inline AccuracyStats evaluate_accuracy_with_gt(const float *dataset, const vector<float> &query, const GroundTruth &gt,
                                               const vector<int> &result, const vector<float> &solution_distances,
                                               int data_size, int dim, int topk) {
    const int checked_queries = min(static_cast<int>(query.size() / dim), gt.rows);
    const int recall_k = min(topk, gt.width);
    return detail::evaluate_accuracy(dataset, query, result, solution_distances, dim, topk, checked_queries, recall_k,
                                     "gt-check", "gt top1", [&](int qi, unordered_set<int> &ids) {
        const auto *row = gt.ids.data() + static_cast<size_t>(qi) * gt.width;
        for (int k = 0; k < recall_k; ++k) {
            const int id = row[k];
            if (id < 0 || id >= data_size)
                throw std::runtime_error("ground truth ID is outside the base row range");
            ids.insert(id);
        }
        return pair{calc_l2_sqr(dataset, row[0], query, qi, dim), row[0]};
    });
}

} // namespace benchmark
