#pragma once
#include <cstddef>
#include <cstdint>
#include <omp.h>
#include <stdexcept>

#include "utils.h"

namespace rnndescent {

struct QuantizedQuery {
    const void *code;
    int squared_norm;
};

struct MyDistanceComputer {

    virtual float operator()(int idq, int i) = 0;

    virtual float symmetric_dis(int i, int j) = 0;

    virtual void set_query(const float *x, int n) = 0; // 一次需要set多个query

    // Score an adjacency list padded to groups of four, in ID order.
    virtual void score_neighbors(int query_id, const int *ids, int count, float *scores) {
        for (int i = 0; i < count; ++i)
            scores[i] = (*this)(query_id, ids[i]);
    }

    // Score a contiguous range of candidate IDs in place.
    virtual void score_candidates(int query_id, SingleNeighbor *candidates, size_t count) {
        for (size_t i = 0; i < count; ++i)
            candidates[i].distance = (*this)(query_id, candidates[i].id);
    }

    virtual int row_count() const {
        throw std::runtime_error("row_count is not implemented for this distance computer");
    }

    virtual int dimension() const {
        throw std::runtime_error("dimension is not implemented for this distance computer");
    }

    // Number of bytes in a quantized row, including zero padding for SIMD loads.
    virtual uint32_t code_stride() const {
        throw std::runtime_error("code_stride is not implemented for this distance computer");
    }

    virtual QuantizedQuery get_quantized_query(int) const {
        throw std::runtime_error("get_quantized_query is not implemented for this distance computer");
    }

    virtual void pack_neighbor_cache(const int *, int, void *, int *, uint8_t *) {
        throw std::runtime_error("neighbor packing is not implemented for this distance computer");
    }

    virtual void compute_cached_distances(int, int, const void *, const int *, float *) const {
        throw std::runtime_error("cached distances are not implemented for this distance computer");
    }

    // Copy the logical code bytes by default, or the full stride for the neighbor cache.
    virtual void copy_index(int, void *, int &, bool = false) {
        throw std::runtime_error("copy_index is not implemented for this distance computer");
    }

    virtual ~MyDistanceComputer() = default;

  protected:
    static bool parallel_query_preparation(int count, std::size_t dimension) {
        if (count <= 16)
            return false;
        constexpr int queries_per_worker = 4;
        constexpr std::size_t coordinates_per_worker = 64 * 1024;
        const int workers = omp_get_max_threads();
        const auto coordinates = static_cast<std::size_t>(count) * dimension;
        // Each worker needs enough rows and enough coordinate work to amortize entering the team.
        return workers > 1 && count / workers >= queries_per_worker &&
               coordinates >= static_cast<std::size_t>(workers) * coordinates_per_worker;
    }
};
} // namespace rnndescent
