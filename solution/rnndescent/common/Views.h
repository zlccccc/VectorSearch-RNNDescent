#pragma once

#include "Assertions.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace rnndescent {

struct FloatMatrixView {
  public:
    FloatMatrixView(const float *data, int rows, int dim) : data_(data), rows(rows), dim(dim) {}

    static FloatMatrixView from_vector(const std::vector<float> &data, int dim) {
        RNNDESCENT_ASSERT_MSG(dim > 0, "matrix view requires positive dimension");
        RNNDESCENT_ASSERT_MSG(data.size() % dim == 0, "matrix view vector size must be divisible by dimension");
        return FloatMatrixView(data.data(), static_cast<int>(data.size() / dim), dim);
    }

    void validate(const char *name) const {
        (void)name;
        RNNDESCENT_ASSERT_MSG(data_ != nullptr, "matrix view data pointer is null");
        RNNDESCENT_ASSERT_MSG(rows > 0, "matrix view requires positive row count");
        RNNDESCENT_ASSERT_MSG(dim > 0, "matrix view requires positive dimension");
    }

    const float *data_ptr() const { return data_; }
    int row_count() const { return rows; }
    int dimension() const { return dim; }

    const float *row_ptr(int row) const { return data_ + static_cast<size_t>(row) * dim; }

  private:
    const float *data_;
    int rows;
    int dim;
};

struct MutableFloatMatrixView {
  public:
    MutableFloatMatrixView(float *data, int rows, int dim) : data_(data), rows(rows), dim(dim) {}

    static MutableFloatMatrixView from_vector(std::vector<float> &data, int dim) {
        RNNDESCENT_ASSERT_MSG(dim > 0, "mutable matrix view requires positive dimension");
        RNNDESCENT_ASSERT_MSG(data.size() % dim == 0, "mutable matrix view vector size must be divisible by dimension");
        return MutableFloatMatrixView(data.data(), static_cast<int>(data.size() / dim), dim);
    }

    void validate(const char *name) const {
        (void)name;
        RNNDESCENT_ASSERT_MSG(data_ != nullptr, "mutable matrix view data pointer is null");
        RNNDESCENT_ASSERT_MSG(rows > 0, "mutable matrix view requires positive row count");
        RNNDESCENT_ASSERT_MSG(dim > 0, "mutable matrix view requires positive dimension");
    }

    float *data_ptr() const { return data_; }
    int row_count() const { return rows; }
    int dimension() const { return dim; }

    float *row_ptr(int row) const { return data_ + static_cast<size_t>(row) * dim; }

  private:
    float *data_;
    int rows;
    int dim;
};

struct SearchResultView {
  public:
    SearchResultView(int *indices, float *distances, int topk) : indices_(indices), distances_(distances), topk_(topk) {}

    static SearchResultView from_vectors(std::vector<int> &indices, std::vector<float> &distances, int topk) {
        RNNDESCENT_ASSERT_MSG(topk > 0, "search topk must be positive");
        RNNDESCENT_ASSERT_MSG(indices.size() == distances.size(), "search result vector sizes must match");
        SearchResultView result(indices.data(), distances.data(), topk);
        const auto max_rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
        result.row_capacity_ = static_cast<int>(std::min(indices.size() / topk, max_rows));
        return result;
    }

    void validate() const {
        RNNDESCENT_ASSERT_MSG(indices_ != nullptr, "search result indices buffer is null");
        RNNDESCENT_ASSERT_MSG(distances_ != nullptr, "search result distance buffer is null");
        RNNDESCENT_ASSERT_MSG(topk_ > 0, "search topk must be positive");
    }

    void validate_capacity(int query_count) const {
        RNNDESCENT_ASSERT_MSG(row_capacity_ < 0 || query_count <= row_capacity_,
                             "search result buffers are too small for the query batch");
    }

    int *indices_ptr() const { return indices_; }
    float *distances_ptr() const { return distances_; }
    int topk() const { return topk_; }

    void pad_after(std::size_t count) const {
        std::fill(indices_ + count, indices_ + topk_, -1);
        std::fill(distances_ + count, distances_ + topk_, std::numeric_limits<float>::infinity());
    }

    SearchResultView slice(int queryid) const {
        validate();
        RNNDESCENT_ASSERT_MSG(queryid >= 0 && (row_capacity_ < 0 || queryid < row_capacity_),
                             "search result row is out of range");
        const auto offset = static_cast<size_t>(queryid) * topk_;
        SearchResultView result(indices_ + offset, distances_ + offset, topk_);
        if (row_capacity_ >= 0)
            result.row_capacity_ = row_capacity_ - queryid;
        return result;
    }

  private:
    int *indices_;
    float *distances_;
    int topk_;
    int row_capacity_ = -1; // The pointer constructor has no buffer size.
};

} // namespace rnndescent
