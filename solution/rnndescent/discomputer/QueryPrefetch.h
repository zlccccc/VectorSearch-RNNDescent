#pragma once

#include "utils.h"

namespace rnndescent::detail {

template <class Neighborhood>
inline void prefetch_beam_headers(const Neighborhood *neighborhoods, const SingleNeighbor *candidates,
                                  int first, int end, int beam_size) {
    for (int position = first, prefetched = 0; position < end && prefetched < beam_size; ++position) {
        // Expanded candidates have the sign bit set.
        const int id = candidates[position].id;
        if (id >= 0) {
            neighborhoods[id].prefetch_header();
            ++prefetched;
        }
    }
}

template <class RowAddress>
inline void prefetch_candidate_rows(const SingleNeighbor *group, RowAddress row_address) {
    for (int lane = 0; lane < 4; ++lane)
        __builtin_prefetch(row_address(group[lane].id), 0, 2);
}

} // namespace rnndescent::detail
