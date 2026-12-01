#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "fj/algorithms/hash_join_common.hpp"
#include "fj/errors.hpp"
#include "fj/hash.hpp"

namespace fj {

// ==========================================================================
// 1. Partitioning by Histogram + Scatter
// ==========================================================================
// Shared by Grace, hybrid and radix. Two passes over the rows:
//   (1) histogram: how many rows go to each partition
//   (2) prefix sums give each partition a contiguous range; rows are scattered
//       into it (input order kept inside a partition)
// The result holds ROW IDS only; key columns are never copied.
// Empty partitions are simply ranges of length 0.

struct Partitions {
    std::vector<std::int64_t> rows;    // row ids, grouped by partition
    std::vector<std::int64_t> start;   // partition p = rows[start[p] .. start[p+1])

    std::int64_t size(std::int64_t p) const { return start[static_cast<std::size_t>(p) + 1] - start[static_cast<std::size_t>(p)]; }
    const std::int64_t* begin(std::int64_t p) const { return rows.data() + start[static_cast<std::size_t>(p)]; }
};

template <typename PartitionOf>
Partitions partition_rows(const JoinSide& side, std::int64_t num_partitions, PartitionOf partition_of) {
    Partitions out;
    out.start.assign(static_cast<std::size_t>(num_partitions) + 1, 0);

    // --- Histogram ---
    std::vector<std::int64_t> part_of_row(static_cast<std::size_t>(side.num_rows));
    for (std::int64_t i = 0; i < side.num_rows; ++i) {
        std::int64_t p = partition_of(side.row(i));
        part_of_row[static_cast<std::size_t>(i)] = p;
        ++out.start[static_cast<std::size_t>(p) + 1];
    }

    // --- Prefix sums ---
    for (std::int64_t p = 0; p < num_partitions; ++p) {
        out.start[static_cast<std::size_t>(p) + 1] += out.start[static_cast<std::size_t>(p)];
    }

    // --- Scatter ---
    out.rows.resize(static_cast<std::size_t>(side.num_rows));
    std::vector<std::int64_t> cursor(out.start.begin(), out.start.end() - 1);
    for (std::int64_t i = 0; i < side.num_rows; ++i) {
        std::int64_t p = part_of_row[static_cast<std::size_t>(i)];
        out.rows[static_cast<std::size_t>(cursor[static_cast<std::size_t>(p)]++)] = side.row(i);
    }
    return out;
}

// Hash partition id in [0, P), any P >= 1 (not only powers of two).
struct HashPartitioner {
    const JoinSide* side;
    KeyHasher hasher;
    std::uint64_t num_partitions;

    std::int64_t operator()(std::int64_t row) const {
        std::uint64_t h = side->num_keys == 2 ? hasher(side->key_cols[0][row], side->key_cols[1][row])
                                              : hasher(side->key_cols[0][row]);
        return static_cast<std::int64_t>(h % num_partitions);
    }
};

inline JoinSide subset(const JoinSide& side, const std::int64_t* rows, std::int64_t num_rows) {
    JoinSide out = side;
    out.rows = rows;
    out.num_rows = num_rows;
    return out;
}

// ==========================================================================
// 2. Joining One Partition Pair (with recursive re-partitioning)
// ==========================================================================
// If the build side of a partition is still larger than max_build_rows, it is
// split again with a NEW hash seed (depth-dependent), up to max_depth levels.
// A partition whose keys are all equal can never be split; it is detected
// (the split leaves one child with every row) and joined in memory as is.

struct PartitionJoinStats {
    std::int64_t partitions_joined = 0;
    std::int64_t repartitions = 0;
    std::int64_t unsplittable = 0;
    std::int64_t max_depth_reached = 0;
};

struct PartitionJoinOptions {
    KeyHasher table_hasher;
    std::uint64_t partition_seed = 0;
    std::int64_t initial_capacity = 0;
    std::int64_t build_choice = 0;      // 0 auto (smaller, tie -> left), 1 left, 2 right
    std::int64_t max_build_rows = 0;    // 0 = never re-partition
    std::int64_t fanout = 8;            // partitions per recursive split
    std::int64_t max_depth = 4;
};

inline void join_partition_pair(const JoinSide& left, const JoinSide& right, const PartitionJoinOptions& opt,
                                int depth, PairSink& sink, HashTableStats& table_stats, PartitionJoinStats& stats) {
    if (left.num_rows == 0 || right.num_rows == 0) {
        return;
    }
    bool build_is_left = opt.build_choice == 1 ? true
                       : opt.build_choice == 2 ? false
                       : left.num_rows <= right.num_rows;
    const JoinSide& build = build_is_left ? left : right;
    const JoinSide& probe = build_is_left ? right : left;

    // --- Recursive split when the build side is still too big ---
    if (opt.max_build_rows > 0 && build.num_rows > opt.max_build_rows && depth < opt.max_depth) {
        KeyHasher split_hasher;
        split_hasher.seed = fmix64(opt.partition_seed + 0x51ed270b27d3a1c5ULL * static_cast<std::uint64_t>(depth + 1));
        std::uint64_t fanout = static_cast<std::uint64_t>(std::max<std::int64_t>(2, opt.fanout));
        Partitions lp = partition_rows(left, static_cast<std::int64_t>(fanout), HashPartitioner{&left, split_hasher, fanout});
        Partitions rp = partition_rows(right, static_cast<std::int64_t>(fanout), HashPartitioner{&right, split_hasher, fanout});
        const Partitions& bp = build_is_left ? lp : rp;

        // --- Unsplittable (every build key equal): fall through to an in-memory join ---
        bool split_helped = true;
        for (std::int64_t p = 0; p < static_cast<std::int64_t>(fanout); ++p) {
            if (bp.size(p) == build.num_rows) {
                split_helped = false;
            }
        }
        if (split_helped) {
            ++stats.repartitions;
            stats.max_depth_reached = std::max<std::int64_t>(stats.max_depth_reached, depth + 1);
            for (std::int64_t p = 0; p < static_cast<std::int64_t>(fanout); ++p) {
                join_partition_pair(subset(left, lp.begin(p), lp.size(p)), subset(right, rp.begin(p), rp.size(p)),
                                    opt, depth + 1, sink, table_stats, stats);
            }
            return;
        }
        ++stats.unsplittable;
    }

    // --- In-memory join of this partition pair ---
    ++stats.partitions_joined;
    GroupedHashTable table;
    table.build(build.key_cols, build.num_keys, build.rows, build.num_rows, opt.table_hasher, opt.initial_capacity,
                table_stats, build.ids);
    probe_table(table, probe, build_is_left, sink, table_stats);
}

inline std::vector<ParamSpec> recursion_param_specs() {
    return {
        {"max_partition_rows", 0, "re-partition a build partition above this many rows (0 = off)"},
        {"recursion_fanout", 8, "partitions per recursive split"},
        {"max_depth", 4, "recursion depth limit"},
    };
}

inline void record_partition_stats(Diagnostics& diagnostics, const PartitionJoinStats& stats) {
    diagnostics.set_counter("partitions_joined", stats.partitions_joined);
    diagnostics.set_counter("repartitions", stats.repartitions);
    diagnostics.set_counter("unsplittable_partitions", stats.unsplittable);
    diagnostics.set_counter("max_recursion_depth", stats.max_depth_reached);
}

} // namespace fj
