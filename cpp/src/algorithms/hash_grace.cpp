// ==========================================================================
// Grace Hash Join (C++ port of grace_hash_join)
// ==========================================================================
// Python version: hash both DataFrames into P groups with pandas groupby, then
// simple-hash-join each matching group pair and concat the pieces.
//
// C++ version:
//   - Partition Phase: one histogram + scatter pass per side puts row ids into
//     P contiguous ranges (partition = hash(key) mod P, any P >= 1).
//   - Join Phase: for each partition pair with rows on both sides, build a
//     GroupedHashTable on the smaller side and probe with the other.
//   - The partition hash and the in-partition table hash use DIFFERENT seeds,
//     otherwise every key in partition p would land in the same table slots.
//   - Optional recursion: a build partition above max_partition_rows is split
//     again with a new seed (depth-limited; all-equal keys are detected and
//     joined in memory).
//   - Row ids are global, so there is no per-partition column renaming (this
//     removes the Python version's suffix inconsistency).
//
// Cost: O(|R| + |S|) partitioning + O(|R| + |S| + |output|) joining.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "fj/algorithms/hash_join_common.hpp"
#include "fj/algorithms/partition.hpp"
#include "fj/output.hpp"
#include "fj/registry.hpp"
#include "fj/timer.hpp"

namespace fj {
namespace {

constexpr std::uint64_t GRACE_PARTITION_SEED = 0x2545f4914f6cdd1dULL;
constexpr std::uint64_t GRACE_TABLE_SEED = 0x9e3779b97f4a7c15ULL;

JoinResult grace_hash_join(const JoinInput& input, Diagnostics& diagnostics) {
    const Relation& left = input.relations[0];
    const Relation& right = input.relations[1];
    JoinSide left_side = make_side(left, input.left_keys);
    JoinSide right_side = make_side(right, input.right_keys);

    std::int64_t num_partitions = input.params.get_int("num_partitions", 8);
    if (num_partitions < 1) {
        throw InvalidArgument("num_partitions must be >= 1");
    }

    PartitionJoinOptions opt;
    opt.table_hasher = make_hasher(input.params, GRACE_TABLE_SEED);
    opt.partition_seed = GRACE_PARTITION_SEED;
    opt.initial_capacity = input.params.get_int("initial_capacity", 0);
    opt.build_choice = input.params.get_int("build_side", 0);
    opt.max_build_rows = input.params.get_int("max_partition_rows", 0);
    opt.fanout = input.params.get_int("recursion_fanout", 8);
    opt.max_depth = input.params.get_int("max_depth", 4);
    if (opt.build_choice < 0 || opt.build_choice > 2) {
        throw InvalidArgument("build_side must be 0 (auto), 1 (left) or 2 (right)");
    }

    PairSink sink(input.mode, input.output_budget);
    PhaseTimer timer(diagnostics);
    HashTableStats table_stats;
    PartitionJoinStats join_stats;

    // --- Partition Phase ---
    timer.start("partition");
    KeyHasher partition_hasher;
    partition_hasher.seed = GRACE_PARTITION_SEED;
    std::uint64_t P = static_cast<std::uint64_t>(num_partitions);
    Partitions lp = partition_rows(left_side, num_partitions, HashPartitioner{&left_side, partition_hasher, P});
    Partitions rp = partition_rows(right_side, num_partitions, HashPartitioner{&right_side, partition_hasher, P});
    timer.stop("partition");

    // --- Join Phase (partition pairs; empty partitions are skipped) ---
    timer.start("join");
    std::int64_t used = 0;
    std::int64_t max_left = 0;
    std::int64_t max_right = 0;
    for (std::int64_t p = 0; p < num_partitions; ++p) {
        max_left = std::max(max_left, lp.size(p));
        max_right = std::max(max_right, rp.size(p));
        if (lp.size(p) == 0 || rp.size(p) == 0) {
            continue;
        }
        ++used;
        join_partition_pair(subset(left_side, lp.begin(p), lp.size(p)), subset(right_side, rp.begin(p), rp.size(p)),
                            opt, 0, sink, table_stats, join_stats);
    }
    timer.stop("join");

    // --- Diagnostics (partition skew telemetry, as in the Python version) ---
    diagnostics.set_counter("num_partitions", num_partitions);
    diagnostics.set_counter("partitions_used", used);
    diagnostics.set_counter("max_partition_left", max_left);
    diagnostics.set_counter("max_partition_right", max_right);
    diagnostics.set_counter("max_partition", std::max(max_left, max_right));
    record_partition_stats(diagnostics, join_stats);
    record_table_stats(diagnostics, table_stats);
    return sink.finish();
}

std::vector<ParamSpec> grace_params() {
    std::vector<ParamSpec> specs = {{"num_partitions", 8, "number of hash partitions P (any P >= 1)"}};
    for (const auto& s : hash_param_specs()) specs.push_back(s);
    for (const auto& s : recursion_param_specs()) specs.push_back(s);
    return specs;
}

const AlgorithmRegistrar register_grace_hash({
    "grace_hash",
    AlgorithmKind::binary,
    "Grace hash join: hash-partition both sides into P parts, then join each partition pair in memory",
    {OutputMode::count, OutputMode::materialise},
    grace_params(),
    &grace_hash_join,
});

} // namespace
} // namespace fj
