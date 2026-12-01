// ==========================================================================
// Simple Hash Join (C++ port of simple_hash_join)
// ==========================================================================
// Python version: build a dict {key: [rows]} on the smaller DataFrame, then
// probe it row by row with the other one.
//
// C++ version, same idea, different layout:
//   - Build: GroupedHashTable on the build side's key column(s). Each distinct
//     key maps to a contiguous block of build row ids (no per-key lists).
//   - Probe: one lookup per probe row; a hit emits the whole block at once, so
//     count mode multiplies block sizes instead of looping over duplicates.
//   - Output: row-id pairs through PairSink; Python gathers payloads afterwards.
//
// Cost: O(|build| + |probe| + |output|) expected; memory O(|build|).

#include <cstdint>

#include "fj/algorithms/hash_join_common.hpp"
#include "fj/output.hpp"
#include "fj/registry.hpp"
#include "fj/timer.hpp"

namespace fj {
namespace {

JoinResult simple_hash_join(const JoinInput& input, Diagnostics& diagnostics) {
    const Relation& left = input.relations[0];
    const Relation& right = input.relations[1];

    JoinSide left_side = make_side(left, input.left_keys);
    JoinSide right_side = make_side(right, input.right_keys);

    // --- Build Side Choice (smaller side; tie -> left) ---
    bool build_is_left = build_left(input.params, left.num_rows, right.num_rows);
    const JoinSide& build = build_is_left ? left_side : right_side;
    const JoinSide& probe = build_is_left ? right_side : left_side;

    KeyHasher hasher = make_hasher(input.params, 0x9e3779b97f4a7c15ULL);
    std::int64_t initial_capacity = input.params.get_int("initial_capacity", 0);

    PairSink sink(input.mode, input.output_budget);
    PhaseTimer timer(diagnostics);
    HashTableStats stats;
    GroupedHashTable table;

    // --- SAFETY GUARD FOR EMPTY INPUTS ---
    if (build.num_rows > 0 && probe.num_rows > 0) {
        // --- Build Phase ---
        timer.start("build");
        table.build(build.key_cols, build.num_keys, build.rows, build.num_rows, hasher, initial_capacity, stats,
                    build.ids);
        timer.stop("build");

        // --- Probe Phase (matches go straight into the sink) ---
        timer.start("probe");
        probe_table(table, probe, build_is_left, sink, stats);
        timer.stop("probe");
    }

    diagnostics.set_counter("build_side", build_is_left ? 0 : 1);
    diagnostics.set_counter("build_table_size", build.num_rows);
    diagnostics.set_counter("probe_table_size", probe.num_rows);
    diagnostics.set_counter("distinct_build_keys", table.num_groups());
    diagnostics.set_counter("table_capacity", table.capacity());
    diagnostics.set_counter("max_key_group", table.max_group());
    record_table_stats(diagnostics, stats);
    return sink.finish();
}

const AlgorithmRegistrar register_simple_hash({
    "simple_hash",
    AlgorithmKind::binary,
    "In-memory hash join: build a grouped hash table on one side, probe with the other",
    {OutputMode::count, OutputMode::materialise},
    hash_param_specs(),
    &simple_hash_join,
});

} // namespace
} // namespace fj
