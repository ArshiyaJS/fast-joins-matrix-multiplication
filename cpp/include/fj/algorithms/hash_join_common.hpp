#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "fj/hash_table.hpp"
#include "fj/output.hpp"
#include "fj/registry.hpp"

namespace fj {

// ==========================================================================
// Shared Pieces of Every Hash Join (simple, Grace, hybrid, radix)
// ==========================================================================

// One side of a binary join: its key columns and (optionally) a subset of rows.
struct JoinSide {
    const std::int64_t* key_cols[2] = {nullptr, nullptr};
    int num_keys = 1;
    const std::int64_t* rows = nullptr;   // nullptr -> every row 0..num_rows-1
    std::int64_t num_rows = 0;
    const std::int64_t* ids = nullptr;    // emitted id of row r is ids[r] (nullptr -> r)

    std::int64_t row(std::int64_t i) const { return rows ? rows[i] : i; }
    std::int64_t id(std::int64_t r) const { return ids ? ids[r] : r; }
};

inline JoinSide make_side(const Relation& rel, const std::vector<std::string>& keys) {
    JoinSide side;
    side.num_keys = static_cast<int>(keys.size());
    for (int k = 0; k < side.num_keys; ++k) {
        side.key_cols[k] = rel.column(keys[k]);
    }
    side.num_rows = rel.num_rows;
    return side;
}

// --- Common hash parameters (every hash join exposes these) ---
inline std::vector<ParamSpec> hash_param_specs() {
    return {
        {"build_side", 0, "0 = smaller side (tie -> left), 1 = left, 2 = right"},
        {"initial_capacity", 0, "starting slot count (0 = 2 x build rows); tiny values force rehashing"},
        {"hash_seed", 0, "seed for the table hash (0 = default)"},
        {"bad_hash", 0, "test only: 1 = identity hash, to force collisions"},
    };
}

inline KeyHasher make_hasher(const Params& params, std::uint64_t default_seed) {
    KeyHasher hasher;
    std::int64_t seed = params.get_int("hash_seed", 0);
    hasher.seed = seed != 0 ? static_cast<std::uint64_t>(seed) : default_seed;
    hasher.identity = params.get_int("bad_hash", 0) != 0;
    return hasher;
}

// Decides which side is built: 0 = auto (smaller side, ties go to the LEFT), 1 = left, 2 = right.
inline bool build_left(const Params& params, std::int64_t left_rows, std::int64_t right_rows) {
    std::int64_t choice = params.get_int("build_side", 0);
    if (choice == 1) return true;
    if (choice == 2) return false;
    if (choice != 0) throw InvalidArgument("build_side must be 0 (auto), 1 (left) or 2 (right)");
    return left_rows <= right_rows;
}

// ==========================================================================
// Probe a built table with every probe row, emitting matches into the sink
// ==========================================================================
// The sink always receives (left_row, right_row), whichever side was built.
inline void probe_table(const GroupedHashTable& table, const JoinSide& probe, bool build_is_left,
                        PairSink& sink, HashTableStats& stats) {
    for (std::int64_t i = 0; i < probe.num_rows; ++i) {
        std::int64_t row = probe.row(i);
        std::int64_t k0 = probe.key_cols[0][row];
        std::int64_t k1 = probe.num_keys == 2 ? probe.key_cols[1][row] : 0;
        std::int64_t g = table.find(k0, k1, stats);
        if (g < 0) {
            continue;
        }
        const std::int64_t* block = table.group_rows(g);
        std::size_t count = static_cast<std::size_t>(table.group_count(g));
        std::int64_t probe_id = probe.id(row);
        if (build_is_left) {
            sink.emit_cross(block, count, &probe_id, 1);
        } else {
            sink.emit_cross(&probe_id, 1, block, count);
        }
    }
}

// --- Counters every hash join reports ---
inline void record_table_stats(Diagnostics& diagnostics, const HashTableStats& stats) {
    diagnostics.add_counter("probes", stats.probes);
    diagnostics.add_counter("collisions", stats.collisions);
    diagnostics.add_counter("rehashes", stats.rehashes);
}

} // namespace fj
