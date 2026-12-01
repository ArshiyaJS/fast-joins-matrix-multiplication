// ==========================================================================
// Hybrid Hash Join with Simulated Spill (C++ port of hybrid_hash_join)
// ==========================================================================
// Python version: partition 0 is hashed in RAM and probed immediately; the
// other partitions go to "disk buckets" (Python lists) and are joined later.
//
// C++ version:
//   - Partition Phase: the build side is split into P hash partitions.
//   - Residency: partitions are kept in memory, in order 0, 1, 2, ..., while
//     their build tuples fit memory_budget_bytes (a tuple = key column(s) +
//     row id = 8 bytes each). memory_budget_bytes = -1 reproduces the Python
//     rule: partition 0 only. 0 spills everything (Grace); a huge budget spills
//     nothing (simple hash).
//   - Build Phase: one hash table over all resident build rows. Spilled build
//     partitions are WRITTEN to an in-memory spill buffer (real copies of the
//     key + row id tuples, counted in bytes_spilled).
//   - Probe Phase: one pass over the probe side. Rows hashing to a resident
//     partition probe the table straight away; the rest are written to the
//     spill buffer of their partition.
//   - Spill Phase: each spilled partition pair is READ back from the buffer
//     (bytes_reread) and joined, splitting again if its build side is still
//     above the budget (as in Grace).
//   - spill_cost_ns_per_byte adds a MODELLED I/O time, reported separately as
//     modelled_io_time_sec and never mixed into measured time. A real temp-file
//     spill is future work (stated as a limitation).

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

constexpr std::uint64_t HYBRID_PARTITION_SEED = 0x2545f4914f6cdd1dULL;
constexpr std::uint64_t HYBRID_TABLE_SEED = 0x9e3779b97f4a7c15ULL;

// ==========================================================================
// 1. Spill Buffer (simulated disk)
// ==========================================================================
// One run per (side, partition): keys and original row ids, appended tuple by tuple.
struct SpillRun {
    std::vector<std::int64_t> key0;
    std::vector<std::int64_t> key1;
    std::vector<std::int64_t> ids;

    void write(const JoinSide& side, std::int64_t row) {
        key0.push_back(side.key_cols[0][row]);
        if (side.num_keys == 2) {
            key1.push_back(side.key_cols[1][row]);
        }
        ids.push_back(side.id(row));
    }
    std::int64_t tuples() const { return static_cast<std::int64_t>(ids.size()); }
};

// Reading a run back gives fresh arrays and a JoinSide over them that emits original ids.
struct ReadBack {
    std::vector<std::int64_t> key0;
    std::vector<std::int64_t> key1;
    std::vector<std::int64_t> ids;

    JoinSide side(int num_keys) const {
        JoinSide s;
        s.num_keys = num_keys;
        s.key_cols[0] = key0.data();
        s.key_cols[1] = num_keys == 2 ? key1.data() : nullptr;
        s.num_rows = static_cast<std::int64_t>(ids.size());
        s.ids = ids.data();
        return s;
    }
};

ReadBack read_run(const SpillRun& run) {
    ReadBack r;
    r.key0.assign(run.key0.begin(), run.key0.end());
    r.key1.assign(run.key1.begin(), run.key1.end());
    r.ids.assign(run.ids.begin(), run.ids.end());
    return r;
}

// ==========================================================================
// 2. Hybrid Hash Join
// ==========================================================================
JoinResult hybrid_hash_join(const JoinInput& input, Diagnostics& diagnostics) {
    const Relation& left = input.relations[0];
    const Relation& right = input.relations[1];
    JoinSide left_side = make_side(left, input.left_keys);
    JoinSide right_side = make_side(right, input.right_keys);

    std::int64_t num_partitions = input.params.get_int("num_partitions", 8);
    std::int64_t budget = input.params.get_int("memory_budget_bytes", -1);
    double spill_cost_ns = input.params.get_double("spill_cost_ns_per_byte", 0.0);
    if (num_partitions < 1) {
        throw InvalidArgument("num_partitions must be >= 1");
    }
    if (budget < -1) {
        throw InvalidArgument("memory_budget_bytes must be -1 (partition 0 only), 0 or positive");
    }

    // --- Build Side Choice (smaller side; tie -> left) ---
    bool build_is_left = build_left(input.params, left.num_rows, right.num_rows);
    const JoinSide& build = build_is_left ? left_side : right_side;
    const JoinSide& probe = build_is_left ? right_side : left_side;
    const std::int64_t tuple_bytes = 8 * (build.num_keys + 1);

    PartitionJoinOptions opt;
    opt.table_hasher = make_hasher(input.params, HYBRID_TABLE_SEED);
    opt.partition_seed = HYBRID_PARTITION_SEED;
    opt.initial_capacity = input.params.get_int("initial_capacity", 0);
    opt.build_choice = build_is_left ? 1 : 2;
    opt.fanout = input.params.get_int("recursion_fanout", 8);
    opt.max_depth = input.params.get_int("max_depth", 4);
    std::int64_t max_rows_param = input.params.get_int("max_partition_rows", 0);
    opt.max_build_rows = max_rows_param > 0 ? max_rows_param
                       : budget > 0 ? std::max<std::int64_t>(1, budget / tuple_bytes)
                       : 0;

    PairSink sink(input.mode, input.output_budget);
    PhaseTimer timer(diagnostics);
    HashTableStats table_stats;
    PartitionJoinStats join_stats;

    // --- Partition Phase (build side) ---
    timer.start("partition");
    KeyHasher partition_hasher;
    partition_hasher.seed = HYBRID_PARTITION_SEED;
    std::uint64_t P = static_cast<std::uint64_t>(num_partitions);
    HashPartitioner probe_partition_of{&probe, partition_hasher, P};
    Partitions bp = partition_rows(build, num_partitions, HashPartitioner{&build, partition_hasher, P});

    // --- Residency: keep partitions 0, 1, ... while their tuples fit the budget ---
    std::vector<char> resident(static_cast<std::size_t>(num_partitions), 0);
    std::int64_t resident_bytes = 0;
    for (std::int64_t p = 0; p < num_partitions; ++p) {
        std::int64_t bytes = bp.size(p) * tuple_bytes;
        bool fits = budget == -1 ? p == 0 : resident_bytes + bytes <= budget;
        if (fits) {
            resident[static_cast<std::size_t>(p)] = 1;
            resident_bytes += bytes;
        }
        if (budget == -1 && p == 0) {
            break;
        }
    }
    timer.stop("partition");

    // --- Build Phase: hash resident rows, write the rest to the spill buffer ---
    timer.start("build");
    std::vector<SpillRun> build_runs(static_cast<std::size_t>(num_partitions));
    std::vector<std::int64_t> resident_rows;
    std::int64_t bytes_spilled = 0;
    for (std::int64_t p = 0; p < num_partitions; ++p) {
        const std::int64_t* rows = bp.begin(p);
        if (resident[static_cast<std::size_t>(p)]) {
            resident_rows.insert(resident_rows.end(), rows, rows + bp.size(p));
        } else {
            for (std::int64_t i = 0; i < bp.size(p); ++i) {
                build_runs[static_cast<std::size_t>(p)].write(build, rows[i]);
            }
            bytes_spilled += bp.size(p) * tuple_bytes;
        }
    }
    GroupedHashTable table;
    JoinSide resident_build = subset(build, resident_rows.data(), static_cast<std::int64_t>(resident_rows.size()));
    if (resident_build.num_rows > 0) {
        table.build(resident_build.key_cols, resident_build.num_keys, resident_build.rows, resident_build.num_rows,
                    opt.table_hasher, opt.initial_capacity, table_stats, resident_build.ids);
    }
    timer.stop("build");

    // --- Probe Phase: probe resident partitions now, spill the rest ---
    timer.start("probe");
    std::vector<SpillRun> probe_runs(static_cast<std::size_t>(num_partitions));
    std::int64_t probe_in_memory = 0;
    for (std::int64_t i = 0; i < probe.num_rows; ++i) {
        std::int64_t row = probe.row(i);
        std::int64_t p = probe_partition_of(row);
        if (resident[static_cast<std::size_t>(p)]) {
            ++probe_in_memory;
            if (resident_build.num_rows > 0) {
                probe_table(table, subset(probe, &row, 1), build_is_left, sink, table_stats);
            }
        } else if (bp.size(p) > 0) {
            probe_runs[static_cast<std::size_t>(p)].write(probe, row);
            bytes_spilled += tuple_bytes;
        }
        // probe rows of a spilled partition with no build rows can never match: dropped, not spilled
    }
    timer.stop("probe");

    // --- Spill Phase: read each spilled partition pair back and join it ---
    timer.start("spill_join");
    std::int64_t bytes_reread = 0;
    std::int64_t spilled_partitions = 0;
    std::int64_t probe_spilled_rows = 0;
    for (std::int64_t p = 0; p < num_partitions; ++p) {
        const SpillRun& b_run = build_runs[static_cast<std::size_t>(p)];
        const SpillRun& q_run = probe_runs[static_cast<std::size_t>(p)];
        if (resident[static_cast<std::size_t>(p)] || b_run.tuples() == 0) {
            continue;
        }
        ++spilled_partitions;
        probe_spilled_rows += q_run.tuples();
        ReadBack b = read_run(b_run);
        ReadBack q = read_run(q_run);
        bytes_reread += (b_run.tuples() + q_run.tuples()) * tuple_bytes;
        JoinSide b_side = b.side(build.num_keys);
        JoinSide q_side = q.side(probe.num_keys);
        if (build_is_left) {
            join_partition_pair(b_side, q_side, opt, 0, sink, table_stats, join_stats);
        } else {
            join_partition_pair(q_side, b_side, opt, 0, sink, table_stats, join_stats);
        }
    }
    timer.stop("spill_join");

    // --- Modelled I/O (reported separately, never added to measured time) ---
    diagnostics.phase_seconds["modelled_io"] = spill_cost_ns * static_cast<double>(bytes_spilled + bytes_reread) * 1e-9;

    // --- Diagnostics: every row is in exactly one of {in memory, spilled, dropped} ---
    std::int64_t resident_count = 0;
    for (char r : resident) resident_count += r;
    diagnostics.set_counter("build_side", build_is_left ? 0 : 1);
    diagnostics.set_counter("num_partitions", num_partitions);
    diagnostics.set_counter("memory_budget_bytes", budget);
    diagnostics.set_counter("resident_partitions", resident_count);
    diagnostics.set_counter("spilled_partitions", spilled_partitions);
    diagnostics.set_counter("build_rows_in_memory", resident_build.num_rows);
    diagnostics.set_counter("build_rows_spilled", build.num_rows - resident_build.num_rows);
    diagnostics.set_counter("probe_rows_in_memory", probe_in_memory);
    diagnostics.set_counter("probe_rows_spilled", probe_spilled_rows);
    diagnostics.set_counter("probe_rows_dropped_early", probe.num_rows - probe_in_memory - probe_spilled_rows);
    diagnostics.set_counter("bytes_spilled", bytes_spilled);
    diagnostics.set_counter("bytes_reread", bytes_reread);
    record_partition_stats(diagnostics, join_stats);
    record_table_stats(diagnostics, table_stats);
    return sink.finish();
}

std::vector<ParamSpec> hybrid_params() {
    std::vector<ParamSpec> specs = {
        {"num_partitions", 8, "number of hash partitions P"},
        {"memory_budget_bytes", -1, "bytes of build tuples kept in memory (-1 = partition 0 only, 0 = spill all)"},
        {"spill_cost_ns_per_byte", 0, "modelled I/O cost per spilled or re-read byte (reported separately)"},
    };
    for (const auto& s : hash_param_specs()) specs.push_back(s);
    for (const auto& s : recursion_param_specs()) specs.push_back(s);
    return specs;
}

const AlgorithmRegistrar register_hybrid_hash({
    "hybrid_hash",
    AlgorithmKind::binary,
    "Hybrid hash join: resident partitions joined in memory, the rest spilled (simulated) and joined later",
    {OutputMode::count, OutputMode::materialise},
    hybrid_params(),
    &hybrid_hash_join,
});

} // namespace
} // namespace fj
