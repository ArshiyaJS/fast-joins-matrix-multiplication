// ==========================================================================
// Radix Hash Join (C++ port of radix_hash_join)
// ==========================================================================
// Python version: partition on key & (2^b - 1) with pandas groupby, then
// simple-hash-join each partition pair.
//
// C++ version:
//   - Radix value: the key cast to uint64 (so negative keys mask correctly), or,
//     with hash_before_radix = 1, the key's hash. Raw bits reproduce the Python
//     behaviour; hashing first avoids the skew when every key shares its low
//     bits (e.g. all multiples of 2^b).
//   - 1-pass: one histogram + scatter into 2^b partitions.
//   - 2-pass: first split on the top b1 bits of the b-bit radix, then split
//     each of those on the remaining b2 bits. Fewer partitions are written to
//     at once (TLB / cache friendlier for large b); the final partitions are
//     identical to the 1-pass ones.
//   - Join: each partition pair with rows on both sides is joined with a
//     GroupedHashTable (different hash seed from the radix bits).
//
// b must be in [0, 24]: b >= 64 would shift by >= 64 bits (undefined in C++),
// and beyond 2^24 partitions the partition arrays alone are wasteful.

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

constexpr std::uint64_t RADIX_HASH_SEED = 0x2545f4914f6cdd1dULL;
constexpr std::uint64_t RADIX_TABLE_SEED = 0x9e3779b97f4a7c15ULL;
constexpr std::int64_t MAX_RADIX_BITS = 24;

// ==========================================================================
// 1. Radix Value of a Row
// ==========================================================================
struct RadixValue {
    const JoinSide* side;
    bool hash_first;
    KeyHasher hasher;

    std::uint64_t operator()(std::int64_t row) const {
        std::int64_t k0 = side->key_cols[0][row];
        if (side->num_keys == 2) {
            std::int64_t k1 = side->key_cols[1][row];
            if (hash_first) {
                return hasher(k0, k1);
            }
            std::uint64_t b = static_cast<std::uint64_t>(k1);
            return static_cast<std::uint64_t>(k0) ^ ((b << 32) | (b >> 32));
        }
        return hash_first ? hasher(k0) : static_cast<std::uint64_t>(k0);
    }
};

// ==========================================================================
// 2. 1-Pass and 2-Pass Radix Partitioning
// ==========================================================================
Partitions radix_partition(const JoinSide& side, int bits, int passes, const RadixValue& radix) {
    const std::uint64_t mask = bits == 0 ? 0 : ((std::uint64_t{1} << bits) - 1);
    const std::int64_t num_partitions = std::int64_t{1} << bits;

    if (passes == 1 || bits < 2) {
        return partition_rows(side, num_partitions,
                              [&](std::int64_t row) { return static_cast<std::int64_t>(radix(row) & mask); });
    }

    // --- Pass 1: top b1 bits of the b-bit radix ---
    const int b2 = bits / 2;
    const int b1 = bits - b2;
    const std::uint64_t mask2 = (std::uint64_t{1} << b2) - 1;
    Partitions first = partition_rows(side, std::int64_t{1} << b1,
                                      [&](std::int64_t row) { return static_cast<std::int64_t>((radix(row) & mask) >> b2); });

    // --- Pass 2: remaining b2 bits, inside each first-pass partition ---
    Partitions out;
    out.rows.resize(first.rows.size());
    out.start.assign(static_cast<std::size_t>(num_partitions) + 1, 0);
    std::int64_t offset = 0;
    for (std::int64_t p1 = 0; p1 < (std::int64_t{1} << b1); ++p1) {
        JoinSide part = subset(side, first.begin(p1), first.size(p1));
        Partitions second = partition_rows(part, std::int64_t{1} << b2,
                                           [&](std::int64_t row) { return static_cast<std::int64_t>(radix(row) & mask2); });
        std::copy(second.rows.begin(), second.rows.end(), out.rows.begin() + offset);
        for (std::int64_t p2 = 0; p2 < (std::int64_t{1} << b2); ++p2) {
            std::int64_t p = (p1 << b2) | p2;
            out.start[static_cast<std::size_t>(p)] = offset + second.start[static_cast<std::size_t>(p2)];
        }
        offset += first.size(p1);
    }
    out.start[static_cast<std::size_t>(num_partitions)] = offset;
    return out;
}

// ==========================================================================
// 3. Radix Hash Join
// ==========================================================================
JoinResult radix_hash_join(const JoinInput& input, Diagnostics& diagnostics) {
    const Relation& left = input.relations[0];
    const Relation& right = input.relations[1];
    JoinSide left_side = make_side(left, input.left_keys);
    JoinSide right_side = make_side(right, input.right_keys);

    std::int64_t bits = input.params.get_int("num_radix_bits", 4);
    std::int64_t passes = input.params.get_int("passes", 1);
    bool hash_first = input.params.get_int("hash_before_radix", 0) != 0;
    if (bits >= 64) {
        throw InvalidArgument("num_radix_bits must be < 64 (a shift by 64 or more bits is undefined)");
    }
    if (bits < 0 || bits > MAX_RADIX_BITS) {
        throw InvalidArgument("num_radix_bits must be in [0, 24]");
    }
    if (passes != 1 && passes != 2) {
        throw InvalidArgument("passes must be 1 or 2");
    }

    PartitionJoinOptions opt;
    opt.table_hasher = make_hasher(input.params, RADIX_TABLE_SEED);
    opt.initial_capacity = input.params.get_int("initial_capacity", 0);
    opt.build_choice = input.params.get_int("build_side", 0);
    if (opt.build_choice < 0 || opt.build_choice > 2) {
        throw InvalidArgument("build_side must be 0 (auto), 1 (left) or 2 (right)");
    }

    PairSink sink(input.mode, input.output_budget);
    PhaseTimer timer(diagnostics);
    HashTableStats table_stats;
    PartitionJoinStats join_stats;

    // --- Partition Phase ---
    timer.start("partition");
    KeyHasher radix_hasher;
    radix_hasher.seed = RADIX_HASH_SEED;
    Partitions lp = radix_partition(left_side, static_cast<int>(bits), static_cast<int>(passes),
                                    RadixValue{&left_side, hash_first, radix_hasher});
    Partitions rp = radix_partition(right_side, static_cast<int>(bits), static_cast<int>(passes),
                                    RadixValue{&right_side, hash_first, radix_hasher});
    timer.stop("partition");

    // --- Join Phase ---
    timer.start("join");
    const std::int64_t num_partitions = std::int64_t{1} << bits;
    std::int64_t used = 0;
    std::int64_t empty = 0;
    std::int64_t max_left = 0;
    std::int64_t max_right = 0;
    for (std::int64_t p = 0; p < num_partitions; ++p) {
        max_left = std::max(max_left, lp.size(p));
        max_right = std::max(max_right, rp.size(p));
        if (lp.size(p) == 0 && rp.size(p) == 0) {
            ++empty;
        }
        if (lp.size(p) == 0 || rp.size(p) == 0) {
            continue;
        }
        ++used;
        join_partition_pair(subset(left_side, lp.begin(p), lp.size(p)), subset(right_side, rp.begin(p), rp.size(p)),
                            opt, 0, sink, table_stats, join_stats);
    }
    timer.stop("join");

    diagnostics.set_counter("num_radix_bits", bits);
    diagnostics.set_counter("num_partitions", num_partitions);
    diagnostics.set_counter("passes", passes);
    diagnostics.set_counter("hash_before_radix", hash_first ? 1 : 0);
    diagnostics.set_counter("partitions_used", used);
    diagnostics.set_counter("empty_partitions", empty);
    diagnostics.set_counter("max_partition_left", max_left);
    diagnostics.set_counter("max_partition_right", max_right);
    diagnostics.set_counter("max_partition", std::max(max_left, max_right));
    record_table_stats(diagnostics, table_stats);
    return sink.finish();
}

std::vector<ParamSpec> radix_params() {
    std::vector<ParamSpec> specs = {
        {"num_radix_bits", 4, "b: 2^b partitions on the low b bits, b in [0, 24]"},
        {"passes", 1, "1 or 2 partitioning passes (same final partitions)"},
        {"hash_before_radix", 0, "1 = take the radix of the key's hash instead of its raw bits"},
    };
    for (const auto& s : hash_param_specs()) specs.push_back(s);
    return specs;
}

const AlgorithmRegistrar register_radix_hash({
    "radix_hash",
    AlgorithmKind::binary,
    "Radix hash join: partition on the low b key bits (1 or 2 passes), then join each partition pair",
    {OutputMode::count, OutputMode::materialise},
    radix_params(),
    &radix_hash_join,
});

} // namespace
} // namespace fj
