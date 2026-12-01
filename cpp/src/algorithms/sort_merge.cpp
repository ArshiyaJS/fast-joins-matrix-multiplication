// ==========================================================================
// Sort-Merge Join (C++ port of sort_merge_join)
// ==========================================================================
// Python version: sort both DataFrames on the key (NULLs first), walk two
// pointers, and for each block of equal keys emit the cross product.
//
// C++ version:
//   - Sort Phase: copy (key, row id) pairs into a scratch array and sort THAT,
//     so the caller's columns are never touched (no in-place sort of shared or
//     self-joined data). Already-sorted inputs are detected in O(n) and skip the
//     sort. Keys are compared with <, never with a - b (which overflows).
//   - Merge Phase: two cursors. On equal keys, find the end of the duplicate
//     block on BOTH sides, emit the block cross product, and jump past both
//     blocks. Blocks at the very start and end are handled by the same bounds
//     checks. count mode multiplies the block sizes instead of looping.
//   - galloping = 1 replaces the one-step advance with an exponential search,
//     which skips long runs of keys missing from the other side.
//   - NULLs never reach C++ (dropped in Python), so there is no NULL position.
//
// Cost: O(n log n + m log m) to sort, O(n + m + |output|) to merge.

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "fj/output.hpp"
#include "fj/registry.hpp"
#include "fj/timer.hpp"

namespace fj {
namespace {

// ==========================================================================
// 1. Sorted Run: keys and row ids, struct-of-arrays after sorting
// ==========================================================================
struct SortedRun {
    std::vector<std::int64_t> k0;
    std::vector<std::int64_t> k1;
    std::vector<std::int64_t> ids;
    int num_keys = 1;
    bool was_sorted = false;

    std::int64_t size() const { return static_cast<std::int64_t>(ids.size()); }

    // Strict lexicographic "<" on (k0, k1); comparisons only, no subtraction.
    bool less(std::int64_t i, const SortedRun& other, std::int64_t j) const {
        if (k0[i] != other.k0[j]) return k0[i] < other.k0[j];
        return num_keys == 2 && k1[i] < other.k1[j];
    }
    bool same_key(std::int64_t i, std::int64_t j) const {
        return k0[i] == k0[j] && (num_keys == 1 || k1[i] == k1[j]);
    }
    bool equal(std::int64_t i, const SortedRun& other, std::int64_t j) const {
        return k0[i] == other.k0[j] && (num_keys == 1 || k1[i] == other.k1[j]);
    }
};

struct Entry1 { std::int64_t k0; std::int64_t id; };
struct Entry2 { std::int64_t k0; std::int64_t k1; std::int64_t id; };

SortedRun sort_side(const Relation& rel, const std::vector<std::string>& keys, bool stable) {
    SortedRun run;
    run.num_keys = static_cast<int>(keys.size());
    const std::int64_t n = rel.num_rows;
    const std::int64_t* c0 = rel.column(keys[0]);
    const std::int64_t* c1 = run.num_keys == 2 ? rel.column(keys[1]) : nullptr;

    if (run.num_keys == 1) {
        std::vector<Entry1> entries(static_cast<std::size_t>(n));
        bool sorted = true;
        for (std::int64_t i = 0; i < n; ++i) {
            entries[static_cast<std::size_t>(i)] = {c0[i], i};
            if (i > 0 && c0[i] < c0[i - 1]) sorted = false;
        }
        // --- Sort only when the input is not already sorted ---
        if (!sorted) {
            auto cmp = [](const Entry1& a, const Entry1& b) { return a.k0 < b.k0; };
            stable ? std::stable_sort(entries.begin(), entries.end(), cmp)
                   : std::sort(entries.begin(), entries.end(), cmp);
        }
        run.was_sorted = sorted;
        run.k0.resize(static_cast<std::size_t>(n));
        run.ids.resize(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            run.k0[static_cast<std::size_t>(i)] = entries[static_cast<std::size_t>(i)].k0;
            run.ids[static_cast<std::size_t>(i)] = entries[static_cast<std::size_t>(i)].id;
        }
        return run;
    }

    std::vector<Entry2> entries(static_cast<std::size_t>(n));
    bool sorted = true;
    for (std::int64_t i = 0; i < n; ++i) {
        entries[static_cast<std::size_t>(i)] = {c0[i], c1[i], i};
        if (i > 0 && (c0[i] < c0[i - 1] || (c0[i] == c0[i - 1] && c1[i] < c1[i - 1]))) sorted = false;
    }
    if (!sorted) {
        auto cmp = [](const Entry2& a, const Entry2& b) { return a.k0 != b.k0 ? a.k0 < b.k0 : a.k1 < b.k1; };
        stable ? std::stable_sort(entries.begin(), entries.end(), cmp)
               : std::sort(entries.begin(), entries.end(), cmp);
    }
    run.was_sorted = sorted;
    run.k0.resize(static_cast<std::size_t>(n));
    run.k1.resize(static_cast<std::size_t>(n));
    run.ids.resize(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        run.k0[static_cast<std::size_t>(i)] = entries[static_cast<std::size_t>(i)].k0;
        run.k1[static_cast<std::size_t>(i)] = entries[static_cast<std::size_t>(i)].k1;
        run.ids[static_cast<std::size_t>(i)] = entries[static_cast<std::size_t>(i)].id;
    }
    return run;
}

// ==========================================================================
// 2. Cursor Advance: first position in [pos, end) whose key is not < other[j]
// ==========================================================================
std::int64_t advance(const SortedRun& run, std::int64_t pos, const SortedRun& other, std::int64_t j,
                     bool galloping, std::int64_t& steps) {
    const std::int64_t end = run.size();
    if (!galloping) {
        while (pos < end && run.less(pos, other, j)) {
            ++pos;
            ++steps;
        }
        return pos;
    }
    // --- Exponential search, then binary search inside the last jump ---
    std::int64_t step = 1;
    std::int64_t lo = pos;
    std::int64_t hi = pos;
    while (hi < end && run.less(hi, other, j)) {
        lo = hi + 1;
        hi = pos + step;
        step <<= 1;
        ++steps;
    }
    hi = std::min(hi, end);
    while (lo < hi) {
        std::int64_t mid = lo + (hi - lo) / 2;
        ++steps;
        if (run.less(mid, other, j)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ==========================================================================
// 3. Sort-Merge Join
// ==========================================================================
JoinResult sort_merge_join(const JoinInput& input, Diagnostics& diagnostics) {
    bool stable = input.params.get_int("stable_sort", 0) != 0;
    bool galloping = input.params.get_int("galloping", 0) != 0;

    PairSink sink(input.mode, input.output_budget);
    PhaseTimer timer(diagnostics);

    // --- Sort Phase (on copies; the inputs are never modified) ---
    timer.start("sort");
    SortedRun left = sort_side(input.relations[0], input.left_keys, stable);
    SortedRun right = sort_side(input.relations[1], input.right_keys, stable);
    timer.stop("sort");

    // --- Merge Phase ---
    timer.start("merge");
    std::int64_t i = 0;
    std::int64_t j = 0;
    std::int64_t steps = 0;
    std::int64_t blocks = 0;
    std::int64_t max_block_left = 0;
    std::int64_t max_block_right = 0;
    const std::int64_t n = left.size();
    const std::int64_t m = right.size();
    while (i < n && j < m) {
        if (left.less(i, right, j)) {
            i = advance(left, i, right, j, galloping, steps);
        } else if (right.less(j, left, i)) {
            j = advance(right, j, left, i, galloping, steps);
        } else {
            // --- Keys match: find the end of the duplicate block on each side ---
            std::int64_t block_end_left = i + 1;
            while (block_end_left < n && left.same_key(block_end_left, i)) ++block_end_left;
            std::int64_t block_end_right = j + 1;
            while (block_end_right < m && right.same_key(block_end_right, j)) ++block_end_right;

            // --- Cartesian product of the two blocks ---
            sink.emit_cross(left.ids.data() + i, static_cast<std::size_t>(block_end_left - i),
                            right.ids.data() + j, static_cast<std::size_t>(block_end_right - j));
            ++blocks;
            max_block_left = std::max(max_block_left, block_end_left - i);
            max_block_right = std::max(max_block_right, block_end_right - j);

            // --- Move both cursors to the start of the next distinct block ---
            i = block_end_left;
            j = block_end_right;
        }
    }
    timer.stop("merge");

    diagnostics.set_counter("left_input_was_sorted", left.was_sorted ? 1 : 0);
    diagnostics.set_counter("right_input_was_sorted", right.was_sorted ? 1 : 0);
    diagnostics.set_counter("matched_key_blocks", blocks);
    diagnostics.set_counter("max_block_left", max_block_left);
    diagnostics.set_counter("max_block_right", max_block_right);
    diagnostics.set_counter("advance_steps", steps);
    return sink.finish();
}

const AlgorithmRegistrar register_sort_merge({
    "sort_merge",
    AlgorithmKind::binary,
    "Sort-merge join: sort (key, row id) copies of both sides, merge with duplicate-block cursors",
    {OutputMode::count, OutputMode::materialise},
    {
        {"stable_sort", 0, "1 = std::stable_sort (the bag never depends on stability)"},
        {"galloping", 0, "1 = exponential search when skipping unmatched keys"},
    },
    &sort_merge_join,
});

} // namespace
} // namespace fj
