#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "fj/errors.hpp"
#include "fj/hash.hpp"

namespace fj {

// ==========================================================================
// GroupedHashTable: key -> contiguous block of build row ids
// ==========================================================================
// Shared by simple, Grace, hybrid and radix hash joins.
//
// Layout (all flat arrays, no per-key allocation):
//   slots        open-addressing table (linear probing, power-of-two capacity);
//                each slot holds a GROUP index, or -1 when empty. The empty
//                marker is never a key value, so INT64_MIN / 0 / -1 are safe keys.
//   key0, key1   the distinct keys, one entry per group (key1 only for 2-column keys)
//   group_start  prefix sums: rows of group g are row_ids[group_start[g] .. group_start[g+1])
//   row_ids      build row ids, grouped by key (input order kept inside a group)
//
// Probing returns a whole group, so a key with 10^5 duplicates costs one lookup;
// count mode multiplies block sizes and never walks the duplicates.
//
// Build is two passes: (1) find-or-insert every key, counting group sizes and
// growing the table when load passes 1/2; (2) scatter row ids into their groups.

struct HashTableStats {
    std::int64_t probes = 0;       // slot inspections (build + probe)
    std::int64_t collisions = 0;   // inspections beyond the first slot
    std::int64_t rehashes = 0;     // table growths during build
};

class GroupedHashTable {
public:
    // key_cols: 1 or 2 key columns of the build relation
    // rows:     which rows to insert (nullptr -> rows 0..num_rows-1)
    // ids:      id stored for row r is ids[r] (nullptr -> r itself); lets a join run on a
    //           temporary copy of the keys (e.g. a re-read spill run) yet emit original row ids
    void build(const std::int64_t* const* key_cols, int num_keys, const std::int64_t* rows, std::int64_t num_rows,
               const KeyHasher& hasher, std::int64_t initial_capacity, HashTableStats& stats,
               const std::int64_t* ids = nullptr) {
        if (num_keys < 1 || num_keys > 2) {
            throw InvalidArgument("hash table keys must have 1 or 2 columns");
        }
        num_keys_ = num_keys;
        hasher_ = hasher;
        key0_.clear();
        key1_.clear();

        std::int64_t capacity = 16;
        std::int64_t wanted = initial_capacity > 0 ? initial_capacity : 2 * num_rows;
        while (capacity < wanted) {
            capacity <<= 1;
        }
        slots_.assign(static_cast<std::size_t>(capacity), -1);
        mask_ = static_cast<std::uint64_t>(capacity - 1);

        // --- Pass 1: group id per row, group sizes ---
        std::vector<std::int64_t> group_of_row(static_cast<std::size_t>(num_rows));
        std::vector<std::int64_t> group_size;
        for (std::int64_t i = 0; i < num_rows; ++i) {
            std::int64_t row = rows ? rows[i] : i;
            std::int64_t k0 = key_cols[0][row];
            std::int64_t k1 = num_keys == 2 ? key_cols[1][row] : 0;

            std::int64_t g = find_or_insert(k0, k1, stats);
            if (g == static_cast<std::int64_t>(group_size.size())) {
                group_size.push_back(0);
                // --- Grow at load factor 1/2 ---
                if (2 * static_cast<std::int64_t>(key0_.size()) > static_cast<std::int64_t>(slots_.size())) {
                    rehash(stats);
                }
            }
            group_of_row[static_cast<std::size_t>(i)] = g;
            ++group_size[static_cast<std::size_t>(g)];
        }

        // --- Prefix sums -> group offsets ---
        std::size_t groups = group_size.size();
        group_start_.assign(groups + 1, 0);
        for (std::size_t g = 0; g < groups; ++g) {
            group_start_[g + 1] = group_start_[g] + group_size[g];
        }

        // --- Pass 2: scatter build row ids into their groups ---
        row_ids_.assign(static_cast<std::size_t>(num_rows), 0);
        std::vector<std::int64_t> cursor(group_start_.begin(), group_start_.end() - 1);
        for (std::int64_t i = 0; i < num_rows; ++i) {
            std::int64_t row = rows ? rows[i] : i;
            std::int64_t g = group_of_row[static_cast<std::size_t>(i)];
            row_ids_[static_cast<std::size_t>(cursor[static_cast<std::size_t>(g)]++)] = ids ? ids[row] : row;
        }
    }

    // Group index of the key, or -1 if absent.
    std::int64_t find(std::int64_t k0, std::int64_t k1, HashTableStats& stats) const {
        std::uint64_t slot = hash(k0, k1) & mask_;
        bool first = true;
        while (true) {
            ++stats.probes;
            if (!first) {
                ++stats.collisions;
            }
            first = false;
            std::int64_t g = slots_[slot];
            if (g < 0) {
                return -1;
            }
            if (equal(g, k0, k1)) {
                return g;
            }
            slot = (slot + 1) & mask_;
        }
    }

    const std::int64_t* group_rows(std::int64_t g) const { return row_ids_.data() + group_start_[static_cast<std::size_t>(g)]; }
    std::int64_t group_count(std::int64_t g) const {
        return group_start_[static_cast<std::size_t>(g) + 1] - group_start_[static_cast<std::size_t>(g)];
    }

    std::int64_t num_groups() const { return static_cast<std::int64_t>(key0_.size()); }
    std::int64_t capacity() const { return static_cast<std::int64_t>(slots_.size()); }
    std::int64_t max_group() const {
        std::int64_t best = 0;
        for (std::size_t g = 0; g + 1 < group_start_.size(); ++g) {
            best = std::max(best, group_start_[g + 1] - group_start_[g]);
        }
        return best;
    }

private:
    std::uint64_t hash(std::int64_t k0, std::int64_t k1) const {
        return num_keys_ == 2 ? hasher_(k0, k1) : hasher_(k0);
    }

    bool equal(std::int64_t g, std::int64_t k0, std::int64_t k1) const {
        std::size_t i = static_cast<std::size_t>(g);
        return key0_[i] == k0 && (num_keys_ == 1 || key1_[i] == k1);
    }

    std::int64_t find_or_insert(std::int64_t k0, std::int64_t k1, HashTableStats& stats) {
        std::uint64_t slot = hash(k0, k1) & mask_;
        bool first = true;
        while (true) {
            ++stats.probes;
            if (!first) {
                ++stats.collisions;
            }
            first = false;
            std::int64_t g = slots_[slot];
            if (g < 0) {
                g = static_cast<std::int64_t>(key0_.size());
                key0_.push_back(k0);
                if (num_keys_ == 2) {
                    key1_.push_back(k1);
                }
                slots_[slot] = g;
                return g;
            }
            if (equal(g, k0, k1)) {
                return g;
            }
            slot = (slot + 1) & mask_;
        }
    }

    // --- Double the table and re-insert every distinct key (row lists are untouched) ---
    void rehash(HashTableStats& stats) {
        ++stats.rehashes;
        std::size_t capacity = slots_.size() * 2;
        slots_.assign(capacity, -1);
        mask_ = static_cast<std::uint64_t>(capacity - 1);
        for (std::size_t g = 0; g < key0_.size(); ++g) {
            std::uint64_t slot = hash(key0_[g], num_keys_ == 2 ? key1_[g] : 0) & mask_;
            while (slots_[slot] >= 0) {
                slot = (slot + 1) & mask_;
            }
            slots_[slot] = static_cast<std::int64_t>(g);
        }
    }

    int num_keys_ = 1;
    KeyHasher hasher_;
    std::uint64_t mask_ = 0;
    std::vector<std::int64_t> slots_;
    std::vector<std::int64_t> key0_;
    std::vector<std::int64_t> key1_;
    std::vector<std::int64_t> group_start_;
    std::vector<std::int64_t> row_ids_;
};

} // namespace fj
