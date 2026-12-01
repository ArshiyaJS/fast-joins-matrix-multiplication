#pragma once

#include <cstdint>

namespace fj {

// ==========================================================================
// Key Hashing
// ==========================================================================
// Keys are arbitrary int64 values (negative, INT64_MIN, multiples of 2^k), and
// tables are power-of-two sized, so the low bits of the hash must depend on
// every bit of the key. The murmur3 64-bit finaliser does that.
//
// Different users take different seeds (Grace partitioning vs. the table inside
// a partition), so the two hashes are not correlated.

inline std::uint64_t fmix64(std::uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

struct KeyHasher {
    std::uint64_t seed = 0x9e3779b97f4a7c15ULL;
    bool identity = false;   // test-only "bad hash": h(k) = k, to force collisions

    std::uint64_t operator()(std::int64_t k0) const {
        std::uint64_t k = static_cast<std::uint64_t>(k0);
        return identity ? k : fmix64(k ^ seed);
    }

    std::uint64_t operator()(std::int64_t k0, std::int64_t k1) const {
        std::uint64_t a = static_cast<std::uint64_t>(k0);
        std::uint64_t b = static_cast<std::uint64_t>(k1);
        if (identity) {
            return a + b;
        }
        return fmix64(fmix64(a ^ seed) ^ (b + 0x632be59bd9b4e019ULL));
    }
};

} // namespace fj
