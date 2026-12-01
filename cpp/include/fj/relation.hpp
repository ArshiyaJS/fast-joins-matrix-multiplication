#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "fj/errors.hpp"

namespace fj {

// ==========================================================================
// Relation: named int64 columns (struct of arrays)
// ==========================================================================
// A Relation never owns its data. Each column points straight into a NumPy
// buffer (zero-copy in). Python has already:
//   - cast every column to int64 (strings/categoricals dictionary-encoded)
//   - dropped NULL-key rows
//   - made every array C-contiguous
// so C++ never sees a NULL and no int64 value is reserved as a sentinel.
// INT64_MIN and INT64_MAX are ordinary keys.
//
// Payload columns are not passed in. Binary joins return row ids and Python
// gathers payloads afterwards.

struct Relation {
    std::string name;
    std::vector<std::string> column_names;
    std::vector<const std::int64_t*> columns;
    std::int64_t num_rows = 0;

    int num_columns() const { return static_cast<int>(columns.size()); }

    int column_index(const std::string& column_name) const {
        for (int i = 0; i < num_columns(); ++i) {
            if (column_names[i] == column_name) {
                return i;
            }
        }
        throw InvalidArgument("relation '" + name + "' has no column '" + column_name + "'");
    }

    const std::int64_t* column(const std::string& column_name) const {
        return columns[column_index(column_name)];
    }
};

} // namespace fj
