// ==========================================================================
// pybind11 module _fjcore: the ONLY file that knows about Python
// ==========================================================================
// Boundary rules:
//   - zero-copy in:  C++ reads the NumPy buffers directly; inputs must already
//                    be 1-D, C-contiguous int64 (Python's encode step does any
//                    cast or copy, so the cost is counted there, not hidden here)
//   - zero-copy out: result vectors are moved into NumPy arrays that own them
//                    through a capsule
//   - the GIL is released around the kernel
//   - C++ exceptions become Python exceptions; C++ never crashes the interpreter
//   - every call returns (result, diagnostics)

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "fj/affinity.hpp"
#include "fj/checked_math.hpp"
#include "fj/errors.hpp"
#include "fj/memory.hpp"
#include "fj/registry.hpp"
#include "fj/result.hpp"

namespace py = pybind11;

#ifndef FJ_COMPILER_ID
#define FJ_COMPILER_ID "unknown"
#endif
#ifndef FJ_COMPILER_VERSION
#define FJ_COMPILER_VERSION "unknown"
#endif
#ifndef FJ_BUILD_TYPE
#define FJ_BUILD_TYPE "unknown"
#endif
#ifndef FJ_NATIVE_ARCH_ON
#define FJ_NATIVE_ARCH_ON 0
#endif

namespace {

// ==========================================================================
// 1. Zero-Copy Out: std::vector -> NumPy array that owns the vector
// ==========================================================================
template <typename T>
py::array_t<T> to_numpy(std::vector<T>&& values) {
    auto* owned = new std::vector<T>(std::move(values));
    py::capsule owner(owned, [](void* p) { delete reinterpret_cast<std::vector<T>*>(p); });
    return py::array_t<T>({static_cast<py::ssize_t>(owned->size())}, {static_cast<py::ssize_t>(sizeof(T))},
                          owned->data(), owner);
}

// ==========================================================================
// 2. Zero-Copy In: NumPy arrays -> fj::Relation views
// ==========================================================================
fj::Relation to_relation(const py::dict& spec, std::vector<py::array>& keep_alive) {
    fj::Relation rel;
    rel.name = spec.contains("name") ? py::str(spec["name"]).cast<std::string>() : std::string("relation");

    if (!spec.contains("columns")) {
        throw fj::InvalidArgument("relation '" + rel.name + "' has no 'columns' entry");
    }
    py::dict columns = spec["columns"].cast<py::dict>();
    if (columns.size() == 0) {
        throw fj::InvalidArgument("relation '" + rel.name + "' has no columns");
    }

    bool first = true;
    for (auto item : columns) {
        std::string col_name = py::str(item.first).cast<std::string>();
        if (!py::isinstance<py::array>(item.second)) {
            throw fj::InvalidArgument("column '" + rel.name + "." + col_name + "' is not a NumPy array");
        }
        py::array arr = py::reinterpret_borrow<py::array>(item.second);

        // --- Strict checks: no silent casts or copies at the boundary ---
        if (!arr.dtype().is(py::dtype::of<std::int64_t>())) {
            throw fj::InvalidArgument("column '" + rel.name + "." + col_name + "' must be int64, got " +
                                      py::str(arr.dtype()).cast<std::string>());
        }
        if (arr.ndim() != 1) {
            throw fj::InvalidArgument("column '" + rel.name + "." + col_name + "' must be 1-D");
        }
        if (!(arr.flags() & py::array::c_style)) {
            throw fj::InvalidArgument("column '" + rel.name + "." + col_name +
                                      "' must be C-contiguous (encode with np.ascontiguousarray)");
        }

        std::int64_t length = static_cast<std::int64_t>(arr.shape(0));
        if (first) {
            rel.num_rows = length;
            first = false;
        } else if (length != rel.num_rows) {
            throw fj::InvalidArgument("relation '" + rel.name + "' has columns of different lengths");
        }

        rel.column_names.push_back(col_name);
        rel.columns.push_back(static_cast<const std::int64_t*>(arr.data()));
        keep_alive.push_back(arr);
    }
    return rel;
}

// ==========================================================================
// 3. Diagnostics -> flat Python dict ('build_time_sec', 'probes', ...)
// ==========================================================================
py::dict to_python(const fj::Diagnostics& diagnostics) {
    py::dict out;
    for (const auto& entry : diagnostics.phase_seconds) {
        out[py::str(entry.first + "_time_sec")] = entry.second;
    }
    for (const auto& entry : diagnostics.counters) {
        out[py::str(entry.first)] = entry.second;
    }
    for (const auto& entry : diagnostics.info) {
        out[py::str(entry.first)] = entry.second;
    }
    out["peak_rss_bytes"] = diagnostics.peak_rss_bytes;
    return out;
}

py::dict to_python(fj::JoinResult&& result) {
    py::dict out;
    out["mode"] = fj::output_mode_name(result.mode);
    out["count"] = result.count;

    py::dict columns;
    for (std::size_t i = 0; i < result.columns.size(); ++i) {
        columns[py::str(result.column_names[i])] = to_numpy(std::move(result.columns[i]));
    }
    out["columns"] = columns;
    out["column_order"] = result.column_names;

    if (result.mode == fj::OutputMode::factorised) {
        out["multiplicity"] = to_numpy(std::move(result.multiplicity));
    } else {
        out["multiplicity"] = py::none();
    }
    return out;
}

// ==========================================================================
// 4. Entry Point: run(...)
// ==========================================================================
py::tuple run(const std::string& algorithm,
              const py::list& relations,
              const std::vector<std::string>& left_keys,
              const std::vector<std::string>& right_keys,
              const std::vector<std::string>& variable_order,
              const std::string& mode,
              std::uint64_t output_budget,
              int threads,
              const std::map<std::string, double>& params) {
    std::vector<py::array> keep_alive;

    fj::JoinInput input;
    for (auto item : relations) {
        input.relations.push_back(to_relation(item.cast<py::dict>(), keep_alive));
    }
    input.left_keys = left_keys;
    input.right_keys = right_keys;
    input.variable_order = variable_order;
    input.mode = fj::parse_output_mode(mode);
    input.output_budget = output_budget;
    input.threads = threads;
    input.params = fj::Params(params);

    fj::Diagnostics diagnostics;
    fj::JoinResult result;
    {
        // --- Kernel runs without the GIL ---
        py::gil_scoped_release release;
        result = fj::run_algorithm(algorithm, input, diagnostics);
    }

    return py::make_tuple(to_python(std::move(result)), to_python(diagnostics));
}

py::list list_algorithms() {
    py::list out;
    for (const fj::AlgorithmInfo* info : fj::list_algorithms()) {
        py::dict entry;
        entry["name"] = info->name;
        entry["kind"] = info->kind == fj::AlgorithmKind::binary ? "binary" : "multiway";
        entry["description"] = info->description;

        py::list modes;
        for (fj::OutputMode m : info->modes) {
            modes.append(fj::output_mode_name(m));
        }
        entry["modes"] = modes;

        py::dict params;
        for (const auto& spec : info->params) {
            params[py::str(spec.name)] = py::make_tuple(spec.default_value, spec.description);
        }
        entry["params"] = params;
        out.append(entry);
    }
    return out;
}

py::dict build_info() {
    py::dict out;
    out["compiler"] = std::string(FJ_COMPILER_ID) + " " + FJ_COMPILER_VERSION;
    out["build_type"] = FJ_BUILD_TYPE;
    out["native_arch"] = static_cast<bool>(FJ_NATIVE_ARCH_ON);
    out["openmp"] = static_cast<bool>(FJ_HAVE_OPENMP);
    out["cplusplus"] = static_cast<long>(__cplusplus);
    out["logical_cores"] = fj::logical_core_count();
    return out;
}

} // namespace

// ==========================================================================
// 5. Module Definition
// ==========================================================================
PYBIND11_MODULE(_fjcore, m) {
    m.doc() = "fast-joins C++ core: registry, output modes, timers and the Python boundary";

    // InvalidArgument -> ValueError and CountOverflow -> OverflowError come from
    // pybind11's built-in std::invalid_argument / std::overflow_error mapping.
    py::register_exception<fj::OutputTooLarge>(m, "OutputTooLarge", PyExc_RuntimeError);

    m.def("run", &run,
          py::arg("algorithm"), py::arg("relations"),
          py::arg("left_keys") = std::vector<std::string>{},
          py::arg("right_keys") = std::vector<std::string>{},
          py::arg("variable_order") = std::vector<std::string>{},
          py::arg("mode") = "count",
          py::arg("output_budget") = static_cast<std::uint64_t>(100'000'000),
          py::arg("threads") = 1,
          py::arg("params") = std::map<std::string, double>{},
          "Runs a registered algorithm and returns (result, diagnostics).");

    m.def("list_algorithms", &list_algorithms, "Registered algorithms with their modes and parameters.");
    m.def("build_info", &build_info, "Compiler, flags and OpenMP status of this build.");
    m.def("peak_rss_bytes", &fj::peak_rss_bytes, "Peak resident memory of this process in bytes.");

    // --- Test hooks for tests/core ---
    m.def("_checked_add", &fj::checked_add);
    m.def("_checked_mul", &fj::checked_mul);
}
