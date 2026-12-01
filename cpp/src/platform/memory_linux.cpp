#include "fj/memory.hpp"

#include <sys/resource.h>

namespace fj {

std::uint64_t peak_rss_bytes() {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0;
    }
#if defined(__APPLE__)
    return static_cast<std::uint64_t>(usage.ru_maxrss);          // bytes on macOS
#else
    return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024;   // kilobytes on Linux
#endif
}

} // namespace fj
