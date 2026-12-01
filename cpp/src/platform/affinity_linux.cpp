#include "fj/affinity.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

namespace fj {

bool pin_current_thread(int core) {
    if (core < 0 || core >= CPU_SETSIZE) {
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

int logical_core_count() {
    return static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
}

} // namespace fj
