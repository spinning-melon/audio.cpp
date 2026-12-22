#pragma once

#include <algorithm>
#include <execution>

namespace engine::models::breeze_tts {

// Runs `job` on every item, on all cores where the standard library can: libc++ has no std::execution::par.
template <typename Items, typename Job>
void for_each_on_all_cores(const Items & items, Job job) {
#ifdef __cpp_lib_execution
    std::for_each(std::execution::par, items.begin(), items.end(), job);
#else
    std::for_each(items.begin(), items.end(), job);
#endif
}

}  // namespace engine::models::breeze_tts
