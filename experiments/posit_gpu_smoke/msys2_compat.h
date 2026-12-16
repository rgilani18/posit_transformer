#pragma once

#ifdef _WIN32
#include <malloc.h>
#include <cstddef>

static inline void* posit_gpu_memalign(std::size_t alignment, std::size_t size) {
    return _aligned_malloc(size, alignment);
}

static inline void posit_gpu_aligned_free(void* pointer) {
    _aligned_free(pointer);
}

#define memalign(alignment, size) posit_gpu_memalign((alignment), (size))
#define free(pointer) posit_gpu_aligned_free(pointer)
#endif
