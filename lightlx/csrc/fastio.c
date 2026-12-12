/*
 * LightLX native out-of-core I/O engine (Apple Silicon / POSIX).
 *
 * Eliminates Python userspace bytes allocations, FD open/close churn, and XNU
 * unified page-cache pollution (F_NOCACHE), while saturating NVMe hardware
 * queue depth via Grand Central Dispatch (dispatch_apply) outside the GIL.
 */

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stddef.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LLX_CHUNK_MAX ((size_t)(16u << 20))

int llx_open_nocache(const char *path) {
    if (!path) {
        return -1;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return -1;
    }
#ifdef F_NOCACHE
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
    return fd;
}

void llx_close_fd(int fd) {
    if (fd >= 0) {
        (void)close(fd);
    }
}

ssize_t llx_pread_into(int fd, void *dst, size_t nbytes, int64_t offset) {
    if (fd < 0 || (!dst && nbytes > 0) || offset < 0) {
        errno = EINVAL;
        return -1;
    }
    uint8_t *out = (uint8_t *)dst;
    size_t got = 0;
    while (got < nbytes) {
        size_t want = nbytes - got;
        if (want > LLX_CHUNK_MAX) {
            want = LLX_CHUNK_MAX;
        }
        ssize_t n = pread(fd, out + got, want, (off_t)(offset + (int64_t)got));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            break;
        }
        got += (size_t)n;
    }
    return (ssize_t)got;
}

int llx_pread_batch(
    const int *fds,
    const int64_t *offsets,
    const int64_t *lengths,
    const uint64_t *dst_ptrs,
    size_t count
) {
    if (count == 0) {
        return 0;
    }
    if (!fds || !offsets || !lengths || !dst_ptrs) {
        errno = EINVAL;
        return -1;
    }
    if (count == 1) {
        ssize_t got = llx_pread_into(
            fds[0],
            (void *)(uintptr_t)dst_ptrs[0],
            (size_t)lengths[0],
            offsets[0]
        );
        return (got == (ssize_t)lengths[0]) ? 0 : -1;
    }

#ifdef __APPLE__
    __block atomic_int failed = 0;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(count, q, ^(size_t idx) {
        if (atomic_load_explicit(&failed, memory_order_relaxed)) {
            return;
        }
        ssize_t want = (ssize_t)lengths[idx];
        ssize_t got = llx_pread_into(
            fds[idx],
            (void *)(uintptr_t)dst_ptrs[idx],
            (size_t)lengths[idx],
            offsets[idx]
        );
        if (got != want) {
            atomic_store_explicit(&failed, 1, memory_order_relaxed);
        }
    });
    return atomic_load_explicit(&failed, memory_order_relaxed) ? -1 : 0;
#else
    for (size_t idx = 0; idx < count; ++idx) {
        ssize_t want = (ssize_t)lengths[idx];
        ssize_t got = llx_pread_into(
            fds[idx],
            (void *)(uintptr_t)dst_ptrs[idx],
            (size_t)lengths[idx],
            offsets[idx]
        );
        if (got != want) {
            return -1;
        }
    }
    return 0;
#endif
}

#ifdef __cplusplus
}
#endif
