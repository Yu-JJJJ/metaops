/* metaops_cuda.h: C-level LD_PRELOAD CUDA Driver/Runtime/cuBLAS/NCCL/cuFile interposer API */

#ifndef METAOPS_CUDA_H
#define METAOPS_CUDA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetaOpsCudaStats {
    uint64_t kernel_launches;
    uint64_t cublas_gemms;
    uint64_t nccl_collectives;
    uint64_t cufile_reads;
    uint64_t cufile_writes;

    uint64_t virtual_alloc_calls;
    uint64_t virtual_alloc_bytes;
    uint64_t virtual_live_bytes;
    uint64_t virtual_peak_bytes;
    uint64_t small_backed_bytes;

    uint64_t h2d_bytes;
    uint64_t d2h_bytes;
    uint64_t d2d_bytes;
    uint64_t cufile_read_bytes;
    uint64_t cufile_write_bytes;

    double sim_gemm_us;
    double sim_kernel_us;
    double sim_nccl_us;
    double sim_cufile_us;
    double sim_total_us;
} MetaOpsCudaStats;

void metaops_cuda_get_stats(MetaOpsCudaStats *out);
void metaops_cuda_reset_stats(void);
double metaops_cuda_get_sim_us(void);

/* Optional asynchronous transport and virtual timeline. */
int metaops_cuda_compute(void *stream, double duration_us);
int metaops_cuda_h2d_control(int enabled);
int metaops_cuda_h2d_tensor(void *dst, size_t bytes, void *stream);
void metaops_cuda_context(int step, int microbatch, int checkpoint, int phase);
double metaops_cuda_frontier(void);
unsigned metaops_cuda_tokens(void);
int metaops_cuda_tcp_route(void *comm, int peer, int *global_rank, int *node);
int metaops_cuda_tcp_links(void);
int metaops_cuda_tcp_comms(void);
void metaops_cuda_tcp_peaks(size_t out[4]);

#ifdef __cplusplus
}
#endif

#endif /* METAOPS_CUDA_H */
