#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct MetaOpsComm MetaOpsComm;
enum { SEND, RECV, ALLREDUCE, ALLGATHER, REDUCESCATTER, BROADCAST, GATHER, SCATTER, ALLTOALL, REDUCE };
typedef struct Request {
    MetaOpsComm *comm;
    void *stream;
    const void *src;
    void *dst;
    size_t bytes;
    int kind, peer, dtype, reduction;
    uint64_t seq, comm_uid, generation;
    int global_peer;
    struct Request *next;
    void *state;
    double ready, start, finish;
    int remote, done;
} Request;
int metaops_start(void);
int metaops_open_trace(const char *path);
void metaops_notify(void);
int metaops_uid(void *);
void *metaops_connect(const void *, int, int, int);
int metaops_split(void *, int, int, void **);
int metaops_info(void *, int *, int *);
int metaops_async_error(void *);
int metaops_forked(void);
void metaops_fail_group(MetaOpsComm *);
MetaOpsComm *metaops_acquire(void *);
int metaops_failed(MetaOpsComm *);
void metaops_close(void *, int);
int metaops_submit(void *, Request, int);
void metaops_sequence(Request *);
int metaops_transfer(Request *);
void metaops_retire(Request *);
int metaops_reduce(void *, const unsigned char **, int, size_t, int, int);
int metaops_control(const void *, size_t, int);
