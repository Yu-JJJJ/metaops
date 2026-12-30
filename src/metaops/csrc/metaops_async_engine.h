#pragma once
#include <stddef.h>
#include <stdint.h>
#define METAOPS_CTRL_MAX 65536u
typedef struct MetaOpsEventToken MetaOpsEventToken;

typedef struct MetaOpsEvent {
    struct MetaOpsEvent *next;
    uint64_t generation;
    MetaOpsEventToken *token;
} MetaOpsEvent;

int metaops_tcp_enabled(void);
void metaops_clock_child(void);
int metaops_elapsed(float *, MetaOpsEvent *, MetaOpsEvent *);
int metaops_record(MetaOpsEvent *, void *);
int metaops_wait_event(void *, MetaOpsEvent *);
int metaops_event_status(MetaOpsEvent *, int wait);
void metaops_event_add(MetaOpsEvent *);
void metaops_event_drop(MetaOpsEvent *);
void metaops_stream_drop(void *);
int metaops_stream_status(void *, int wait);
int metaops_device_sync(void);
int metaops_p2p_busy(void);
void metaops_group_discard(void);
int metaops_d2h(void *, void *, const void *, size_t);
int metaops_apply_d2h(void *, const void *, size_t);
int metaops_h2d(void *, void *, const void *, size_t);
int metaops_group_end(void);
int metaops_progress_once(void);
// Allocator adapters implemented in the interposer.
int metaops_apply_h2d(void *, const void *, size_t);
int metaops_read_control(void *, const void *, size_t);
int metaops_write_control(void *, const void *, size_t);
int metaops_apply_range(void *, const void *, size_t, int);
int metaops_range(void *, void *, const void *, size_t, int);
int metaops_kernel(void *, int (*)(void *), void *);
int metaops_free_async(void *, void *);
void metaops_free_now(void *);
