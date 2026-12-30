#define _GNU_SOURCE
#include "metaops_async_engine.h"
#include "metaops_tcp_transport.h"
#include "metaops_cuda.h"
#include <limits.h>
#include <time.h>
#include <linux/futex.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "metaops_clock.h"

enum { PENDING, SUCCESS, FAILED, CANCELLED };

struct MetaOpsEventToken {
    atomic_int state;
    atomic_uint refs;
    double finish_us;
    uint64_t generation;
};

typedef enum { COMPUTE, RECORD, WAIT, H2D, D2H, OP_NCCL_GROUP, OP_KERNEL_CTRL, FREE_ASYNC, RANGE } Kind;

typedef struct {
    double ready, finish;
    Request *items;
    unsigned refs, waiting;
    int result;
} Group;
typedef struct Op {
    Context ctx;
    double ready, duration;
    Kind kind;
    MetaOpsEventToken *done, *dep;
    struct Op *next;
    void *buffer;
    Group *group;
    int arrived, value;
    int (*run)(void *);
    atomic_int worker;
    struct Op *job_next;
    const void *device_src;
    size_t bytes;
    size_t reserved;
    unsigned char staging[];
} Op;

typedef struct MetaOpsStream {
    double tail_us;
    void *handle;
    int retired, error;
    Op *head, *tail;
    struct MetaOpsStream *next;
} MetaOpsStream;

// One registry lock covers FIFO links, event slots and sequence assignment.
// No nested stream locks. Only progress removes heads/retired streams.
static pthread_mutex_t registry = PTHREAD_MUTEX_INITIALIZER;
static MetaOpsStream *streams;
static MetaOpsEvent *events;
static MetaOpsEvent **event_slot(MetaOpsEvent *e) {
    MetaOpsEvent **slot = &events;
    while (*slot && *slot != e)
        slot = &(*slot)->next;
    return slot;
}
void metaops_event_add(MetaOpsEvent *e) {
    if (metaops_forked()) return;
    pthread_mutex_lock(&registry);
    e->next = events;
    events = e;
    pthread_mutex_unlock(&registry);
}
static _Thread_local Request *batch, *last;
static atomic_uint outstanding;

int metaops_p2p_busy(void) {
    return atomic_load(&outstanding) != 0;
}

static pthread_once_t mode_once = PTHREAD_ONCE_INIT;
static int enabled;

static void mode_init(void) {
    const char *s = getenv("METAOPS_NCCL_TRANSPORT");
    enabled = s && !strcmp(s, "async_tcp");
}

int metaops_tcp_enabled(void) {
    pthread_once(&mode_once, mode_init);
    return enabled;
}

static MetaOpsEventToken *retain(MetaOpsEventToken *t) {
    if (t) atomic_fetch_add(&t->refs, 1);
    return t;
}

static void release(MetaOpsEventToken *t) {
    if (t && atomic_fetch_sub(&t->refs, 1) == 1) {
        atomic_fetch_sub(&tokens, 1);
        free(t);
    }
}

static void finish(MetaOpsEventToken *t, int state) {
    atomic_store(&t->state, state);
    syscall(SYS_futex, &t->state, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}

// Consumes one snapshot reference. CUDA Runtime and Driver share 600/999.
static int status(MetaOpsEventToken *t, int wait) {
    if (!t) return 0;
    int state;
    while ((state = atomic_load(&t->state)) == PENDING && wait)
        syscall(SYS_futex, &t->state, FUTEX_WAIT_PRIVATE, PENDING, NULL, NULL, 0);
    if (state == SUCCESS && wait == 1) observe(t->finish_us);
    if (state == SUCCESS && wait == 2) host_frontier_us = fmax(host_frontier_us, t->finish_us);
    release(t);
    return state == PENDING ? 600 : state == SUCCESS ? 0 : 999;
}

static Op *create(Kind kind, size_t extra) {
    if (metaops_start()) return NULL;
    Op *op = calloc(1, sizeof(*op) + extra);
    if (!op) return NULL;
    op->done = calloc(1, sizeof(*op->done));
    if (!op->done) {
        free(op);
        return NULL;
    }
    atomic_fetch_add(&tokens, 1);
    atomic_init(&op->worker, PENDING);
    atomic_init(&op->done->refs, 1);
    atomic_init(&op->done->state, PENDING);
    op->kind = kind;
    return op;
}

static pthread_mutex_t budget_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t available = PTHREAD_COND_INITIALIZER;
static size_t staged;
static void refund(size_t n) {
    pthread_mutex_lock(&budget_mu);
    staged -= n;
    pthread_cond_broadcast(&available);
    pthread_mutex_unlock(&budget_mu);
}

static void drop_requests(Request *r) {
    while (r) {
        Request *next = r->next;
        metaops_retire(r);
        free(r);
        r = next;
    }
}

static void dispose(Op *op, int state) {
    if (op->reserved) refund(op->reserved);
    if (op->kind == OP_KERNEL_CTRL) free(op->buffer);
    if (op->group && !--op->group->refs) {
        drop_requests(op->group->items);
        free(op->group);
        atomic_fetch_sub(&outstanding, 1);
    }
    if (state == CANCELLED) finish(op->done, state);
    release(op->dep);
    release(op->done);
    free(op);
}

static MetaOpsStream *lookup(void *handle) {
    for (MetaOpsStream *s = streams; s; s = s->next)
        if (s->handle == handle) return s;
    return NULL;
}

static MetaOpsStream *get_stream(void *handle) {
    MetaOpsStream *s = lookup(handle);
    if (!s) {
        s = calloc(1, sizeof(*s));
        if (!s) {
            return NULL;
        }
        s->handle = handle;
        s->next = streams;
        streams = s;
    }
    return s;
}
static void append(MetaOpsStream *s, Op *op) {
    pthread_once(&clock_once, clock_init);
    op->ready = host_frontier_us;
    op->ctx = snapshot_context();
    if (s->tail)
        s->tail->next = op;
    else
        s->head = op;
    s->tail = op;
}
static int enqueue(void *handle, Op *op, MetaOpsEvent *event) {
    if (!op) return 2;

    pthread_mutex_lock(&registry);
    MetaOpsStream *s = get_stream(handle);
    if (!s) {
        pthread_mutex_unlock(&registry);
        dispose(op, CANCELLED);
        return 2;
    }
    if (event && !*event_slot(event)) {
        pthread_mutex_unlock(&registry);
        dispose(op, CANCELLED);
        return 400;
    }
    if (op->kind == RECORD) {

        op->done->generation = ++event->generation;
        release(event->token);
        event->token = retain(op->done);
    } else if (op->kind == WAIT)
        op->dep = retain(event->token);
    append(s, op);
    pthread_mutex_unlock(&registry);
    metaops_notify();
    return 0;
}

int metaops_elapsed(float *ms, MetaOpsEvent *start, MetaOpsEvent *end) {
    if (metaops_forked()) return 999;
    pthread_mutex_lock(&registry);
    int valid = *event_slot(start) && *event_slot(end);
    if (valid) {
        if (!start->token || !end->token)
            valid = 0;
        else if (!atomic_load(&start->token->state) || !atomic_load(&end->token->state)) {
            pthread_mutex_unlock(&registry);
            return 600;
        }
        if (valid && (atomic_load(&start->token->state) != SUCCESS ||
                      atomic_load(&end->token->state) != SUCCESS)) {
            pthread_mutex_unlock(&registry);
            return 999;
        }
        double us = valid ? end->token->finish_us - start->token->finish_us : 0;
        *ms = us > 0 ? (float)(us / 1000) : 0;
    }
    pthread_mutex_unlock(&registry);
    return valid ? 0 : 400;
}

int metaops_record(MetaOpsEvent *e, void *s) {
    return e ? enqueue(s, create(RECORD, 0), e) : 1;
}

int metaops_wait_event(void *s, MetaOpsEvent *e) {
    return e ? enqueue(s, create(WAIT, 0), e) : 1;
}

void metaops_event_drop(MetaOpsEvent *e) {
    if (metaops_forked()) return;
    pthread_mutex_lock(&registry);
    MetaOpsEvent **slot = event_slot(e);
    if (*slot) {
        *slot = e->next;
        release(e->token);
        free(e);
    }
    pthread_mutex_unlock(&registry);
}

int metaops_event_status(MetaOpsEvent *e, int wait) {
    if (metaops_forked()) return 999;
    if (!e) return 1;
    pthread_mutex_lock(&registry);
    if (!*event_slot(e)) {
        pthread_mutex_unlock(&registry);
        return 400;
    }
    MetaOpsEventToken *t = retain(e->token);
    pthread_mutex_unlock(&registry);
    return status(t, wait);
}

void metaops_stream_drop(void *handle) {
    if (metaops_forked()) return;
    if ((uintptr_t)handle <= 4096) return;
    pthread_mutex_lock(&registry);
    MetaOpsStream *s = lookup(handle);
    int queued = s != NULL;
    if (queued) s->retired = 1;
    pthread_mutex_unlock(&registry);
    if (queued)
        metaops_notify();
    else
        free(handle);
}

int metaops_stream_status(void *handle, int wait) {
    if (metaops_forked()) return 999;
    pthread_mutex_lock(&registry);
    MetaOpsStream *s = lookup(handle);
    MetaOpsEventToken *t = s && s->tail ? retain(s->tail->done) : NULL;
    double completed = s ? s->tail_us : 0;
    int error = s && s->error;
    pthread_mutex_unlock(&registry);
    if (!t && wait && !error) observe(completed);
    return status(t, wait) ?: (error ? 999 : 0);
}

int metaops_device_sync(void) {
    if (metaops_forked()) return 999;
    pthread_mutex_lock(&registry);
    size_t n = 0;
    for (MetaOpsStream *s = streams; s; s = s->next)
        n++;
    MetaOpsEventToken **snap = calloc(n, sizeof(*snap));
    if (n && !snap) {
        pthread_mutex_unlock(&registry);
        return 2;
    }
    n = 0;
    double completed = 0;
    int rc = 0;
    for (MetaOpsStream *s = streams; s; s = s->next) {
        completed = fmax(completed, s->tail_us);
        if (s->error) rc = 999;
        if (s->tail) snap[n++] = retain(s->tail->done);
    }
    pthread_mutex_unlock(&registry);
    while (n)
        if (status(snap[--n], 2)) rc = 999;
    if (!rc) observe(completed);
    free(snap);
    return rc;
}

// cudaMemcpy has no dtype. Only explicitly scoped object/control copies
// may stage large buffers. Return the old value so nested scopes restore it.
static _Thread_local int control_h2d;
int metaops_cuda_h2d_control(int enabled) {
    int previous = control_h2d;
    control_h2d = !!enabled;
    return previous;
}

int metaops_h2d(void *s, void *dst, const void *src, size_t bytes) {
    if (!src || !dst) return 1;
    if (bytes <= METAOPS_CTRL_MAX) {
        Op *op = create(H2D, bytes);
        if (!op) return 2;
        op->buffer = dst;
        op->bytes = bytes;
        memcpy(op->staging, src, bytes);
        return enqueue(s, op, NULL);
    }
    if (!control_h2d) return metaops_cuda_h2d_tensor(dst, bytes, s);
    const char *env = getenv("METAOPS_H2D_STAGING_BUDGET_MIB");
    size_t limit = env ? strtoul(env, NULL, 10) : 64;
    if (!limit || limit > SIZE_MAX >> 20) return 1;
    limit <<= 20;
    for (size_t off = 0; off < bytes;) {
        size_t n = bytes - off;
        if (n > 262144) n = 262144;
        pthread_mutex_lock(&budget_mu);
        struct timespec until;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec += 30;
        while (staged > limit - n) {
            if (pthread_cond_timedwait(&available, &budget_mu, &until)) {
                pthread_mutex_unlock(&budget_mu);
                return 2;
            }
        }
        staged += n;
        pthread_mutex_unlock(&budget_mu);
        Op *op = create(H2D, n);
        if (!op) {
            refund(n);
            return 2;
        }
        op->buffer = (char *)dst + off;
        op->bytes = op->reserved = n;
        memcpy(op->staging, (const char *)src + off, n);
        if (enqueue(s, op, NULL)) return 2;
        off += n;
    }
    return 0;
}

int metaops_range(void *s, void *dst, const void *src, size_t bytes, int value) {
    Op *op = create(RANGE, 0);
    if (!op) return 2;
    op->buffer = dst;
    op->device_src = src;
    op->bytes = bytes;
    op->value = value;
    return enqueue(s, op, NULL);
}

// Reserve the copy in the FIFO so a later writer cannot overtake the host read.
int metaops_d2h(void *s, void *dst, const void *src, size_t bytes) {
    Op *op = create(D2H, 0);
    if (!op) return 2;
    op->buffer = dst;
    op->device_src = src;
    op->bytes = bytes;
    MetaOpsEventToken *snapshot = retain(op->done);
    int rc = enqueue(s, op, NULL);
    int result = status(snapshot, 1);
    return rc ? rc : result;
}

int metaops_submit(void *handle, Request desc, int grouped) {
    Request *r = malloc(sizeof(*r));
    if (!r) return 2;
    desc.comm = metaops_acquire(handle);
    if (!desc.comm) {
        free(r);
        return 2;
    }
    *r = desc;
    if (last)
        last->next = r;
    else
        batch = r;
    last = r;
    return grouped ? 0 : metaops_group_end();
}
void metaops_group_discard(void) {
    drop_requests(batch);
    batch = last = NULL;
}

// One arrival marker per distinct stream. Publish all markers and assign
// direction sequences in the same critical section, or publish none.
int metaops_group_end(void) {
    if (metaops_forked()) return 999;
    if (!batch) return 0;
    Group *g = calloc(1, sizeof(*g));
    Op *markers = NULL;
    if (!g) {
        metaops_group_discard();
        return 2;
    }
    pthread_mutex_lock(&registry);
    for (Request *r = batch; r; r = r->next) {
        MetaOpsStream *s = get_stream(r->stream);
        Op *p = markers;
        while (p && p->buffer != s)
            p = p->next;
        if (p) continue;
        if (!s || !(p = create(OP_NCCL_GROUP, 0))) {
            pthread_mutex_unlock(&registry);
            while (markers) {
                Op *next = markers->next;
                dispose(markers, CANCELLED);
                markers = next;
            }
            free(g);
            metaops_group_discard();
            return 2;
        }
        p->buffer = s;
        p->next = markers;
        markers = p;
        g->refs++;
    }
    g->items = batch;
    g->waiting = g->refs;
    for (Request *r = batch; r; r = r->next)
        metaops_sequence(r);
    batch = last = NULL;
    atomic_fetch_add(&outstanding, 1);
    while (markers) {
        Op *p = markers;
        markers = p->next;
        p->next = NULL;
        p->group = g;
        append(p->buffer, p);
    }
    pthread_mutex_unlock(&registry);
    metaops_notify();
    return 0;
}

static pthread_mutex_t jobs_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t work = PTHREAD_COND_INITIALIZER;
static Op *jobs, *tail;
static pthread_once_t worker_once = PTHREAD_ONCE_INIT;
static int worker_error;

static int execute(Op *op) {
    if (op->kind == RANGE) return metaops_apply_range(op->buffer, op->device_src, op->bytes, op->value);
    if (op->kind == D2H) return metaops_apply_d2h(op->buffer, op->device_src, op->bytes);
    return op->run(op->buffer);
}
static void *worker(void *unused) {
    (void)unused;
    pthread_setname_np(pthread_self(), "metaops-ctrl");
    for (;;) {
        pthread_mutex_lock(&jobs_mu);
        while (!jobs)
            pthread_cond_wait(&work, &jobs_mu);
        Op *op = jobs;
        jobs = op->job_next;
        if (!jobs) tail = NULL;
        pthread_mutex_unlock(&jobs_mu);
        int rc = execute(op);
        atomic_store(&op->worker, rc ? FAILED : SUCCESS);
        metaops_notify();
    }
    return NULL;
}
static void spawn_worker(void) {
    pthread_t id;
    worker_error = pthread_create(&id, NULL, worker, NULL);
    if (!worker_error) pthread_detach(id);
}
int metaops_kernel(void *handle, int (*run)(void *), void *data) {
    Op *op = create(OP_KERNEL_CTRL, 0);
    if (!op) {
        free(data);
        return 2;
    }
    op->buffer = data;
    op->run = run;
    pthread_mutex_lock(&registry);
    MetaOpsStream *s = get_stream(handle);
    if (!s) {
        pthread_mutex_unlock(&registry);
        dispose(op, CANCELLED);
        return 2;
    }
    int fast = !s->head && !s->error;
    op->arrived = fast;
    append(s, op);
    pthread_mutex_unlock(&registry);
    int rc = 0;
    if (fast) {
        rc = run(data);
        atomic_store(&op->worker, rc ? FAILED : SUCCESS);
    }
    metaops_notify();
    return rc;
}

static int advance(Op *op, int error) {
    switch (op->kind) {
    case FREE_ASYNC:
        metaops_free_now(op->buffer);
        return SUCCESS;
    case COMPUTE:
    case RECORD:
        return SUCCESS;
    case WAIT:
        return op->dep ? atomic_load(&op->dep->state) : SUCCESS;

    case H2D:
        return metaops_apply_h2d(op->buffer, op->staging, op->bytes) ? FAILED : SUCCESS;
    case RANGE:
    case D2H:
    case OP_KERNEL_CTRL:
        if (!op->arrived) {
            pthread_once(&worker_once, spawn_worker);
            if (worker_error) return FAILED;
            op->arrived = 1;
            pthread_mutex_lock(&jobs_mu);
            if (tail)
                tail->job_next = op;
            else
                jobs = op;
            tail = op;
            pthread_cond_signal(&work);
            pthread_mutex_unlock(&jobs_mu);
        }
        return atomic_load(&op->worker);
    case OP_NCCL_GROUP: {
        Group *g = op->group;
        if (!g->result) {
            for (Request *r = g->items; r; r = r->next)
                if (error || metaops_failed(r->comm)) g->result = FAILED;
            if (g->result == FAILED)
                for (Request *r = g->items; r; r = r->next)
                    metaops_fail_group(r->comm);
        }
        if (!op->arrived) {
            op->arrived = 1;
            g->ready = fmax(g->ready, op->ready);
            g->waiting--;
        }
        if (g->result || g->waiting) return g->result;
        int all = 1;
        for (Request *r = g->items; r; r = r->next) {
            if (!r->done) {
                r->ready = g->ready;
                r->done = metaops_transfer(r);
                if (r->done > 0) {
                    g->finish = fmax(g->finish, r->finish);
                    emit(op->ctx,
                         r->kind == SEND   ? "Send"
                         : r->kind == RECV ? "Recv"
                                           : "Collective",
                         (uintptr_t)r->stream, r->start, r->finish, r->bytes, 0,
                         r->remote ? "RDMA" : "NVLink", r);
                }
            }
            if (r->done < 0) {
                for (Request *other = g->items; other; other = other->next)
                    metaops_fail_group(other->comm);
                return g->result = FAILED;
            }
            if (!r->done) all = 0;
        }
        return g->result = all ? SUCCESS : PENDING;
    }
    }
    return FAILED;
}
int metaops_progress_once(void) {
    int changed = 0;
    pthread_mutex_lock(&registry);
    for (MetaOpsStream *s = streams; s; s = s->next) {
        Op *op = s->head;
        if (!op) continue;
        pthread_mutex_unlock(&registry);
        op->ready = fmax(op->ready, s->tail_us);
        if (s->error && op->kind == FREE_ASYNC) metaops_free_now(op->buffer);
        int state = s->error && !op->group ? FAILED : advance(op, s->error);
        pthread_mutex_lock(&registry);
        if (state == PENDING) continue;
        if (op->dep && state == SUCCESS) op->ready = fmax(op->ready, op->dep->finish_us);
        double end = op->ready + op->duration;
        if (op->group) end = fmax(end, op->group->finish);
        op->done->finish_us = s->tail_us = end;
        if (state != SUCCESS || op->kind == COMPUTE)
            emit(op->ctx, state != SUCCESS ? "Error" : "Compute", (uintptr_t)s->handle, op->ready, end, 0,
                 state != SUCCESS, "device", NULL);
        if (!s->error && state != SUCCESS)
            fprintf(stderr, "metaops FIFO failed kind=%d bytes=%zu stream=%p\n", op->kind, op->bytes,
                    s->handle);
        s->error = state != SUCCESS;
        s->head = op->next;
        if (!s->head) s->tail = NULL;

        // Avoid freeing staging buffers and request state under registry.
        // Publish terminal status before a host can observe the empty FIFO.
        finish(op->done, state);
        pthread_mutex_unlock(&registry);
        dispose(op, state);
        pthread_mutex_lock(&registry);
        changed = 1;
    }
    MetaOpsStream **link = &streams;
    while (*link) {
        MetaOpsStream *s = *link;
        if (s->retired && !s->head) {
            *link = s->next;
            free(s->handle);
            free(s);
        } else
            link = &s->next;
    }
    pthread_mutex_unlock(&registry);
    return changed;
}

int metaops_free_async(void *stream, void *ptr) {
    Op *op = create(FREE_ASYNC, 0);
    if (!op) return 2;
    op->buffer = ptr;
    return enqueue(stream, op, NULL);
}

int metaops_cuda_h2d_tensor(void *dst, size_t bytes, void *stream) {
    if (!metaops_tcp_enabled() || !dst) return 1;
    return metaops_range(stream, dst, NULL, bytes, -1);
}

int metaops_cuda_compute(void *stream, double duration) {
    if (!metaops_tcp_enabled() || !isfinite(duration) || duration < 0) return 1;
    Op *op = create(COMPUTE, 0);
    if (!op) return 2;
    op->duration = duration;
    return enqueue(stream, op, NULL);
}
