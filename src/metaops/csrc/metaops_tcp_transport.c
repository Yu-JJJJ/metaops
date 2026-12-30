#define _GNU_SOURCE
#include "metaops_tcp_transport.h"
#include "metaops_cuda.h"
#include "metaops_async_engine.h"
#include <arpa/inet.h>
#include <endian.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/random.h>
#include <unistd.h>

#include <time.h>
#include <inttypes.h>
enum {
    MAGIC = 0x4d4f5033,
    JOIN = 1,
    TABLE,
    HELLO,
    READY,
    DESC,
    GRANT,
    DATA,
    ACK,
    VOTE,
    PULL,
    PART,
    RECEIPT,
    ABORT,
    SPLIT,
    MATCH,
    OFFER,
    BYE
};
enum { CHUNK = 256 * 1024, PAYLOAD_LIMIT = 64 * 1024 * 1024, URGENT_LIMIT = 65536, EARLY_LIMIT = 4096 };
typedef struct {
    uint32_t magic, addr;
    uint16_t port, version;
    int32_t global_rank;
    uint64_t process_incarnation, job_epoch, comm_uid;
} Endpoint;
_Static_assert(sizeof(Endpoint) <= 128, "UID");
// Homogeneous Linux ranks. All header words are converted at socket boundaries.
typedef struct {
    uint64_t magic, epoch, inc, uid, gen, type, src, dst, seq, total_bytes, chunk_offset, chunk_len, mode,
        signature;
    double ready, budget;
} Header;
_Static_assert(sizeof(Header) == 16 * sizeof(uint64_t), "unexpected frame layout");
typedef struct Frame {
    struct Frame *next;
    Header h;
    unsigned char data[];
} Frame;
typedef struct {
    Frame *first, *last;
} Queue;
typedef struct Link {
    struct Link *next;
    int fd, connecting, bootstrap, closing, ready;
    uint64_t peer;
    Queue urgent, descriptors, normal;
    Frame *tx, *rx;
    Header head;
    size_t sent, received;
} Link;
typedef struct {
    Endpoint endpoint;
    Link *registration, *link;
    uint64_t submitted[2], published, consumed;
    unsigned inflight;
    int bye;
} Peer;
typedef struct {
    int color, key, parent;
    Endpoint endpoint;
} Member;
typedef struct {
    uint64_t round, start;
    atomic_int done;
    int sent;
    Member members[];
} Exchange;
struct MetaOpsComm {
    _Atomic(struct MetaOpsComm *) next;
    void *handle;
    uint64_t init_id, created, split_round;
    _Atomic(Exchange *) exchange;
    atomic_int active;
    Endpoint root, self;
    int rank, n, started, announced;
    atomic_int failed, closing;
    atomic_uint pending;
    uint64_t submitted, generation;
    Queue inbox;
    Peer *peers;
};
static pthread_once_t once = PTHREAD_ONCE_INIT;
static int ep = -1, wake = -1, listener = -1, start_error = 1;
static Endpoint local;
static pid_t owner;
static unsigned credits, timeout_ms;
static _Atomic(MetaOpsComm *) comms;
static Link *links;
static pthread_mutex_t writers = PTHREAD_MUTEX_INITIALIZER;
static atomic_uint readers;
static uintptr_t next_handle = 4096;
static atomic_int ready_links;
static unsigned virtual_width;

// Serialize descriptor creation/retirement with fork, including nested forks.
static pthread_mutex_t fd_mu = PTHREAD_MUTEX_INITIALIZER;
static int descriptors[65536];
static volatile sig_atomic_t invalid;
static void prepare(void) {
    pthread_mutex_lock(&fd_mu);
}
static void parent(void) {
    pthread_mutex_unlock(&fd_mu);
}
static void child(void) {
    invalid = 1;
    for (size_t i = 0; i < sizeof(descriptors) / sizeof(*descriptors); ++i)
        if (descriptors[i]) {
            close(descriptors[i] - 1);
            descriptors[i] = 0;
        }
    metaops_clock_child();
    pthread_mutex_unlock(&fd_mu);
}
int metaops_forked(void) {
    return invalid;
}
static int track(int fd) {
    if (fd >= 0) {
        for (size_t i = 0; i < sizeof(descriptors) / sizeof(*descriptors); ++i)
            if (!descriptors[i]) {
                descriptors[i] = fd + 1;
                return fd;
            }
        close(fd);
        errno = EMFILE;
    }
    return -1;
}
static void untrack(int fd) {
    prepare();
    for (size_t i = 0; i < sizeof(descriptors) / sizeof(*descriptors); ++i)
        if (descriptors[i] == fd + 1) {
            descriptors[i] = 0;
            close(fd);
            break;
        }
    parent();
}
static int accept_client(void) {
    prepare();
    int fd;
    do {
        fd = accept4(listener, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    fd = track(fd);
    parent();
    return fd;
}
int metaops_open_trace(const char *path) {
    if (metaops_start()) return -1;
    prepare();
    int fd = track(open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666));
    parent();
    return fd;
}
static size_t queued, urgent_count, desc_count, scratch, early, granted;
static int changed, booting;
// Written by progress only. Tests and diagnostics may snapshot concurrently.
static atomic_size_t peak_desc, peak_tx, peak_rx, peak_scratch;
static void peak(atomic_size_t *high, size_t value) {
    if (value > atomic_load(high)) atomic_store(high, value);
}
void metaops_cuda_tcp_peaks(size_t out[4]) {
    out[0] = atomic_load(&peak_desc);
    out[1] = atomic_load(&peak_tx);
    out[2] = atomic_load(&peak_rx);
    out[3] = atomic_load(&peak_scratch);
}

static unsigned setting(const char *name, unsigned fallback) {
    const char *v = getenv(name);
    long n = v ? strtol(v, NULL, 10) : 0;
    return n > 0 && n <= 1000000 ? (unsigned)n : fallback;
}
#include "metaops_network.h"
static uint64_t millis(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}
static int watch(int sock, uint32_t mask) {
    struct epoll_event ev = {.events = mask, .data.fd = sock};
    return epoll_ctl(ep, EPOLL_CTL_ADD, sock, &ev);
}
static void push(Queue *q, Frame *f) {
    if (q->last)
        q->last->next = f;
    else
        q->first = f;
    q->last = f;
    f->next = NULL;
}
static Frame *pop(Queue *q) {
    Frame *f = q->first;
    if (f && !(q->first = f->next)) q->last = NULL;
    return f;
}
static Frame *take(Queue *q, int type, int src, uint64_t seq) {
    Frame *prev = NULL;
    for (Frame *f = q->first; f; prev = f, f = f->next) {
        if (f->h.type != (unsigned)type || f->h.src != (unsigned)src || f->h.seq != seq) continue;
        if (prev)
            prev->next = f->next;
        else
            q->first = f->next;
        if (q->last == f) q->last = prev;
        changed = 1;
        return f;
    }
    return NULL;
}
static int fail(MetaOpsComm *c, const char *reason) {
    if (!atomic_exchange(&c->failed, 1))
        fprintf(stderr,
                "{\"component\":\"metaops_tcp\",\"state\":\"FAILED\",\"rank\":%d,\"comm_uid\":\"%016" PRIx64
                "\",\"reason\":\"%s\"}\n",
                c->rank, c->root.comm_uid, reason);
    changed = 1;
    return -1;
}
static Header header(MetaOpsComm *c, int type, int peer) {
    return (Header){.magic = MAGIC,
                    .epoch = local.job_epoch,
                    .inc = local.process_incarnation,
                    .uid = c ? c->root.comm_uid : 0,
                    .gen = c ? c->generation : 1,
                    .type = type,
                    .src = c ? c->rank : 0,
                    .dst = peer};
}
static void convert(Header *h) {
    uint64_t a[sizeof(*h) / 8];
    memcpy(a, h, sizeof(a));
    for (size_t i = 0; i < sizeof(a) / 8; i++)
        a[i] = htobe64(a[i]);
    memcpy(h, a, sizeof(a));
}
static int queue(Link *l, Header h, const void *data, size_t n) {
    if (!l || l->fd < 0 || n > CHUNK) return -1;
    if (h.type >= DESC && !l->ready) return 0;
    int bulk = h.type == DATA || h.type == PART;
    if (bulk && queued + n + sizeof(Frame) > PAYLOAD_LIMIT) return 0;
    int desc = h.type == DESC;
    if (desc && desc_count >= URGENT_LIMIT) return 0;
    if (!bulk && !desc && urgent_count >= URGENT_LIMIT) return 0;
    Frame *f = malloc(sizeof(*f) + n);
    if (!f) return -1;
    h.chunk_len = n;
    f->h = h;
    if (n && (bulk ? metaops_read_control(f->data, data, n) : (memcpy(f->data, data, n), 0))) {
        free(f);
        return -1;
    }
    if (bulk)
        queued += n + sizeof(Frame);
    else if (desc)
        desc_count++;
    else
        urgent_count++;
    peak(&peak_tx, queued);
    convert(&f->h);
    push(bulk ? &l->normal : desc ? &l->descriptors : &l->urgent, f);
    changed = 1;
    return 1;
}
static void sent(Frame *f) {
    convert(&f->h);
    if (f->h.type == DATA || f->h.type == PART)
        queued -= sizeof(Frame) + f->h.chunk_len;
    else if (f->h.type == DESC)
        desc_count--;
    else
        urgent_count--;
    free(f);
}
static Link *open_link(int fd, const Endpoint *e, int boot) {
    int connecting = 0;
    if (e) {
        prepare();
        fd = track(socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
        parent();
        if (fd < 0) return NULL;
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = e->port, .sin_addr.s_addr = e->addr};
        if (connect(fd, (struct sockaddr *)&a, sizeof(a)) < 0) {
            if (errno != EINPROGRESS) {
                untrack(fd);
                return NULL;
            }
            connecting = 1;
        }
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    Link *l = calloc(1, sizeof(*l));
    if (!l || watch(fd, EPOLLIN | EPOLLOUT | EPOLLRDHUP | EPOLLET)) {
        free(l);
        untrack(fd);
        return NULL;
    }
    l->fd = fd;
    l->connecting = connecting;
    l->bootstrap = boot;
    if (e) l->peer = e->process_incarnation;
    l->next = links;
    links = l;
    return l;
}
static void disconnect(Link *l) {
    untrack(l->fd);
    if (l->ready) atomic_fetch_sub(&ready_links, 1);
    l->fd = -1;
    if (l->tx) sent(l->tx);
    Frame *f;
    while ((f = pop(&l->urgent)))
        sent(f);
    while ((f = pop(&l->descriptors)))
        sent(f);
    while ((f = pop(&l->normal)))
        sent(f);
    int partial = l->received || l->rx;
    free(l->rx);
    for (MetaOpsComm *c = atomic_load(&comms); c; c = c->next)
        for (int i = 0; c->peers && i < c->n; i++) {
            Peer *p = &c->peers[i];
            if (p->registration == l) {
                p->registration = NULL;
                if (!c->active) fail(c, "bootstrap_eof");
            }
            if (p->link == l) {
                p->link = NULL;
                if (!p->bye && (!atomic_load(&c->closing) || atomic_load(&c->pending)))
                    fail(c, partial ? "partial_frame_eof" : "peer_eof");
            }
        }
}
static Link *find_link(uint64_t peer) {
    for (Link *l = links; l; l = l->next)
        if (l->fd >= 0 && !l->bootstrap && l->peer == peer) return l;
    return NULL;
}
// JOIN sockets are one-shot and never carry business frames. Only the lower
// incarnation may initiate a pool connection, independent of Comm rank.
static void bootstrap(MetaOpsComm *c) {
    int root = c->root.process_incarnation == local.process_incarnation;
    if (!c->started) {
        c->started = 1;
        if (!root) {
            Link *l = open_link(-1, &c->root, 1);
            c->peers[c->rank].registration = l;
            Header h = header(c, JOIN, 0);
            h.total_bytes = c->n;
            h.signature = c->init_id;
            if (queue(l, h, &c->peers[c->rank].endpoint, sizeof(local)) != 1) {
                fail(c, "join");
                return;
            }
        }
    }
    if (!c->active) {
        booting = 1;
        if (!root) return;
        for (int i = 0; i < c->n; i++)
            if (!c->peers[i].endpoint.process_incarnation) return;
        Endpoint *table = calloc((unsigned)c->n, sizeof(*table));
        if (!table) {
            fail(c, "bootstrap_memory");
            return;
        }
        for (int i = 0; i < c->n; i++)
            table[i] = c->peers[i].endpoint;
        for (int i = 0; i < c->n; i++)
            if (i != c->rank) {
                Link *l = c->peers[i].registration;
                if (queue(l, header(c, TABLE, i), table, c->n * sizeof(*table)) != 1) {
                    fail(c, "table");
                    break;
                }
                l->closing = 1;
            }
        free(table);
        c->active = 1;
    }
    for (int i = 0; i < c->n; i++) {
        Peer *p = &c->peers[i];
        if (i == c->rank || p->link || p->bye) continue;
        uint64_t id = p->endpoint.process_incarnation;
        p->link = find_link(id);
        if (!p->link && local.process_incarnation < id) {
            p->link = open_link(-1, &p->endpoint, 0);
            if (queue(p->link, header(NULL, HELLO, 0), NULL, 0) != 1) fail(c, "dial");
        }
    }
}
static int route(Link *l, Frame *f) {
    Header h = f->h;
    if (h.type == HELLO) {
        if (l->peer || h.inc >= local.process_incarnation || find_link(h.inc)) return -1;
        l->peer = h.inc;
        if (queue(l, header(NULL, READY, 0), NULL, 0) != 1) return -1;
        l->ready = 1;
        atomic_fetch_add(&ready_links, 1);
    } else if (h.type == READY) {
        if (h.inc != l->peer || l->bootstrap || l->ready) return -1;
        l->ready = 1;
        atomic_fetch_add(&ready_links, 1);
    } else {
        MetaOpsComm *c = atomic_load(&comms);
        while (c && (c->root.comm_uid != h.uid || c->generation != h.gen))
            c = c->next;
        // Only JOIN can precede publication: TABLE requires a local JOIN.
        if (!c && h.type != JOIN) {
            free(f);
            return 1;
        }
        if (!c || (h.type >= DESC && !c->active && !c->announced)) return 0;
        if (c->announced) {
            if (h.type == JOIN) l->closing = 1;
            free(f);
            return 1;
        }
        if (h.src >= (unsigned)c->n) return -1;
        Peer *p = &c->peers[h.src];
        if (h.type == JOIN) {
            if (h.signature != c->init_id || h.total_bytes != (unsigned)c->n)
                return fail(c, "init_id_mismatch");
            if (l->peer || p->endpoint.process_incarnation || h.chunk_len != sizeof(Endpoint)) return -1;
            memcpy(&p->endpoint, f->data, sizeof(Endpoint));
            if (p->endpoint.process_incarnation != h.inc) return -1;
            l->bootstrap = 1;
            l->peer = h.inc;
            p->registration = l;
        } else if (h.type == TABLE) {
            if (!l->bootstrap || h.inc != c->root.process_incarnation ||
                h.chunk_len != c->n * sizeof(Endpoint))
                return -1;
            for (int i = 0; i < c->n; i++)
                memcpy(&c->peers[i].endpoint, f->data + i * sizeof(Endpoint), sizeof(Endpoint));
            c->active = 1;
            l->closing = 1;
        } else {
            if (!l->ready || l->peer != h.inc || p->endpoint.process_incarnation != h.inc ||
                h.dst != (unsigned)c->rank)
                return -1;
            p->link = l;
            if (h.type == BYE)
                p->bye = 1;
            else if (h.type == ABORT)
                fail(c, "remote_abort");
            else if (!atomic_load(&c->failed)) {
                push(&c->inbox, f);
                return 1;
            }
        }
    }
    free(f);
    return 1;
}
// Keep incomplete registrations off the socket read path so they cannot
// block READY or traffic on an older communicator sharing this link.
typedef struct Arrival {
    Link *link;
    Frame *frame;
    struct Arrival *next;
} Arrival;
static Arrival *arrivals;
static int receive(Link *l) {
    size_t size = sizeof(Header);
    char *buf = (char *)&l->head;
    if (l->rx) {
        size = l->head.chunk_len;
        buf = (char *)l->rx->data;
    }
    ssize_t n = recv(l->fd, buf + l->received, size - l->received, 0);
    if (n < 0 && errno == EINTR) {
        changed = 1;
        return 0;
    }
    if (n < 0 && errno == EAGAIN) return 0;
    if (n <= 0) return -1;
    changed = 1;
    l->received += n;
    if (l->received != size) return 0;
    l->received = 0;
    if (!l->rx) {
        Header *h = &l->head;
        convert(h);
        if (h->type >= DESC && !l->ready) return -1;
        if ((h->type == DATA || h->type == PART) && (!h->chunk_len || h->chunk_offset > h->total_bytes ||
                                                     h->chunk_len > h->total_bytes - h->chunk_offset))
            return -1;
        if (h->chunk_len && h->type != DATA && h->type != PART && h->type != JOIN && h->type != TABLE &&
            h->type != SPLIT)
            return -1;
        if (h->magic != MAGIC || h->epoch != local.job_epoch || !h->gen || h->chunk_len > CHUNK ||
            h->type > BYE)
            return -1;
        l->rx = malloc(sizeof(Frame) + h->chunk_len);
        if (!l->rx) return -1;
        l->rx->h = *h;
        if (h->chunk_len) return 0;
    }
    Frame *f = l->rx;
    int rc = route(l, f);
    if (rc < 0) return -1;
    if (!rc) {
        if (early >= EARLY_LIMIT || f->h.chunk_len > sizeof(Member)) return -1;
        Arrival *a = malloc(sizeof(*a));
        if (!a) return -1;
        *a = (Arrival){l, f, arrivals};
        arrivals = a;
        early++;
    }
    l->rx = NULL;
    return 0;
}
static int transmit(Link *l) {
    if (!l->tx) l->tx = pop(&l->urgent);
    if (!l->tx) l->tx = pop(&l->descriptors);
    if (!l->tx) l->tx = pop(&l->normal);
    if (!l->tx) return l->closing ? -1 : 0;
    size_t size = sizeof(Header) + be64toh(l->tx->h.chunk_len);
    ssize_t n = send(l->fd, (char *)&l->tx->h + l->sent, size - l->sent, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) {
        changed = 1;
        return 0;
    }
    if (n < 0 && errno == EAGAIN) return 0;
    if (n <= 0) return -1;
    changed = 1;
    l->sent += n;
    if (l->sent == size) {
        sent(l->tx);
        l->tx = NULL;
        l->sent = 0;
    }
    return 0;
}
static void advance_split(MetaOpsComm *c) {
    Exchange *x = atomic_load(&c->exchange);
    if (!x || atomic_load(&x->done)) return;
    if (millis() - x->start > timeout_ms) fail(c, "split_timeout");
    if (atomic_load(&c->failed)) {
        c->exchange = NULL;
        atomic_store(&x->done, -1);
        return;
    }
    if (!c->active) return;
    while (x->sent < c->n) {
        int i = x->sent;
        if (i != c->rank) {
            Link *l = c->peers[i].link;
            if (!l || !l->ready) return;
            Header h = header(c, SPLIT, i);
            h.seq = x->round;
            int rc = queue(l, h, &x->members[c->rank], sizeof(Member));
            if (!rc) return;
            if (rc < 0) {
                fail(c, "split_send");
                return;
            }
        }
        ++x->sent;
    }
    for (int i = 0; i < c->n; ++i) {
        Member *m = &x->members[i];
        if (m->endpoint.process_incarnation) continue;
        Frame *f = take(&c->inbox, SPLIT, i, x->round);
        if (!f) return;
        if (f->h.chunk_len == sizeof(*m)) memcpy(m, f->data, sizeof(*m));
        free(f);
        if (m->parent != i || memcmp(&m->endpoint, &c->peers[i].endpoint, sizeof(Endpoint))) {
            fail(c, "split_member");
            return;
        }
    }
    c->exchange = NULL;
    atomic_store(&x->done, 1);
}

// Readers of the public error API take no locks. Only progress unlinks
// entries, after all queued requests and host-side pins have retired.
static void reap(void) {
    pthread_mutex_lock(&writers);
    _Atomic(MetaOpsComm *) *slot = &comms;
    while (*slot) {
        MetaOpsComm *c = *slot;
        if (!c->announced || !c->closing || c->pending) {
            slot = &c->next;
            continue;
        }
        *slot = c->next;
        while (atomic_load(&readers))
            sched_yield();
        Frame *f;
        while ((f = pop(&c->inbox)))
            free(f);
        free(c->peers);
        free(c);
    }
    pthread_mutex_unlock(&writers);
}
static void tick(void) {
    booting = 0;
    for (MetaOpsComm *c = atomic_load(&comms); c; c = c->next) {
        if (c->announced) {
            advance_split(c);
            continue;
        }
        int closing = atomic_load(&c->closing) && !atomic_load(&c->pending);
        if (!closing && !c->active && millis() - c->created > timeout_ms) fail(c, "bootstrap_timeout");
        if (!closing && !atomic_load(&c->failed)) bootstrap(c);
        if (c->exchange) booting = 1;
        advance_split(c);
        if (atomic_load(&c->failed) || closing) {
            c->announced = 1;
            changed = 1;
            for (int i = 0; i < c->n; i++)
                if (i != c->rank && c->peers[i].link)
                    queue(c->peers[i].link, header(c, atomic_load(&c->failed) ? ABORT : BYE, i), NULL, 0);
            if (!c->active)
                for (int i = 0; i < c->n; ++i)
                    if (c->peers[i].registration) c->peers[i].registration->closing = 1;
        }
    }
    for (Arrival **a = &arrivals; *a;) {
        Arrival *v = *a;
        int rc = v->link->fd < 0 ? -1 : route(v->link, v->frame);
        if (!rc) {
            a = &v->next;
            continue;
        }
        if (rc < 0) {
            if (v->link->fd >= 0) disconnect(v->link);
            free(v->frame);
        }
        *a = v->next;
        free(v);
        early--;
        changed = 1;
    }
    for (Link **it = &links; *it;) {
        Link *l = *it;
        if (l->fd < 0) {
            *it = l->next;
            free(l);
            continue;
        }
        if (!l->connecting && (transmit(l) < 0 || (!l->closing && receive(l) < 0))) {
            disconnect(l);
            changed = 1;
        }
        it = &l->next;
    }
    reap();
    if (metaops_progress_once()) changed = 1;
}
static void *progress(void *unused) {
    (void)unused;
    pthread_setname_np(pthread_self(), "metaops-io");
    for (;;) {
        struct epoll_event ev[64];
        int n = epoll_wait(ep, ev, 64, changed ? 0 : (booting || metaops_p2p_busy()) ? 20 : -1);
        changed = 0;
        for (int i = 0; i < n; i++) {
            int fd = ev[i].data.fd;
            if (fd == wake) {
                uint64_t value;
                while (read(wake, &value, 8) < 0 && errno == EINTR) {
                }
            } else if (fd == listener) {
                int client;
                while ((client = accept_client()) >= 0)
                    open_link(client, NULL, 0);
            } else
                for (Link *l = links; l; l = l->next)
                    if (l->fd == fd && l->connecting) {
                        int error = 0;
                        socklen_t len = sizeof(error);
                        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &len) || error) disconnect(l);
                        l->connecting = 0;
                    }
        }
        tick();
    }
    return NULL;
}
static void init(void) {
    const char *bind_addr = getenv("METAOPS_BIND_ADDR"), *adv = getenv("METAOPS_ADVERTISE_ADDR");
    if (!bind_addr) bind_addr = "127.0.0.1";
    if (!adv) adv = bind_addr;
    struct sockaddr_in a = {.sin_family = AF_INET};
    socklen_t len = sizeof(a);
    owner = getpid();
    if (pthread_atfork(prepare, parent, child)) return;
    prepare();
    ep = track(epoll_create1(EPOLL_CLOEXEC));
    wake = track(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK));
    listener = track(socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    parent();
    virtual_width = setting("METAOPS_VIRTUAL_GPUS_PER_NODE", 8);
    if (network_init()) {
        fprintf(stderr, "invalid METAOPS network configuration\n");
        return;
    }
    const char *rank = getenv("RANK");
    if (!rank) rank = getenv("METAOPS_RANK");
    local.global_rank = rank ? atoi(rank) : -1;
    if (ep < 0 || wake < 0 || listener < 0 || inet_pton(AF_INET, bind_addr, &a.sin_addr) != 1 ||
        inet_pton(AF_INET, adv, &local.addr) != 1 || !local.addr ||
        bind(listener, (struct sockaddr *)&a, sizeof(a)) || listen(listener, 256) ||
        getsockname(listener, (struct sockaddr *)&a, &len) || watch(listener, EPOLLIN | EPOLLET) ||
        watch(wake, EPOLLIN) || getrandom(&local.process_incarnation, 8, 0) != 8)
        goto bad;
    local.port = a.sin_port;
    local.magic = MAGIC;
    local.version = 3;
    credits = setting("METAOPS_P2P_DESC_CREDITS", 64);
    timeout_ms = setting("METAOPS_TIMEOUT_MS", setting("METAOPS_NCCL_TIMEOUT_SEC", 30) * 1000);
    const char *epoch = getenv("METAOPS_JOB_EPOCH");
    local.job_epoch = epoch ? strtoull(epoch, NULL, 0) : 1;
    if (!epoch) {
        const char *run = getenv("METAOPS_RUN_ID");
        if (!run) run = getenv("TORCHELASTIC_RUN_ID");
        for (; run && *run; run++)
            local.job_epoch = (local.job_epoch ^ (unsigned char)*run) * 1099511628211ULL;
    }
    pthread_t thread;
    if (pthread_create(&thread, NULL, progress, NULL)) goto bad;
    pthread_detach(thread);
    start_error = 0;
    return;
bad:
    if (listener >= 0) untrack(listener);
    if (ep >= 0) untrack(ep);
    if (wake >= 0) untrack(wake);
}

int metaops_start(void) {
    if (invalid) return 1;
    pthread_once(&once, init);
    return start_error || owner != getpid();
}

void metaops_notify(void) {
    if (invalid) return;
    uint64_t one = 1;
    while (write(wake, &one, sizeof(one)) < 0 && errno == EINTR) {
    }
}

int metaops_uid(void *uid) {
    if (metaops_start()) return 2;
    Endpoint e = local;
    if (getrandom(&e.comm_uid, 8, 0) != 8) return 2;
    memset(uid, 0, 128);
    memcpy(uid, &e, sizeof(e));
    return 0;
}

static uint64_t digest(uint64_t h, const void *data, size_t bytes) {
    const unsigned char *p = data;
    while (bytes--)
        h = (h ^ *p++) * UINT64_C(1099511628211);
    return h;
}
static MetaOpsComm *lookup(void *handle) {
    for (MetaOpsComm *c = comms; c; c = c->next)
        if (c->handle == handle) return c;
    return NULL;
}
int metaops_failed(MetaOpsComm *c) {
    return !c || invalid || atomic_load(&c->failed);
}
int metaops_async_error(void *handle) {
    if (invalid) return 2;
    atomic_fetch_add(&readers, 1);
    int rc = metaops_failed(lookup(handle));
    atomic_fetch_sub(&readers, 1);
    return rc ? 2 : 0;
}
MetaOpsComm *metaops_acquire(void *handle) {
    if (invalid) return NULL;
    pthread_mutex_lock(&writers);
    MetaOpsComm *c = lookup(handle);
    if (metaops_failed(c) || c->closing)
        c = NULL;
    else
        atomic_fetch_add(&c->pending, 1);
    pthread_mutex_unlock(&writers);
    return c;
}
static void unpin(MetaOpsComm *c) {
    if (atomic_fetch_sub(&c->pending, 1) == 1) metaops_notify();
}
int metaops_info(void *handle, int *rank, int *size) {
    MetaOpsComm *c = metaops_acquire(handle);
    if (!c) return 4;
    if (rank) *rank = c->rank;
    if (size) *size = c->n;
    unpin(c);
    return 0;
}
int metaops_cuda_tcp_route(void *handle, int peer, int *global, int *node) {
    MetaOpsComm *c = metaops_acquire(handle);
    if (!c) return -1;
    int ok = c->active && peer >= 0 && peer < c->n && global && node;
    if (ok) {
        *global = c->peers[peer].endpoint.global_rank;
        *node = *global / virtual_width;
    }
    unpin(c);
    return ok ? 0 : -1;
}
int metaops_cuda_tcp_links(void) {
    return atomic_load(&ready_links);
}
int metaops_cuda_tcp_comms(void) {
    if (invalid) return -1;
    atomic_fetch_add(&readers, 1);
    int n = 0;
    for (MetaOpsComm *c = comms; c; c = c->next)
        ++n;
    atomic_fetch_sub(&readers, 1);
    return n;
}
void metaops_close(void *handle, int aborting) {
    if (invalid) return;
    pthread_mutex_lock(&writers);
    MetaOpsComm *c = lookup(handle);
    if (c) {
        if (aborting && !atomic_exchange(&c->failed, 1) && c->pending)
            fprintf(stderr,
                    "{\"component\":\"metaops_tcp\",\"state\":\"FAILED\","
                    "\"rank\":%d,\"comm_uid\":\"%016" PRIx64 "\",\"reason\":\"local_abort\"}\n",
                    c->rank, c->root.comm_uid);
        atomic_store(&c->closing, 1);
    }
    pthread_mutex_unlock(&writers);
    metaops_notify();
}
void metaops_fail_group(MetaOpsComm *c) {
    fail(c, "group_dependency");
}

static void *publish(Endpoint root, int rank, int n, uint64_t init_id, int wait, Endpoint self) {
    MetaOpsComm *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->peers = calloc(n, sizeof(Peer));
    if (!c->peers) {
        free(c);
        return NULL;
    }
    c->rank = rank;
    c->n = n;
    c->root = root;
    c->self = self;
    c->init_id = init_id;
    c->created = millis();
    c->peers[rank].endpoint = self;
    c->pending = wait;
    pthread_mutex_lock(&writers);
    void *handle = c->handle = (void *)++next_handle;
    c->generation = 1;
    c->next = comms;
    for (MetaOpsComm *old = c->next; old; old = old->next)
        if (old->root.comm_uid == root.comm_uid) {
            c->generation = old->generation + 1;
            break;
        }
    comms = c;
    pthread_mutex_unlock(&writers);
    metaops_notify();
    if (wait) {
        while (!c->active && !c->failed)
            usleep(200);
        if (c->failed) {
            metaops_close(handle, 1);
            handle = NULL;
        }
        unpin(c);
    }
    return handle;
}

void *metaops_connect(const void *ids, int rank, int n, int count) {
    if (!ids || metaops_start() || n <= 0 || rank < 0 || rank >= n || (size_t)n > CHUNK / sizeof(Endpoint) ||
        count < 0 || count > n)
        return NULL;
    Endpoint root, self = local;
    if (self.global_rank < 0) self.global_rank = rank;
    uint64_t id = 0;
    if (count) {
        size_t bytes = (size_t)count * 128;
        unsigned char *copy = malloc(bytes);
        if (!copy) return NULL;
        memcpy(copy, ids, bytes);
        memcpy(&root, copy, sizeof(root));
        id = digest(UINT64_C(14695981039346656037), copy, bytes);
        id = digest(digest(id, &count, sizeof(count)), &n, sizeof(n));
        free(copy);
        if (getenv("METAOPS_TCP_TRACE"))
            fprintf(stderr, "scalable rank=%d nId=%d init_id=%016" PRIx64 "\n", rank, count, id);
    } else
        memcpy(&root, ids, sizeof(root));
    if (root.magic != MAGIC || root.version != 3 || root.job_epoch != local.job_epoch) return NULL;
    return publish(root, rank, n, id, count != 0, self);
}
static int compare_members(const void *left, const void *right) {
    const Member *a = left, *b = right;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    return a->parent - b->parent;
}
int metaops_split(void *handle, int color, int key, void **out) {
    if (!out) return 4;
    *out = NULL;
    MetaOpsComm *c = metaops_acquire(handle);
    if (!c) return 4;
    Exchange *x = calloc(1, sizeof(*x) + sizeof(Member) * c->n);
    int rc = 2;
    if (!x) goto done;
    pthread_mutex_lock(&writers);
    if (c->exchange || c->failed) {
        pthread_mutex_unlock(&writers);
        goto done;
    }
    x->round = ++c->split_round;
    x->start = millis();
    Endpoint self = c->self;
    x->members[c->rank] = (Member){color, key, c->rank, self};
    c->exchange = x;
    pthread_mutex_unlock(&writers);
    metaops_notify();
    while (!x->done)
        usleep(200);
    if (x->done < 0) goto done;
    rc = 0;
    if (color >= 0) {
        int n = 0, rank = 0;
        for (int i = 0; i < c->n; ++i)
            if (x->members[i].color == color) x->members[n++] = x->members[i];
        qsort(x->members, n, sizeof(Member), compare_members);
        while (x->members[rank].parent != c->rank)
            ++rank;
        Endpoint root = x->members[0].endpoint;
        uint64_t uid = digest(c->root.comm_uid, &x->round, sizeof(x->round));
        root.comm_uid = digest(uid, &color, sizeof(color));
        *out = publish(root, rank, n, root.comm_uid, 1, self);
        if (!*out) rc = 2;
    }
done:
    free(x);
    unpin(c);
    return rc;
}
void metaops_sequence(Request *r) {
    MetaOpsComm *c = r->comm;
    r->seq = r->kind <= RECV ? ++c->peers[r->peer].submitted[r->kind] : ++c->submitted;
}
typedef struct {
    uint64_t start;
    int posted, mode, matched, voted, timing;
    double maximum;
    size_t offset, allocated, grants;
    unsigned char *slots;
    unsigned char flags[];
} State;
void metaops_retire(Request *r) {
    unpin(r->comm);
    State *s = r->state;
    // Host-side group cancellation can retire unpublished requests. Only
    // progress creates transfer state and may touch the NIC reservations.
    if (s) {
        granted -= s->grants;
        scratch -= s->allocated;
        free(s->slots);
        free(s);
    }
}
static Header message(Request *r, int type, int dst) {
    Header h = header(r->comm, type, dst);
    h.ready = r->ready;
    h.budget = nic_ready(r);
    if (type == ACK) h.budget = r->start;
    h.seq = r->seq;
    h.total_bytes = r->bytes;
    h.chunk_offset = ((State *)r->state)->offset;
    h.signature =
        r->dtype | ((uint64_t)(r->kind <= RECV ? 0 : r->kind) << 8) | ((uint64_t)r->reduction << 16);
    if (r->kind > RECV) h.signature |= (uint64_t)r->peer << 32;
    return h;
}
static int post(Request *r, int type, int i, int mode, const void *data, size_t n) {
    Header h = message(r, type, i);
    h.mode = mode;
    int pull = type == GRANT || type == PULL;
    if (pull && granted >= PAYLOAD_LIMIT / CHUNK) return 0;
    int rc = queue(r->comm->peers[i].link, h, data, n);
    if (rc == 1 && pull) {
        granted++;
        peak(&peak_rx, granted * CHUNK);
        ((State *)r->state)->grants++;
    }
    return rc;
}
// Small floating AllReduce vectors (e.g. loss and token count) can mix
// virtual and real elements. Bits 2..30 of the vote identify real lanes.
// Every member must agree before any destination is changed.
static int mixed_vote(Request *r) {
    size_t width = r->dtype == 8 ? 8 : r->dtype == 7 ? 4 : 2;
    if (r->bytes / width > 29) return -1;
    int mask = 0;
    for (size_t off = 0; off < r->bytes; off += width) {
        int lane = metaops_control((const char *)r->src + off, width, r->dtype);
        if (lane < 0) return -1;
        if (lane) mask |= 4 << (off / width);
    }
    return mask ? mask : -1;
}
static size_t chunk(Request *r) {
    State *s = r->state;
    if (r->kind == ALLREDUCE && s->mode >= 4) return r->dtype == 8 ? 8 : r->dtype == 7 ? 4 : 2;
    size_t left = r->bytes - s->offset;
    size_t limit = CHUNK;
    if (r->kind > RECV) {
        // Leave capacity for concurrent collectives on other streams. The
        // endpoint table bound guarantees at least one aligned element.
        size_t share = (PAYLOAD_LIMIT / 4) / (size_t)(r->comm->n + 1);
        if (share < limit) limit = share < 8 ? 8 : share & ~(size_t)7;
    }
    return left > limit ? limit : left;
}
static int p2p(Request *r, State *s) {
    MetaOpsComm *c = r->comm;
    int i = r->peer;
    Peer *p = &c->peers[i];
    if (!p->link || !p->link->ready) return 0;
    if (r->kind == SEND) {
        if (!s->posted) {
            if (p->published + 1 != r->seq || p->inflight >= credits) return 0;
            s->mode = metaops_control(r->src, r->bytes, r->dtype);
            if (s->mode == -2) s->mode = 0; // torch.empty has no control bytes
            if (getenv("METAOPS_TCP_TRACE"))
                fprintf(stderr, "rank=%d kind=%d seq=%lu src=%p dst=%p bytes=%zu mode=%d\n", c->rank, r->kind,
                        r->seq, r->src, r->dst, r->bytes, s->mode);
            if (s->mode < 0) return fail(c, "missing or conflicting control source");
            int rc = post(r, DESC, i, s->mode, NULL, 0);
            if (rc != 1) return rc;
            s->posted = 1;
            p->published++;
            p->inflight++;
            peak(&peak_desc, p->inflight);
        }
        // Publish every descriptor before reserving TX. A missing receive
        // must never block unrelated sends, even inside one coalesced group.
        if (r->remote && s->timing < 2) {
            if (!s->timing) {
                Frame *match = take(&c->inbox, MATCH, i, r->seq);
                if (!match) return 0;
                free(match);
                s->timing = 1;
            }
            int sent = post(r, OFFER, i, 0, NULL, 0);
            if (sent != 1) return sent;
            s->timing = 2;
        }
        Frame *ack = take(&c->inbox, ACK, i, r->seq);
        // The terminal ACK doubles as the per-direction CREDIT_RETURN.
        if (ack) {
            settle(r, ack->h.budget);
            free(ack);
            p->inflight--;
            return 1;
        }
        if (!s->matched) {
            Frame *grant = take(&c->inbox, GRANT, i, r->seq);
            if (!grant) return 0;
            int ok = grant->h.chunk_offset == s->offset;
            free(grant);
            if (!ok) return -1;
            s->matched = 1;
        }
        size_t n = chunk(r);
        int rc = post(r, DATA, i, 0, (const char *)r->src + s->offset, n);
        if (rc == 1) {
            s->offset += n;
            s->matched = 0;
        }
        return rc < 0 ? -1 : 0;
    }
    if (p->consumed + 1 != r->seq) return 0;
    if (!s->posted) {
        Frame *desc = take(&c->inbox, DESC, i, r->seq);
        if (!desc) return 0;
        Header h = desc->h;
        free(desc);
        if (h.total_bytes != r->bytes || h.signature != (unsigned)r->dtype) return -1;
        s->maximum = fmax(h.ready, h.budget);
        s->mode = h.mode;
        s->posted = 1;
        if (!s->mode && r->bytes && metaops_apply_range(r->dst, NULL, r->bytes, -1)) return -1;
    }
    if (s->timing < 2) {
        if (r->remote) {
            if (!s->timing) {
                int sent = post(r, MATCH, i, 0, NULL, 0);
                if (sent != 1) return sent;
                s->timing = 1;
            }
            Frame *offer = take(&c->inbox, OFFER, i, r->seq);
            if (!offer) return 0;
            s->maximum = fmax(offer->h.ready, fmax(offer->h.budget, rx_free_us));
            free(offer);
        }
        settle(r, eager ? s->maximum : fmax(r->ready, s->maximum));
        s->timing = 2;
    }
    if (s->mode && s->offset < r->bytes) {
        if (!s->matched) {
            int rc = post(r, GRANT, i, 0, NULL, 0);
            if (rc != 1) return rc;
            s->matched = 1;
        }
        Frame *f = take(&c->inbox, DATA, i, r->seq);
        if (!f) return 0;
        size_t n = chunk(r);
        granted--;
        s->grants--;
        int bad = f->h.chunk_offset != s->offset || f->h.chunk_len != n ||
                  metaops_write_control((char *)r->dst + s->offset, f->data, n);
        free(f);
        if (bad) return -1;
        s->offset += n;
        s->matched = 0;
        if (s->offset < r->bytes) return 0;
    }
    int rc = post(r, ACK, i, 0, NULL, 0);
    if (rc == 1) p->consumed++;
    return rc;
}
enum { VOTED = 1, HEARD = 2, PULLED = 4, GRANTED = 8, SENT = 16, GOT = 32, ACKED = 64, RETURNED = 128 };
static int source(Request *r, int i) {
    return (r->kind != SCATTER && r->kind != BROADCAST) || i == r->peer;
}
static int target(Request *r, int i) {
    return (r->kind != GATHER && r->kind != REDUCE) || i == r->peer;
}
static int split_input(Request *r) {
    return r->kind == SCATTER || r->kind == REDUCESCATTER || r->kind == ALLTOALL;
}
static int split_output(Request *r) {
    return r->kind == GATHER || r->kind == ALLGATHER || r->kind == ALLTOALL;
}
static const char *input(Request *r, int dst) {
    return (const char *)r->src + (split_input(r) ? dst * r->bytes : 0) + ((State *)r->state)->offset;
}
static int combine(Request *r, State *s, size_t len) {
    MetaOpsComm *c = r->comm;
    if (!target(r, c->rank)) return 0;
    char *out = (char *)r->dst + s->offset;
    if (r->kind == ALLREDUCE || r->kind == REDUCE || r->kind == REDUCESCATTER) {
        const unsigned char **parts = calloc(c->n, sizeof(*parts));
        if (!parts) return -1;
        for (int i = 0; i < c->n; i++)
            parts[i] = s->slots + i * len;
        unsigned char *tmp = s->slots + c->n * len;
        int rc = metaops_reduce(tmp, parts, c->n, len, r->dtype, r->reduction);
        free(parts);
        return rc || metaops_write_control(out, tmp, len);
    }
    for (int i = 0; i < c->n; i++)
        if (source(r, i) &&
            metaops_write_control(out + (split_output(r) ? i * r->bytes : 0), s->slots + i * len, len))
            return -1;
    return 0;
}
// A voted request can be retried without voting or settling its clock again.
static int reserve_scratch(Request *r, State *s) {
    if (s->slots) return 1;
    size_t need = chunk(r) * (r->comm->n + 1);
    if (need > PAYLOAD_LIMIT - scratch) return 0;
    if (!(s->slots = malloc(need))) return -1;
    scratch += need;
    peak(&peak_scratch, scratch);
    s->allocated = need;
    return 1;
}
// All members exchange signatures and votes before any payload is pulled.
// A receiver grants one chunk per contributing peer. Snapshot all outgoing
// slices before applying the round, including for in-place reductions.
static int collective(Request *r, State *s) {
    MetaOpsComm *c = r->comm;
    int me = c->rank, n = c->n;
    if (n == 1) {
        // Singleton groups are identities, including mixed gradient buckets.
        // Preserve each interval exactly without converting it to control.
        if (r->src != r->dst && metaops_apply_range(r->dst, r->src, r->bytes, 0)) return -1;
        settle(r, r->ready);
        changed = 1;
        return 1;
    }
    if (!s->posted) {
        s->maximum = r->ready;
        if (r->bytes > SIZE_MAX / n) return -1;
        s->mode = source(r, me) ? metaops_control(r->src, r->bytes * (split_input(r) ? n : 1), r->dtype) : 0;
        if (getenv("METAOPS_TCP_TRACE"))
            fprintf(stderr, "rank=%d kind=%d seq=%lu src=%p dst=%p bytes=%zu mode=%d\n", c->rank, r->kind,
                    r->seq, r->src, r->dst, r->bytes, s->mode);
        // Floating outputs of unmodeled training kernels have no control
        // bytes. Require unanimous tensor votes, including for small logits.
        if (r->dtype >= 6 && source(r, me) && (s->mode == -2 || !s->mode)) s->mode = 2;
        if (r->kind == ALLREDUCE && r->dtype >= 6 && s->mode == -1) s->mode = mixed_vote(r);
        if (s->mode < 0) return fail(c, "missing or conflicting control source");
        s->posted = 1;
    }
    if (!s->voted) {
        int all = 1;
        for (int i = 0; i < n; i++)
            if (i != me) {
                unsigned char *b = &s->flags[i];
                if (!c->peers[i].link || !c->peers[i].link->ready) {
                    all = 0;
                    continue;
                }
                if (!(*b & VOTED)) {
                    int rc = post(r, VOTE, i, s->mode, NULL, 0);
                    if (rc < 0) return -1;
                    if (rc)
                        *b |= VOTED;
                    else
                        all = 0;
                }
                if (!(*b & HEARD)) {
                    Frame *v = take(&c->inbox, VOTE, i, r->seq);
                    if (!v) {
                        all = 0;
                        continue;
                    }
                    Header h = v->h;
                    free(v);
                    if (h.total_bytes != r->bytes || h.signature != message(r, VOTE, i).signature) {
                        char reason[192];
                        snprintf(reason, sizeof(reason),
                                 "collective mismatch seq=%lu peer=%d signature=%lu/%lu bytes=%zu/%lu",
                                 r->seq, i, message(r, VOTE, i).signature, h.signature, r->bytes,
                                 h.total_bytes);
                        return fail(c, reason);
                    }
                    if (!local_estimate) s->maximum = fmax(s->maximum, fmax(h.ready, h.budget));
                    if ((s->mode >= 4 || h.mode >= 4) && h.mode != (uint64_t)s->mode)
                        return fail(c, "inconsistent AllReduce lane roles");
                    s->mode |= h.mode;
                    *b |= HEARD;
                }
            }
        if (!all) return 0;
        if (s->mode == 3) return fail(c, "mixed tensor/control collective");
        if (s->mode == 2) s->mode = 0;
        settle(r, s->maximum);
        s->voted = 1;
        if (!s->mode || !r->bytes) {
            if (r->bytes && target(r, me) &&
                metaops_apply_range(r->dst, NULL, r->bytes * (split_output(r) ? n : 1), -1))
                return -1;
            changed = 1;
            return 1;
        }
    }
    int reserved = reserve_scratch(r, s);
    if (reserved != 1) return reserved;
    size_t len = chunk(r);
    if (s->mode >= 4 && !(s->mode & (4 << (s->offset / len)))) {
        if (metaops_apply_range((char *)r->dst + s->offset, NULL, len, -1)) return -1;
        goto next_chunk;
    }
    int complete = 1;
    for (int i = 0; i < n; i++) {
        unsigned char *b = &s->flags[i];
        int receive = target(r, me) && source(r, i);
        int send = source(r, me) && target(r, i);
        if (i == me) {
            if (receive && !(*b & GOT)) {
                if (metaops_read_control(s->slots + i * len, input(r, i), len)) return -1;
                *b |= GOT;
            }
            continue;
        }
        if (receive) {
            if (!(*b & PULLED)) {
                int rc = post(r, PULL, i, 0, NULL, 0);
                if (rc < 0) return -1;
                if (rc) *b |= PULLED;
            }
            if (!(*b & GOT)) {
                Frame *f = take(&c->inbox, PART, i, r->seq);
                if (f) {
                    granted--;
                    s->grants--;
                    int ok = f->h.chunk_len == len && f->h.chunk_offset == s->offset;
                    if (ok) memcpy(s->slots + i * len, f->data, len);
                    free(f);
                    if (!ok) return -1;
                    *b |= GOT;
                }
            }
            if ((*b & GOT) && !(*b & RETURNED)) {
                int rc = post(r, RECEIPT, i, 0, NULL, 0);
                if (rc < 0) return -1;
                if (rc) *b |= RETURNED;
            }
            if (!(*b & RETURNED)) complete = 0;
        }
        if (send) {
            if (!(*b & GRANTED)) {
                Frame *f = take(&c->inbox, PULL, i, r->seq);
                if (f) {
                    int ok = f->h.chunk_offset == s->offset;
                    free(f);
                    if (!ok) return -1;
                    *b |= GRANTED;
                }
            }
            if ((*b & GRANTED) && !(*b & SENT)) {
                int rc = post(r, PART, i, 0, input(r, i), len);
                if (rc < 0) return -1;
                if (rc) *b |= SENT;
            }
            if (!(*b & ACKED)) {
                Frame *f = take(&c->inbox, RECEIPT, i, r->seq);
                if (f) {
                    free(f);
                    *b |= ACKED;
                }
            }
            if (!(*b & ACKED)) complete = 0;
        }
    }
    if (!complete) return 0;
    if (combine(r, s, len)) return -1;
next_chunk:
    s->offset += len;
    memset(s->flags, 0, n);
    changed = 1;
    if (s->offset < r->bytes) return 0;
    scratch -= s->allocated;
    s->allocated = 0;
    free(s->slots);
    s->slots = NULL;
    return 1;
}
int metaops_transfer(Request *r) {
    MetaOpsComm *c = r->comm;
    if (metaops_failed(c)) return -1;
    if (!r->state) {
        State *s = calloc(1, sizeof(*s) + c->n);
        if (!s) return fail(c, "request_memory");
        s->start = millis();
        r->state = s;
    }
    State *s = r->state;
    if (millis() - s->start > timeout_ms) {
        char details[192];
        snprintf(details, sizeof(details),
                 "timeout: possible FIFO dependency cycle or missing peer, peer=%d kind=%d seq=%" PRIu64
                 " offset=%zu",
                 r->peer, r->kind, r->seq, s->offset);
        return fail(c, details);
    }
    if (!c->active) return 0;
    if (!s->posted) {
        r->comm_uid = c->root.comm_uid;
        r->generation = c->generation;
        r->global_peer = r->kind <= RECV ? global(c, r->peer) : -1;
        unsigned node = global(c, c->rank) / virtual_width;
        if (r->kind <= RECV)
            r->remote = node != global(c, r->peer) / virtual_width;
        else
            for (int i = 0; i < c->n; i++)
                r->remote |= node != global(c, i) / virtual_width;
    }
    int rc = r->kind <= RECV ? p2p(r, s) : collective(r, s);
    return rc < 0 ? fail(c, "transfer mismatch, invalid control interval or resource limit") : rc;
}
