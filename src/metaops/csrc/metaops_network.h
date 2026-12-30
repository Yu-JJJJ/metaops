// Progress owns all reservations. Bandwidth is decimal GB/s, times are us.
#include <math.h>
static unsigned rails;
static double rdma_bw, rdma_alpha, nv_bw, nv_alpha, tx_free_us, rx_free_us;
static int eager, local_estimate;
static double parameter(const char *key, double fallback, int allow_zero) {
    const char *v = getenv(key);
    if (!v) return fallback;
    char *end;
    double value = strtod(v, &end);
    if (*end || end == v || !isfinite(value) || value < 0 || (!allow_zero && !value)) {
        fprintf(stderr, "invalid %s\n", key);
        abort();
    }
    return value;
}
static int network_init(void) {
    rails = setting("METAOPS_NICS_PER_NODE", 8);
    const char *p = getenv("METAOPS_P2P_MODEL") ?: "rendezvous";
    const char *m = getenv("METAOPS_COLL_MODE") ?: "causal";
    eager = !strcmp(p, "eager");
    local_estimate = !strcmp(m, "local_estimate");
    rdma_bw = parameter("METAOPS_RDMA_GBPS", 50, 0);
    rdma_alpha = parameter("METAOPS_RDMA_ALPHA_US", 5, 1);
    nv_bw = parameter("METAOPS_NVLINK_P2P_GBPS", 450, 0);
    nv_alpha = parameter("METAOPS_NVLINK_P2P_ALPHA_US", 1, 1);
    return (rails != 1 && rails != 2 && rails != 4 && rails != 8) ||
           strcmp(getenv("METAOPS_NIC_MODEL") ?: "static_share", "static_share") ||
           (!eager && strcmp(p, "rendezvous")) ||
           (!local_estimate && strcmp(m, "causal"));
}
static int global(MetaOpsComm *c, int i) {
    return c->peers[i].endpoint.global_rank;
}
static double quota(unsigned rank) {
    unsigned rail = rank % virtual_width % rails;
    return rdma_bw / (1 + (virtual_width - 1 - rail) / rails);
}
static double duration(Request *r) {
    MetaOpsComm *c = r->comm;
    double bw = nv_bw, alpha = nv_alpha;
    if (r->remote) {
        bw = quota(global(c, c->rank));
        alpha = rdma_alpha;
        if (r->kind <= RECV)
            bw = fmin(bw, quota(global(c, r->peer)));
        else
            for (int i = 0; i < c->n; i++)
                bw = fmin(bw, quota(global(c, i)));
    } else {
        // LL / LL128 / Simple. Uncalibrated payload efficiencies.
        bw *= r->bytes <= 8192 ? 0.5 : r->bytes <= 65536 ? 120.0 / 128 : 1;
    }
    double payload = r->bytes / (1000 * bw);
    if (r->kind <= RECV) return alpha + payload;
    if (c->n <= 1) return 0;
    if (r->kind == REDUCE || r->kind == BROADCAST) return (c->n - 1) * alpha + payload;
    // AllGather, ReduceScatter and AllToAll specify bytes per rank.
    int rounds = (c->n - 1) * (r->kind == ALLREDUCE ? 2 : 1);
    if (r->kind == ALLREDUCE) payload /= c->n;
    return rounds * (alpha + payload);
}
static double nic_ready(const Request *r) {
    if (!r->remote) return 0;
    if (r->kind == SEND) return tx_free_us;
    if (r->kind == RECV) return rx_free_us;
    return fmax(tx_free_us, rx_free_us);
}
static void settle(Request *r, double start) {
    // Votes and offers are snapshots. Another stream may have used the link
    // since publication. Reserve the local lanes atomically on progress.
    if (r->kind != RECV || !eager) start = fmax(start, r->ready);
    start = fmax(start, nic_ready(r));
    r->start = start;
    r->finish = start + duration(r);
    if (r->remote) {
        if (r->kind != RECV) tx_free_us = r->finish;
        if (r->kind != SEND) rx_free_us = r->finish;
    }
}
