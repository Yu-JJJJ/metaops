// Included by the FIFO engine. Capture context on submission, never on progress.
#include <stdio.h>
#include <inttypes.h>
#include <math.h>
#include <errno.h>
typedef struct {
    int step, microbatch, ckpt, phase;
} Context;
// Megatron executes backward work on the autograd worker. The external
// observer brackets one schedule per process, while host clocks stay TLS.
static Context schedule = {-1, -1, -1, 0};
static pthread_mutex_t context_mu = PTHREAD_MUTEX_INITIALIZER;
static Context snapshot_context(void) {
    pthread_mutex_lock(&context_mu);
    Context value = schedule;
    pthread_mutex_unlock(&context_mu);
    return value;
}
static _Thread_local double host_frontier_us;
static atomic_uint tokens;
static atomic_ulong operation;
static pthread_once_t clock_once = PTHREAD_ONCE_INIT;
// Avoid inheriting buffered stdio state across fork. The transport tracks
// the descriptor and closes it while its fork lock is held.
static int trace = -1;
void metaops_clock_child(void) {
    trace = -1;
}
static int global_rank, paced;
static const char *time_mode;
static double epoch_us, pace_scale;
static double wall_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static void clock_init(void) {
    const char *dir = getenv("METAOPS_SIM_TRACE_DIR"), *rank = getenv("RANK");
    if (!rank) rank = getenv("METAOPS_RANK");
    global_rank = rank ? atoi(rank) : -1;
    time_mode = getenv("METAOPS_TIME_MODE") ?: "virtual_fidelity";
    paced = !strcmp(time_mode, "paced_exec");
    if (!paced && strcmp(time_mode, "virtual_fidelity") && strcmp(time_mode, "io_replay")) abort();
    pace_scale = atof(getenv("METAOPS_PACE_SCALE") ?: "1");
    if (!(pace_scale > 0 && isfinite(pace_scale))) abort();
    epoch_us = wall_us();
    if (dir && rank) {
        char path[PATH_MAX];
        if (snprintf(path, sizeof(path), "%s/rank%d.jsonl", dir, global_rank) >= PATH_MAX ||
            (trace = metaops_open_trace(path)) < 0) {
            perror("METAOPS_SIM_TRACE_DIR");
            abort();
        }
    }
}
static void emit(Context x, const char *kind, uintptr_t stream, double start, double end, size_t bytes,
                 int error, const char *path, const Request *request) {
    if (trace < 0) return;
    const char *phases[] = {"unknown", "warmup", "steady", "cooldown"};
    char fields[3][24] = {"\"unknown\"", "\"unknown\"", "\"unknown\""};
    int ids[] = {x.step, x.microbatch, x.ckpt};
    for (int i = 0; i < 3; i++)
        if (ids[i] >= 0) snprintf(fields[i], 24, "%d", ids[i]);
    dprintf(trace,
            "{\"op_id\":%lu,\"global_rank\":%d,\"stream\":%lu,\"start_us\":%.6f,"
            "\"dur_us\":%.6f,\"bytes\":%zu,\"kind\":\"%s\",\"step\":%s,\"microbatch\":%s,"
            "\"ckpt_id\":%s,\"phase\":\"%s\",\"error\":%d,\"path\":\"%s\",\"time_mode\":\"%s\","
            "\"comm_uid\":\"%016" PRIx64 "\",\"generation\":%" PRIu64 ",\"seq\":%" PRIu64 ",\"peer\":%d}\n",
            atomic_fetch_add(&operation, 1), global_rank, stream, start, end - start, bytes, kind, fields[0],
            fields[1], fields[2], phases[x.phase], error, path, time_mode,
            request ? request->comm_uid : 0, request ? request->generation : 0,
            request ? request->seq : 0, request ? request->global_peer : -1);
}
void metaops_cuda_context(int step, int mb, int ckpt, int phase) {
    if (!metaops_tcp_enabled() || metaops_forked()) return;
    pthread_once(&clock_once, clock_init);
    Context context = (Context){step, mb, ckpt, phase >= 1 && phase <= 3 ? phase : 0};
    pthread_mutex_lock(&context_mu);
    schedule = context;
    pthread_mutex_unlock(&context_mu);
    if (ckpt >= 0) emit(context, "Checkpoint", 0, host_frontier_us, host_frontier_us, 0, 0, "host", NULL);
}
double metaops_cuda_frontier(void) {
    return host_frontier_us;
}
unsigned metaops_cuda_tokens(void) {
    return atomic_load(&tokens);
}
static void observe(double finish_us) {
    pthread_once(&clock_once, clock_init);
    if (finish_us > host_frontier_us) host_frontier_us = finish_us;
    emit(snapshot_context(), "Sync", 0, host_frontier_us, host_frontier_us, 0, 0, "host", NULL);
    if (!paced) return;
    double target = epoch_us + pace_scale * host_frontier_us;
    struct timespec ts = {(time_t)(target / 1e6), (long)(fmod(target, 1e6) * 1000)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {
    }
    double late = fmax(0, wall_us() - target);
    fprintf(stderr, "metaops_pacing L_late_us=%.3f unreachable=%d\n", late, late > 1000);
}
