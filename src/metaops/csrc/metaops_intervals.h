/* Caller holds g_state_mu. Unregistered pointers are host buffers for NCCL. */
static int alloc_validate_range_locked(const void *ptr, size_t size, VAlloc **out) {
    if (!ptr) return 0;
    *out = find_alloc_containing_locked(ptr);
    if (!*out) return 2;
    size_t off = (uintptr_t)ptr - (uintptr_t)(*out)->ptr;
    if (off > (*out)->requested || size > (*out)->requested - off) return 0;
    return (*out)->is_host ? 2 : 1;
}

void metaops_free_now(void *ptr) {
    vmem_free(ptr);
}

// TCP validity map. Missing intervals are UNKNOWN / UNKNOWN. The allocator
// lock protects both the map and the backing bytes of REAL intervals.
static int replace_spans(VAlloc *v, size_t lo, size_t hi, const Span *add, size_t count) {
    size_t a = 0, b;
    while (a < v->used && v->spans[a].end <= lo)
        a++;
    b = a;
    while (b < v->used && v->spans[b].begin < hi)
        b++;
    Span left = {0}, right = {0};
    if (a < b) {
        left = v->spans[a];
        right = v->spans[b - 1];
    }
    int before = a < b && left.begin < lo, after = a < b && right.end > hi;
    size_t insert = count + before + after, need = v->used - (b - a) + insert;
    if (need > v->cap) {
        size_t cap = 2 * need + 8;
        Span *p = reallocarray(v->spans, cap, sizeof(Span));
        if (!p) return 1;
        v->spans = p;
        v->cap = cap;
    }
    if (!need) {
        v->used = 0;
        return 0;
    }
    Span *p = v->spans;
    memmove(p + a + insert, p + b, (v->used - b) * sizeof(*p));
    if (before) {
        left.end = lo;
        p[a++] = left;
    }
    if (count) memcpy(p + a, add, count * sizeof(*p));
    if (after) {
        right.begin = hi;
        p[a + count] = right;
    }
    v->used = 0;
    for (size_t i = 0; i < need; i++) {
        Span *prev = v->used ? p + v->used - 1 : NULL;
        if (prev && prev->end == p[i].begin && prev->valid == p[i].valid && prev->role == p[i].role &&
            prev->byte == p[i].byte)
            prev->end = p[i].end;
        else
            p[v->used++] = p[i];
    }
    return 0;
}
static int mark(VAlloc *v, size_t off, size_t n, int valid, int role, unsigned char byte) {
    Span x = {off, off + n, valid, role, byte};
    return replace_spans(v, off, off + n, &x, 1);
}
static size_t snapshot(VAlloc *v, size_t off, size_t n, Span *p) {
    size_t k = 0;
    for (size_t i = 0; i < v->used; i++) {
        Span x = v->spans[i];
        if (x.end <= off || x.begin >= off + n) continue;
        x.begin = x.begin < off ? 0 : x.begin - off;
        x.end = x.end > off + n ? n : x.end - off;
        p[k++] = x;
    }
    return k;
}
int metaops_apply_range(void *dst, const void *src, size_t n, int value) {
    if (!n) return 0;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *di, *si;
    int dv = alloc_validate_range_locked(dst, n, &di), rc = 0;
    if (!dv)
        rc = 1;
    else if (dv == 2) {
        if (src)
            memmove(dst, src, n);
        else if (value >= 0)
            memset(dst, value, n);
    } else {
        VAlloc *d = di;
        size_t off = (uintptr_t)dst - (uintptr_t)d->ptr;
        if (!src)
            rc = value < 0 ? mark(d, off, n, VIRTUAL, TENSOR, 0) : mark(d, off, n, FILL, UNKNOWN, value);
        else if (alloc_validate_range_locked(src, n, &si) != 1)
            rc = 1;
        else {
            VAlloc *v = si;
            Span *p = calloc(v->used + 1, sizeof(*p));
            if (!p)
                rc = 1;
            else {
                size_t k = snapshot(v, (uintptr_t)src - (uintptr_t)v->ptr, n, p);
                for (size_t j = 0; j < k; j++) {
                    Span *x = p + ((uintptr_t)dst > (uintptr_t)src ? k - 1 - j : j);
                    if (x->valid == REAL)
                        memmove((char *)dst + x->begin, (const char *)src + x->begin, x->end - x->begin);
                    x->begin += off;
                    x->end += off;
                }
                rc = replace_spans(d, off, off + n, p, k);
                free(p);
            }
        }
    }
    pthread_mutex_unlock(&g_state_mu);
    return rc;
}
int metaops_control(const void *src, size_t n, int dtype) {
    if (!n) return 0;
    // No FP8 host arithmetic. Carry timing only, even for small FP8 buffers.
    if (dtype >= 10 || (n > METAOPS_CTRL_MAX && dtype >= 6)) return 0;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *idx;
    int sv = alloc_validate_range_locked(src, n, &idx);
    // Keep invalid ranges distinct from a valid mixed tensor/control span.
    // An invalid range must never be retried as separate scalar reads.
    int mode = sv == 2 ? n <= METAOPS_CTRL_MAX : -3;
    if (sv == 1) {
        VAlloc *v = idx;
        size_t off = (uintptr_t)src - (uintptr_t)v->ptr;
        int has_control = 0, has_tensor = 0, has_fill = 0;
        for (size_t i = 0; i < v->used; i++) {
            Span x = v->spans[i];
            if (x.end <= off || x.begin >= off + n) continue;
            has_control |= x.role == CONTROL;
            has_tensor |= x.role == TENSOR;
            has_fill |= x.valid == FILL;
        }
        mode = has_tensor ? (has_control ? -1 : 0) : has_control || has_fill ? 1 : -2;
    }
    pthread_mutex_unlock(&g_state_mu);
    return mode;
}
static int read_spans(void *dst, const void *src, size_t n, int host) {
    if (!n) return 0;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *idx;
    int sv = alloc_validate_range_locked(src, n, &idx);
    if (sv != 1) {
        if (sv == 2) memcpy(dst, src, n);
        pthread_mutex_unlock(&g_state_mu);
        return !sv;
    }
    VAlloc *v = idx;
    size_t off = (uintptr_t)src - (uintptr_t)v->ptr;

    Span stack[8], *p = v->used <= 8 ? stack : calloc(v->used, sizeof(*p));
    if (!p) {
        pthread_mutex_unlock(&g_state_mu);
        return 1;
    }
    size_t k = snapshot(v, off, n, p), pos = 0;
    for (size_t i = 0; i < k; i++) {
        Span x = p[i];
        if (x.begin > pos) memset((char *)dst + pos, 0, x.begin - pos);
        size_t len = x.end - x.begin;
        if (x.valid == REAL) memcpy((char *)dst + x.begin, (const char *)src + x.begin, len);
        if (x.valid == FILL) memset((char *)dst + x.begin, x.byte, len);
        pos = x.end;
    }
    pthread_mutex_unlock(&g_state_mu);
    if (pos < n) memset((char *)dst + pos, 0, n - pos);
    int rc = 0;

    for (size_t i = 0; i < k; i++)
        if (p[i].valid == VIRTUAL) {
            size_t len = p[i].end - p[i].begin;
            if (!host) {
                rc = 1;
                break;
            }
            memset((char *)dst + p[i].begin, 0, len);
        }
    if (p != stack) free(p);

    return rc;
}
int metaops_read_control(void *dst, const void *src, size_t n) {
    return read_spans(dst, src, n, 0);
}
int metaops_apply_d2h(void *dst, const void *src, size_t n) {
    return read_spans(dst, src, n, 1);
}
int metaops_write_control(void *dst, const void *src, size_t n) {
    if (!n) return 0;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *idx;
    int dv = alloc_validate_range_locked(dst, n, &idx);
    int rc = !dv;
    if (dv == 1) rc = mark(idx, (uintptr_t)dst - (uintptr_t)idx->ptr, n, REAL, CONTROL, 0);
    if (!rc) memmove(dst, src, n);
    pthread_mutex_unlock(&g_state_mu);
    return rc;
}
int metaops_apply_h2d(void *dst, const void *src, size_t n) {
    return metaops_write_control(dst, src, n);
}
