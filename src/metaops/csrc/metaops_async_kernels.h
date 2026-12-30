/* Decode only the small control kernels supported by the FIFO worker. */
static int metaops_dev_range_classify(const void *ptr, size_t len) {
    VAlloc *v;
    pthread_mutex_lock(&g_state_mu);
    int valid = alloc_validate_range_locked(ptr, len, &v) == 1;
    pthread_mutex_unlock(&g_state_mu);
    return valid;
}
/* --------------------------------------------------------------------------
 * Targeted control-tensor reduction semantics.
 *
 * Megatron-LM's distributed control flow depends on a few tiny reduction
 * kernels (e.g. torch.sum of an int64 object-size tensor, torch.any/all,
 * torch.max/min over size lists).  Data-path kernels remain no-ops; only
 * single-output contiguous reductions over small control tensors are
 * evaluated so control values are real.
 * -------------------------------------------------------------------------- */
typedef struct MetaOpsReduceConfig {
    int element_size_bytes;
    int num_inputs;
    int num_outputs;
    int step_input;
    int step_output;
    int ctas_per_output;
    int input_mult[3];
    int output_mult[2];
    int block_width;
    int block_height;
    int num_threads;
    unsigned char vectorize_input;
    unsigned char _pad[3];
    int output_vec_size;
} MetaOpsReduceConfig;
_Static_assert(sizeof(MetaOpsReduceConfig) == 64, "unexpected control reduction ABI");

enum {
    METAOPS_REDUCE_SUM = 1,
    METAOPS_REDUCE_OR,
    METAOPS_REDUCE_AND,
    METAOPS_REDUCE_MAX,
    METAOPS_REDUCE_MIN,
    METAOPS_REDUCE_PROD
};

typedef struct {
    int op;
    char input, output;
    size_t config;
} CtrlReduce;

static size_t ctrl_reduce_base(const CtrlReduce *r) {
    return (r->config + sizeof(MetaOpsReduceConfig) + sizeof(ControlOffset1) +
            sizeof(ControlOffset2) + 7) & ~(size_t)7;
}

static int metaops_elem_type_size(char tc);
static int metaops_elem_is_float(char tc);
static int metaops_elem_read_val(const unsigned char *p, char tc, int64_t *iv, double *dv);
static void metaops_elem_write_val(unsigned char *p, char tc, int64_t iv, double dv);

static int metaops_parse_reduce_config(const CtrlReduce *r, const unsigned char *p,
                                       MetaOpsReduceConfig *cfg) {
    memcpy(cfg, p + r->config, sizeof(*cfg));
    return cfg->element_size_bytes == metaops_elem_type_size(r->output) &&
           cfg->num_inputs > 0 && cfg->num_outputs > 0 &&
           cfg->step_input > 0 && cfg->step_output > 0 && cfg->ctas_per_output == 1 &&
           cfg->block_width > 0 && cfg->block_width <= 1024 &&
           cfg->block_height > 0 && cfg->block_height <= 1024 &&
           cfg->num_threads == cfg->block_width * cfg->block_height && cfg->vectorize_input <= 1 &&
           (cfg->output_vec_size == 1 || cfg->output_vec_size == 2 ||
            cfg->output_vec_size == 4 || cfg->output_vec_size == 8);
}

typedef struct MetaOpsOffsetCalc {
    int dims;
    uint32_t sizes[25];
    uint32_t strides[25][2];
} MetaOpsOffsetCalc;

static int metaops_load_offset_calc(const unsigned char *p, int nargs, MetaOpsOffsetCalc *oc) {
    int dims = 0;
    memcpy(&dims, p, 4);
    if (dims < 0 || dims > 25) return 0;
    oc->dims = dims;
    for (int d = 0; d < dims; ++d) {
        uint32_t div = 0;
        memcpy(&div, p + 4 + (size_t)d * 12, 4);
        if (div == 0) return 0;
        oc->sizes[d] = div;
        for (int a = 0; a < nargs; ++a) {
            uint32_t st = 0;
            memcpy(&st, p + 304 + ((size_t)d * (size_t)nargs + (size_t)a) * 4, 4);
            oc->strides[d][a] = st;
        }
    }
    return 1;
}

static uint32_t metaops_offset_calc_get(const MetaOpsOffsetCalc *oc, uint32_t linear_idx, int arg) {
    uint32_t off = 0;
    for (int d = 0; d < oc->dims; ++d) {
        uint32_t mod = linear_idx % oc->sizes[d];
        linear_idx /= oc->sizes[d];
        off += mod * oc->strides[d][arg];
    }
    return off;
}

static int metaops_try_emulate_reduce_kernel(const CtrlReduce *r, const unsigned char *p) {
    MetaOpsReduceConfig cfg;
    if (!metaops_parse_reduce_config(r, p, &cfg) || cfg.num_outputs > 4096 ||
        (uint64_t)cfg.num_outputs * cfg.num_inputs > 65536) return 0;
    const int op = r->op, in_size = metaops_elem_type_size(r->input);
    const int out_size = metaops_elem_type_size(r->output);
    const int floating = metaops_elem_is_float(r->input);
    const size_t base = ctrl_reduce_base(r);
    const unsigned char *src;
    unsigned char *dst;
    int noutputs;
    memcpy(&src, p + base, sizeof(src));
    memcpy(&dst, p + base + 8, sizeof(dst));
    memcpy(&noutputs, p + base + 60, 4);
    if (p[base + 56] || p[base + 57] != 1 || noutputs != 1 ||
        !metaops_dev_range_classify(src, in_size) || !metaops_dev_range_classify(dst, out_size))
        return 0;

    const unsigned char *calc = p + r->config + sizeof(cfg);
    MetaOpsOffsetCalc ic, oc;
    if (!metaops_load_offset_calc(calc, 1, &ic) ||
        !metaops_load_offset_calc(calc + sizeof(ControlOffset1), 2, &oc)) return 0;
    for (int o = 0; o < cfg.num_outputs; ++o) {
        unsigned char *out = dst + metaops_offset_calc_get(&oc, o, 0);
        const unsigned char *in = src + metaops_offset_calc_get(&oc, o, 1);
        if (!metaops_dev_range_classify(out, out_size)) return 0;
        if (floating && metaops_control(in, in_size, 0) == 0) {
            if (metaops_apply_range(out, NULL, out_size, -1)) return 0;
            continue;
        }
        int64_t ri = op == METAOPS_REDUCE_PROD || op == METAOPS_REDUCE_AND;
        double rf = (double)ri;
        for (int i = 0; i < cfg.num_inputs; ++i) {
            const unsigned char *addr = in + metaops_offset_calc_get(&ic, i, 0);
            unsigned char raw[8];
            double v;
            int64_t iv;
            if (!metaops_dev_range_classify(addr, in_size) || metaops_read_control(raw, addr, in_size) ||
                !metaops_elem_read_val(raw, r->input, &iv, &v)) return 0;
            if (op == METAOPS_REDUCE_OR || op == METAOPS_REDUCE_AND) {
                int truth = floating ? v != 0 : iv != 0;
                ri = op == METAOPS_REDUCE_OR ? ri || truth : ri && truth;
            } else if (floating) {
                if (op == METAOPS_REDUCE_SUM) rf += v;
                else if (op == METAOPS_REDUCE_PROD) rf *= v;
                else if (!i || isnan(v) || (op == METAOPS_REDUCE_MAX ? v > rf : v < rf)) rf = v;
                if (r->output == 'f') rf = (float)rf;
            } else {
                // Unsigned arithmetic preserves modular integer reductions without signed overflow.
                if (op == METAOPS_REDUCE_SUM) ri = (int64_t)((uint64_t)ri + (uint64_t)iv);
                else if (op == METAOPS_REDUCE_PROD) ri = (int64_t)((uint64_t)ri * (uint64_t)iv);
                else if (!i || (op == METAOPS_REDUCE_MAX ? iv > ri : iv < ri)) ri = iv;
            }
        }
        unsigned char result[8];
        metaops_elem_write_val(result, r->output, ri, rf);
        if (metaops_write_control(out, result, out_size)) return 0;
    }
    return 1;
}

/* --------------------------------------------------------------------------
 * Targeted control-tensor elementwise semantics.
 *
 * Distributed checkpointing/object collectives perform scalar arithmetic on
 * small CUDA control tensors (sizes, offsets, comparisons).  Emulate the
 * handful of tiny pointwise kernels that carry control values; large
 * data-path kernels stay no-ops.
 * -------------------------------------------------------------------------- */
static int metaops_elem_type_size(char tc) {
    switch (tc) {
    case 'b':
    case 'a':
    case 'c':
    case 'h':
        return 1;
    case 's':
    case 't':
        return 2;
    case 'i':
    case 'j':
    case 'f':
        return 4;
    case 'l':
    case 'm':
    case 'x':
    case 'y':
    case 'd':
        return 8;
    default:
        return 0;
    }
}

static int metaops_elem_is_float(char tc) {
    return tc == 'f' || tc == 'd';
}

static int metaops_elem_read_val(const unsigned char *p, char tc, int64_t *iv, double *dv) {
    switch (tc) {
    case 'b':
        *iv = p[0] ? 1 : 0;
        *dv = (double)*iv;
        return 1;
    case 'a':
    case 'c':
        *iv = (int8_t)p[0];
        *dv = (double)*iv;
        return 1;
    case 'h':
        *iv = (uint8_t)p[0];
        *dv = (double)*iv;
        return 1;
    case 's': {
        int16_t v;
        memcpy(&v, p, 2);
        *iv = v;
        *dv = (double)v;
        return 1;
    }
    case 't': {
        uint16_t v;
        memcpy(&v, p, 2);
        *iv = (int64_t)v;
        *dv = (double)v;
        return 1;
    }
    case 'i': {
        int32_t v;
        memcpy(&v, p, 4);
        *iv = v;
        *dv = (double)v;
        return 1;
    }
    case 'j': {
        uint32_t v;
        memcpy(&v, p, 4);
        *iv = (int64_t)v;
        *dv = (double)v;
        return 1;
    }
    case 'l':
    case 'x': {
        int64_t v;
        memcpy(&v, p, 8);
        *iv = v;
        *dv = (double)v;
        return 1;
    }
    case 'm':
    case 'y': {
        uint64_t v;
        memcpy(&v, p, 8);
        *iv = (int64_t)v;
        *dv = (double)v;
        return 1;
    }
    case 'f': {
        float v;
        memcpy(&v, p, 4);
        *dv = v;
        *iv = v >= -0x1p63 && v < 0x1p63 ? (int64_t)v : 0;
        return 1;
    }
    case 'd': {
        double v;
        memcpy(&v, p, 8);
        *dv = v;
        *iv = v >= -0x1p63 && v < 0x1p63 ? (int64_t)v : 0;
        return 1;
    }
    default:
        return 0;
    }
}

static void metaops_elem_write_val(unsigned char *p, char tc, int64_t iv, double dv) {
    switch (tc) {
    case 'b':
        p[0] = (iv != 0) ? 1 : 0;
        break;
    case 'a':
    case 'c':
        p[0] = (uint8_t)(int8_t)iv;
        break;
    case 'h':
        p[0] = (uint8_t)iv;
        break;
    case 's': {
        int16_t v = (int16_t)iv;
        memcpy(p, &v, 2);
        break;
    }
    case 't': {
        uint16_t v = (uint16_t)iv;
        memcpy(p, &v, 2);
        break;
    }
    case 'i': {
        int32_t v = (int32_t)iv;
        memcpy(p, &v, 4);
        break;
    }
    case 'j': {
        uint32_t v = (uint32_t)iv;
        memcpy(p, &v, 4);
        break;
    }
    case 'l':
    case 'x': {
        int64_t v = iv;
        memcpy(p, &v, 8);
        break;
    }
    case 'm':
    case 'y': {
        uint64_t v = (uint64_t)iv;
        memcpy(p, &v, 8);
        break;
    }
    case 'f': {
        float v = (float)dv;
        memcpy(p, &v, 4);
        break;
    }
    case 'd': {
        double v = dv;
        memcpy(p, &v, 8);
        break;
    }
    default:
        break;
    }
}

static int metaops_elem_align(int v, int a) {
    if (a <= 1) return v;
    return ((v + a - 1) / a) * a;
}

static _Thread_local int ctrl_io_error, virtual_input;

static void metaops_elem_dev_read(void *dst, const void *src, size_t len) {
    if (!metaops_dev_range_classify(src, len) || metaops_read_control(dst, src, len)) {
        if (metaops_control(src, len, 0) == 0)
            virtual_input = 1;
        else
            ctrl_io_error = 1;
        memset(dst, 0, len);
    }
    return;
}
static void metaops_elem_dev_write(void *dst, const void *src, size_t len) {
    if (!metaops_dev_range_classify(dst, len)) {
        ctrl_io_error = 1;
        return;
    }
    if (virtual_input) {
        if (metaops_apply_range(dst, NULL, len, -1)) ctrl_io_error = 1;
        return;
    }
    if (ctrl_io_error || metaops_write_control(dst, src, len)) {
        ctrl_io_error = 1;
        metaops_apply_range(dst, NULL, len, -1);
    }
}

enum {
    METAOPS_ELEM_NONE = 0,
    METAOPS_ELEM_OR,
    METAOPS_ELEM_AND,
    METAOPS_ELEM_XOR,
    METAOPS_ELEM_ADD,
    METAOPS_ELEM_SUB,
    METAOPS_ELEM_MUL,
    METAOPS_ELEM_DIV,
    METAOPS_ELEM_MAX,
    METAOPS_ELEM_MIN,
    METAOPS_ELEM_EQ,
    METAOPS_ELEM_NE,
    METAOPS_ELEM_LT,
    METAOPS_ELEM_LE,
    METAOPS_ELEM_GT,
    METAOPS_ELEM_GE
};

static int metaops_elem_functor_kind(const char *nm) {
    if (strstr(nm, "BitwiseAndFunctorIb")) return METAOPS_ELEM_AND;
    if (strstr(nm, "BitwiseXorFunctorIb")) return METAOPS_ELEM_XOR;
    if (strstr(nm, "BitwiseOrFunctorIb")) return METAOPS_ELEM_OR;
    if (strstr(nm, "MulFunctor")) return METAOPS_ELEM_MUL;
    if (strstr(nm, "CompareEqFunctor")) return METAOPS_ELEM_EQ;
    if (strstr(nm, "CompareLtFunctor")) return METAOPS_ELEM_LT;
    if (strstr(nm, "CompareLeFunctor")) return METAOPS_ELEM_LE;
    if (strstr(nm, "CompareGtFunctor")) return METAOPS_ELEM_GT;
    if (strstr(nm, "CompareGeFunctor")) return METAOPS_ELEM_GE;
    if (strstr(nm, "AddFunctor")) return METAOPS_ELEM_ADD;
    if (strstr(nm, "SubFunctor")) return METAOPS_ELEM_SUB;
    if (strstr(nm, "DivFunctor")) return METAOPS_ELEM_DIV;
    if (strstr(nm, "MaximumFunctor")) return METAOPS_ELEM_MAX;
    if (strstr(nm, "MinimumFunctor")) return METAOPS_ELEM_MIN;
    if (strstr(nm, "div_floor_kernel_cuda")) return METAOPS_ELEM_DIV;
    return METAOPS_ELEM_NONE;
}

static int metaops_dtype_size(int dt, int *sz) {
    switch (dt) {
    case 0:
    case 1:
    case 11:
        *sz = 1;
        return 1;
    case 2:
    case 5:
    case 15:
    case 27:
        *sz = 2;
        return 1;
    case 3:
    case 6:
    case 28:
        *sz = 4;
        return 1;
    case 4:
    case 7:
    case 29:
        *sz = 8;
        return 1;
    default:
        return 0;
    }
}

static float metaops_fp16_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static uint16_t metaops_float_to_fp16(float val) {
    uint32_t f;
    memcpy(&f, &val, 4);
    uint16_t sign = (uint16_t)((f >> 16) & 0x8000u);
    uint32_t exp_bits = (f >> 23) & 0xffu;
    uint32_t mant = f & 0x7fffffu;
    if (exp_bits == 0xffu) {
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    int32_t e = (int32_t)exp_bits - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t mask = (1u << shift) - 1u;
        uint32_t rem = mant & mask;
        uint32_t half = 1u << (shift - 1u);
        uint32_t q = mant >> shift;
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(sign | (q & 0x3ffu));
    }
    uint32_t rem = mant & 0x1fffu;
    uint32_t q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) {
            q = 0;
            e++;
        }
    }
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | (q & 0x3ffu));
}

static float metaops_bf16_to_float(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static uint16_t metaops_float_to_bf16(float val) {
    uint32_t f;
    memcpy(&f, &val, 4);
    if ((f & 0x7f800000u) == 0x7f800000u && (f & 0x007fffffu)) {
        return (uint16_t)((f >> 16) | 0x0040u);
    }
    uint32_t lsb = (f >> 16) & 1u;
    uint32_t rounded = f + 0x7fffu + lsb;
    return (uint16_t)(rounded >> 16);
}

typedef struct {
    int is_float;
    int64_t iv;
    double dv;
} MetaOpsScalarVal;

static int metaops_scalar_load(int dt, const unsigned char *p, MetaOpsScalarVal *v) {
    v->is_float = 0;
    v->iv = 0;
    v->dv = 0.0;
    switch (dt) {
    case 0:
        v->iv = p[0];
        v->dv = (double)v->iv;
        return 1;
    case 1:
        v->iv = (int8_t)p[0];
        v->dv = (double)v->iv;
        return 1;
    case 2: {
        int16_t x;
        memcpy(&x, p, 2);
        v->iv = x;
        v->dv = (double)x;
        return 1;
    }
    case 3: {
        int32_t x;
        memcpy(&x, p, 4);
        v->iv = x;
        v->dv = (double)x;
        return 1;
    }
    case 4: {
        int64_t x;
        memcpy(&x, p, 8);
        v->iv = x;
        v->dv = (double)x;
        return 1;
    }
    case 5: {
        uint16_t x;
        memcpy(&x, p, 2);
        float f = metaops_fp16_to_float(x);
        v->dv = f;
        v->iv = (int64_t)f;
        v->is_float = 1;
        return 1;
    }
    case 6: {
        float x;
        memcpy(&x, p, 4);
        v->dv = x;
        v->iv = (int64_t)x;
        v->is_float = 1;
        return 1;
    }
    case 7: {
        double x;
        memcpy(&x, p, 8);
        v->dv = x;
        v->iv = (int64_t)x;
        v->is_float = 1;
        return 1;
    }
    case 11:
        v->iv = p[0] ? 1 : 0;
        v->dv = (double)v->iv;
        return 1;
    case 15: {
        uint16_t x;
        memcpy(&x, p, 2);
        float f = metaops_bf16_to_float(x);
        v->dv = f;
        v->iv = (int64_t)f;
        v->is_float = 1;
        return 1;
    }
    case 27: {
        uint16_t x;
        memcpy(&x, p, 2);
        v->iv = x;
        v->dv = (double)x;
        return 1;
    }
    case 28: {
        uint32_t x;
        memcpy(&x, p, 4);
        v->iv = (int64_t)x;
        v->dv = (double)x;
        return 1;
    }
    case 29: {
        uint64_t x;
        memcpy(&x, p, 8);
        v->iv = (int64_t)x;
        v->dv = (double)x;
        return 1;
    }
    default:
        return 0;
    }
}

static int metaops_scalar_store(int dt, unsigned char *p, const MetaOpsScalarVal *v) {
    switch (dt) {
    case 0:
        p[0] = (uint8_t)v->iv;
        return 1;
    case 1:
        p[0] = (uint8_t)(int8_t)v->iv;
        return 1;
    case 2: {
        int16_t x = (int16_t)v->iv;
        memcpy(p, &x, 2);
        return 1;
    }
    case 3: {
        int32_t x = (int32_t)v->iv;
        memcpy(p, &x, 4);
        return 1;
    }
    case 4: {
        int64_t x = v->iv;
        memcpy(p, &x, 8);
        return 1;
    }
    case 5: {
        uint16_t x = metaops_float_to_fp16((float)v->dv);
        memcpy(p, &x, 2);
        return 1;
    }
    case 6: {
        float x = (float)v->dv;
        memcpy(p, &x, 4);
        return 1;
    }
    case 7: {
        double x = v->dv;
        memcpy(p, &x, 8);
        return 1;
    }
    case 11:
        p[0] = (v->is_float ? (v->dv != 0.0) : (v->iv != 0)) ? 1 : 0;
        return 1;
    case 15: {
        uint16_t x = metaops_float_to_bf16((float)v->dv);
        memcpy(p, &x, 2);
        return 1;
    }
    case 27: {
        uint16_t x = (uint16_t)v->iv;
        memcpy(p, &x, 2);
        return 1;
    }
    case 28: {
        uint32_t x = (uint32_t)v->iv;
        memcpy(p, &x, 4);
        return 1;
    }
    case 29: {
        uint64_t x = (uint64_t)v->iv;
        memcpy(p, &x, 8);
        return 1;
    }
    default:
        return 0;
    }
}

static int metaops_try_emulate_direct_copy(int N, void **args, char promote) {
    if (N <= 0 || !args[2]) return 0;
    const unsigned char *darr = (const unsigned char *)args[2];
    void *pout = NULL, *pin = NULL;
    memcpy(&pout, darr, sizeof(pout));
    memcpy(&pin, darr + 8, sizeof(pin));
    if (!pout || !pin) return 0;
    // Specialized vectorized copies promote int32 and bool before sum/prod.
    int in_dt = promote == 'b' ? 11 : 3, out_dt = 4;
    if (!promote) {
        if (!args[5] || !args[6]) return 0;
        in_dt = *(const unsigned char *)args[5];
        out_dt = *(const unsigned char *)args[6];
    }
    int in_sz, out_sz;
    if (!metaops_dtype_size(in_dt, &in_sz) || !metaops_dtype_size(out_dt, &out_sz)) return 0;
    if (!promote) {
        uint32_t load_width, store_width;
        memcpy(&load_width, (const char *)args[5] + 4, 4);
        memcpy(&store_width, (const char *)args[6] + 4, 4);
        if (load_width != (unsigned)in_sz || store_width != (unsigned)out_sz) return 0;
    }
    if (!metaops_dev_range_classify(pin, (size_t)N * in_sz) ||
        !metaops_dev_range_classify(pout, (size_t)N * out_sz)) return 0;
    // Optimizer master weights often cast an already virtual bf16 tensor.
    // Preserve tensor provenance instead of reading synthetic control bytes.
    {
        int mode = metaops_control(pin, (size_t)N * in_sz, 0);
        if (mode == 0 || (mode == -2 && (size_t)N * in_sz > METAOPS_CTRL_MAX))
            return !metaops_apply_range(pout, NULL, (size_t)N * out_sz, -1);
    }
    int max_esz = in_sz > out_sz ? in_sz : out_sz;
    if ((uint64_t)N * (uint64_t)max_esz > (128ULL << 20)) return 0;
    const size_t chunk = 65536;
    unsigned char *ibuf = (unsigned char *)malloc(chunk * (size_t)in_sz);
    unsigned char *obuf = (unsigned char *)malloc(chunk * (size_t)out_sz);
    if (!ibuf || !obuf) {
        free(ibuf);
        free(obuf);
        return 0;
    }
    int rc = 1;
    for (int done = 0; done < N;) {
        int n = N - done;
        if ((size_t)n > chunk) n = (int)chunk;
        metaops_elem_dev_read(ibuf, (const unsigned char *)pin + (size_t)done * (size_t)in_sz,
                              (size_t)n * (size_t)in_sz);
        if (in_dt == out_dt) {
            memcpy(obuf, ibuf, (size_t)n * (size_t)in_sz);
        } else {
            for (int i = 0; i < n; ++i) {
                MetaOpsScalarVal v;
                if (!metaops_scalar_load(in_dt, ibuf + (size_t)i * (size_t)in_sz, &v) ||
                    !metaops_scalar_store(out_dt, obuf + (size_t)i * (size_t)out_sz, &v)) {
                    rc = 0;
                    break;
                }
            }
            if (!rc) break;
        }
        metaops_elem_dev_write((unsigned char *)pout + (size_t)done * (size_t)out_sz, obuf,
                               (size_t)n * (size_t)out_sz);
        done += n;
    }
    free(ibuf);
    free(obuf);
    return rc;
}

static int metaops_try_emulate_elementwise_kernel(const char *nm, void **args, int pointers) {
    if (!nm || !args || !args[0] || !args[1] || !args[2]) return 0;
    if (!strstr(nm, "vectorized_elementwise_kernel") &&
        !(strstr(nm, "unrolled_elementwise_kernel") && strstr(nm, "TrivialOffsetCalculator"))) {
        return 0;
    }
    int N = 0;
    memcpy(&N, args[0], sizeof(N));
    if (strstr(nm, "direct_copy_kernel_cuda") && strstr(nm, "unrolled_elementwise_kernel")) {
        return metaops_try_emulate_direct_copy(N, args, 0);
    }
    if (N <= 0 || N > 65536) return 0;

    const char *convert = strstr(nm, "converting_copy_kernel_cudaI");
    if (convert) return metaops_try_emulate_direct_copy(N, args, convert[strlen("converting_copy_kernel_cudaI")]);
    const unsigned char *f = (const unsigned char *)args[1];
    const unsigned char *darr = (const unsigned char *)args[2];
    void *p0 = NULL, *p1 = NULL, *p2 = NULL;
    memcpy(&p0, darr, sizeof(p0));
    if (pointers >= 2) memcpy(&p1, darr + 8, sizeof(p1));
    if (pointers >= 3) memcpy(&p2, darr + 16, sizeof(p2));
    if (!p0) return 0;

    char in_tc = 0, out_tc = 0, scalar_tc = 0;
    int op = METAOPS_ELEM_NONE;
    int other_side = 0;
    int scalar_off = 0;
    int compare_flag = -1;

    const char *on_self = strstr(nm, "CUDAFunctorOnSelf_add");
    const char *on_other = strstr(nm, "CUDAFunctorOnOther_add");
    const char *add_tt = strstr(nm, "CUDAFunctor_addI");
    const char *sub_tt = strstr(nm, "CUDAFunctor_subI");
    const char *au = strstr(nm, "AUnaryFunctorI");
    const char *bu = strstr(nm, "BUnaryFunctorI");
    const char *cs = strstr(nm, "compare_scalar_kernelI");

    if (on_self || on_other) {
        const char *base = on_self ? on_self : on_other;
        const char *tname = on_self ? "CUDAFunctorOnSelf_add" : "CUDAFunctorOnOther_add";
        in_tc = base[strlen(tname) + 1];
        out_tc = in_tc;
        scalar_tc = in_tc;
        int esz = metaops_elem_type_size(in_tc);
        if (esz <= 0) return 0;
        scalar_off = 0;
        op = METAOPS_ELEM_ADD;
        other_side = on_other ? 1 : 0;
        /* CUDAFunctorOnSelf_add/OnOther_add store {b, sign}: b is the
         * scalar operand and sign is +1 (add) or -1 (sub). */
        int64_t b_i = 0, s_i = 1;
        double b_d = 0.0, s_d = 1.0;
        if (!metaops_elem_read_val(f, scalar_tc, &b_i, &b_d)) return 0;
        if (!metaops_elem_read_val(f + esz, scalar_tc, &s_i, &s_d)) return 0;
        if (!(s_i == 1 || s_i == -1)) {
            s_i = 1;
            s_d = 1.0;
        }
        int in_sz = esz;
        size_t total_in = (size_t)N * (size_t)in_sz;
        if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL)) return 0;
        unsigned char stack_in[4096], stack_out[4096];
        unsigned char *in_buf = total_in <= sizeof(stack_in) ? stack_in : (unsigned char *)malloc(total_in);
        unsigned char *out_buf =
            total_in <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_in);
        if (!in_buf || !out_buf) {
            if (in_buf && in_buf != stack_in) free(in_buf);
            if (out_buf && out_buf != stack_out) free(out_buf);
            return 0;
        }
        metaops_elem_dev_read(in_buf, p1, total_in);
        for (int i = 0; i < N; ++i) {
            int64_t x_i = 0, r_i = 0;
            double x_d = 0.0, r_d = 0.0;
            metaops_elem_read_val(in_buf + (size_t)i * (size_t)in_sz, in_tc, &x_i, &x_d);
            if (metaops_elem_is_float(in_tc)) {
                r_d = other_side ? (b_d + s_d * x_d) : (x_d + b_d * s_d);
                r_i = (int64_t)r_d;
            } else {
                r_i = other_side ? (b_i + s_i * x_i) : (x_i + b_i * s_i);
                r_d = (double)r_i;
            }
            metaops_elem_write_val(out_buf + (size_t)i * (size_t)in_sz, out_tc, r_i, r_d);
        }
        metaops_elem_dev_write(p0, out_buf, total_in);
        if (in_buf != stack_in) free(in_buf);
        if (out_buf != stack_out) free(out_buf);
        return 1;
    }

    if (add_tt || sub_tt) {
        const char *base = add_tt ? add_tt : sub_tt;
        const char *tname = add_tt ? "CUDAFunctor_addI" : "CUDAFunctor_subI";
        in_tc = base[strlen(tname)];
        out_tc = in_tc;
        scalar_tc = in_tc;
        int esz = metaops_elem_type_size(in_tc);
        if (esz <= 0 || !p2) return 0;
        op = sub_tt ? METAOPS_ELEM_SUB : METAOPS_ELEM_ADD;
        int64_t alpha_i;
        double alpha_d;
        if (!metaops_elem_read_val(f, scalar_tc, &alpha_i, &alpha_d)) return 0;
        size_t total_in = (size_t)N * (size_t)esz;
        if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL)) return 0;
        unsigned char stack_a[4096], stack_b[4096], stack_out[4096];
        unsigned char *a_buf = total_in <= sizeof(stack_a) ? stack_a : (unsigned char *)malloc(total_in);
        unsigned char *b_buf = total_in <= sizeof(stack_b) ? stack_b : (unsigned char *)malloc(total_in);
        unsigned char *out_buf =
            total_in <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_in);
        if (!a_buf || !b_buf || !out_buf) {
            if (a_buf && a_buf != stack_a) free(a_buf);
            if (b_buf && b_buf != stack_b) free(b_buf);
            if (out_buf && out_buf != stack_out) free(out_buf);
            return 0;
        }
        metaops_elem_dev_read(a_buf, p1, total_in);
        metaops_elem_dev_read(b_buf, p2, total_in);
        for (int i = 0; i < N; ++i) {
            int64_t a_i = 0, b_i = 0, r_i = 0;
            double a_d = 0.0, b_d = 0.0, r_d = 0.0;
            metaops_elem_read_val(a_buf + (size_t)i * (size_t)esz, in_tc, &a_i, &a_d);
            metaops_elem_read_val(b_buf + (size_t)i * (size_t)esz, in_tc, &b_i, &b_d);
            if (metaops_elem_is_float(in_tc)) {
                r_d = a_d + (sub_tt ? -alpha_d : alpha_d) * b_d;
                r_i = (int64_t)r_d;
            } else {
                uint64_t delta = (uint64_t)alpha_i * (uint64_t)b_i;
                r_i = (int64_t)((uint64_t)a_i + (sub_tt ? -delta : delta));
                r_d = (double)r_i;
            }
            metaops_elem_write_val(out_buf + (size_t)i * (size_t)esz, out_tc, r_i, r_d);
        }
        metaops_elem_dev_write(p0, out_buf, total_in);
        if (a_buf != stack_a) free(a_buf);
        if (b_buf != stack_b) free(b_buf);
        if (out_buf != stack_out) free(out_buf);
        return 1;
    }

    if (au || bu) {
        const char *base = au ? au : bu;
        int prefix_len = au ? (int)strlen("AUnaryFunctorI") : (int)strlen("BUnaryFunctorI");
        in_tc = base[prefix_len];
        out_tc = base[prefix_len + 2];
        scalar_tc = base[prefix_len];
        int in_sz = metaops_elem_type_size(in_tc);
        int out_sz = metaops_elem_type_size(out_tc);
        if (in_sz <= 0 || out_sz <= 0) return 0;
        op = metaops_elem_functor_kind(nm);
        if (op == METAOPS_ELEM_NONE) return 0;
        scalar_off = metaops_elem_align(op == METAOPS_ELEM_EQ ? 4 : 1, in_sz);
        int64_t sc_i = 0;
        double sc_d = 0.0;
        if (!metaops_elem_read_val(f + scalar_off, scalar_tc, &sc_i, &sc_d)) return 0;
        if (op == METAOPS_ELEM_EQ && f[0] != 0) op = METAOPS_ELEM_NE;
        size_t total_in = (size_t)N * (size_t)in_sz;
        size_t total_out = (size_t)N * (size_t)out_sz;
        if (total_in == 0 || total_out == 0 || total_in > (4ULL * 1024ULL * 1024ULL) ||
            total_out > (4ULL * 1024ULL * 1024ULL))
            return 0;
        unsigned char stack_in[4096], stack_out[4096];
        unsigned char *in_buf = total_in <= sizeof(stack_in) ? stack_in : (unsigned char *)malloc(total_in);
        unsigned char *out_buf =
            total_out <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_out);
        if (!in_buf || !out_buf) {
            if (in_buf && in_buf != stack_in) free(in_buf);
            if (out_buf && out_buf != stack_out) free(out_buf);
            return 0;
        }
        metaops_elem_dev_read(in_buf, p1, total_in);
        int in_float = metaops_elem_is_float(in_tc);
        for (int i = 0; i < N; ++i) {
            int64_t x_i = 0, r_i = 0;
            double x_d = 0.0, r_d = 0.0;
            metaops_elem_read_val(in_buf + (size_t)i * (size_t)in_sz, in_tc, &x_i, &x_d);
            // AUnary binds the first argument, BUnary binds the second.
            const double lhs_d = au ? sc_d : x_d, rhs_d = au ? x_d : sc_d;
            const int64_t lhs_i = au ? sc_i : x_i, rhs_i = au ? x_i : sc_i;
            if (in_float) {
                switch (op) {
                case METAOPS_ELEM_ADD:
                    r_d = lhs_d + rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_SUB:
                    r_d = lhs_d - rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_MUL:
                    r_d = lhs_d * rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_DIV:
                    r_d = lhs_d / rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_MAX:
                    r_d = lhs_d > rhs_d ? lhs_d : rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_MIN:
                    r_d = lhs_d < rhs_d ? lhs_d : rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_EQ:
                    r_i = (lhs_d == rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_NE:
                    r_i = (lhs_d != rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_LT:
                    r_i = (lhs_d < rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_LE:
                    r_i = (lhs_d <= rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_GT:
                    r_i = (lhs_d > rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_GE:
                    r_i = (lhs_d >= rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                default:
                    break;
                }
            } else {
                switch (op) {
                case METAOPS_ELEM_ADD:
                    r_i = lhs_i + rhs_i;
                    break;
                case METAOPS_ELEM_SUB:
                    r_i = lhs_i - rhs_i;
                    break;
                case METAOPS_ELEM_MUL:
                    r_i = lhs_i * rhs_i;
                    break;
                case METAOPS_ELEM_DIV: {
                    if (!rhs_i || (lhs_i == INT64_MIN && rhs_i == -1))
                        r_i = 0;
                    else {
                        int64_t q = lhs_i / rhs_i;
                        int64_t rem = lhs_i % rhs_i;
                        if (rem != 0 && ((rem < 0) != (rhs_i < 0))) q -= 1;
                        r_i = q;
                    }
                    break;
                }
                case METAOPS_ELEM_MAX:
                    r_i = lhs_i > rhs_i ? lhs_i : rhs_i;
                    break;
                case METAOPS_ELEM_MIN:
                    r_i = lhs_i < rhs_i ? lhs_i : rhs_i;
                    break;
                case METAOPS_ELEM_EQ:
                    r_i = (lhs_i == rhs_i);
                    break;
                case METAOPS_ELEM_NE:
                    r_i = (lhs_i != rhs_i);
                    break;
                case METAOPS_ELEM_LT:
                    r_i = (lhs_i < rhs_i);
                    break;
                case METAOPS_ELEM_LE:
                    r_i = (lhs_i <= rhs_i);
                    break;
                case METAOPS_ELEM_GT:
                    r_i = (lhs_i > rhs_i);
                    break;
                case METAOPS_ELEM_GE:
                    r_i = (lhs_i >= rhs_i);
                    break;
                default:
                    break;
                }
                if (op >= METAOPS_ELEM_EQ) r_i = r_i ? 1 : 0;
                r_d = (double)r_i;
            }
            metaops_elem_write_val(out_buf + (size_t)i * (size_t)out_sz, out_tc, r_i, r_d);
        }
        metaops_elem_dev_write(p0, out_buf, total_out);
        if (in_buf != stack_in) free(in_buf);
        if (out_buf != stack_out) free(out_buf);
        return 1;
    }

    if (cs) {
        in_tc = cs[strlen("compare_scalar_kernelI")];
        out_tc = 'b';
        scalar_tc = in_tc;
        int in_sz = metaops_elem_type_size(in_tc);
        if (in_sz <= 0) return 0;
        int cmp_op = 0;
        memcpy(&cmp_op, f, sizeof(cmp_op));
        scalar_off = metaops_elem_align(4, in_sz);
        int64_t sc_i = 0;
        double sc_d = 0.0;
        if (!metaops_elem_read_val(f + scalar_off, scalar_tc, &sc_i, &sc_d)) return 0;
        if (cmp_op == 0)
            op = METAOPS_ELEM_GE;
        else if (cmp_op == 1)
            op = METAOPS_ELEM_GT;
        else if (cmp_op == 2)
            op = METAOPS_ELEM_LE;
        else if (cmp_op == 3)
            op = METAOPS_ELEM_LT;
        else if (cmp_op == 4)
            op = METAOPS_ELEM_EQ;
        else if (cmp_op == 5)
            op = METAOPS_ELEM_NE;
        else
            return 0;
        size_t total_in = (size_t)N * (size_t)in_sz;
        size_t total_out = (size_t)N;
        if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL)) return 0;
        unsigned char stack_in[4096], stack_out[4096];
        unsigned char *in_buf = total_in <= sizeof(stack_in) ? stack_in : (unsigned char *)malloc(total_in);
        unsigned char *out_buf =
            total_out <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_out);
        if (!in_buf || !out_buf) {
            if (in_buf && in_buf != stack_in) free(in_buf);
            if (out_buf && out_buf != stack_out) free(out_buf);
            return 0;
        }
        metaops_elem_dev_read(in_buf, p1, total_in);
        int in_float = metaops_elem_is_float(in_tc);
        for (int i = 0; i < N; ++i) {
            int64_t x_i = 0;
            double x_d = 0.0;
            metaops_elem_read_val(in_buf + (size_t)i * (size_t)in_sz, in_tc, &x_i, &x_d);
            int cmp = 0;
            if (in_float) {
                if (op == METAOPS_ELEM_GE)
                    cmp = (x_d >= sc_d);
                else if (op == METAOPS_ELEM_GT)
                    cmp = (x_d > sc_d);
                else if (op == METAOPS_ELEM_LE)
                    cmp = (x_d <= sc_d);
                else if (op == METAOPS_ELEM_LT)
                    cmp = (x_d < sc_d);
                else if (op == METAOPS_ELEM_EQ)
                    cmp = (x_d == sc_d);
                else if (op == METAOPS_ELEM_NE)
                    cmp = (x_d != sc_d);
            } else {
                if (op == METAOPS_ELEM_GE)
                    cmp = (x_i >= sc_i);
                else if (op == METAOPS_ELEM_GT)
                    cmp = (x_i > sc_i);
                else if (op == METAOPS_ELEM_LE)
                    cmp = (x_i <= sc_i);
                else if (op == METAOPS_ELEM_LT)
                    cmp = (x_i < sc_i);
                else if (op == METAOPS_ELEM_EQ)
                    cmp = (x_i == sc_i);
                else if (op == METAOPS_ELEM_NE)
                    cmp = (x_i != sc_i);
            }
            out_buf[i] = cmp ? 1 : 0;
        }
        metaops_elem_dev_write(p0, out_buf, total_out);
        if (in_buf != stack_in) free(in_buf);
        if (out_buf != stack_out) free(out_buf);
        return 1;
    }

    {
        const char *cmp = strstr(nm, "CompareFunctorI");
        if (cmp) {
            in_tc = cmp[strlen("CompareFunctorI")];
            out_tc = 'b';
            int in_sz = metaops_elem_type_size(in_tc);
            if (in_sz <= 0 || !p1 || !p2) return 0;
            int cmp_op = 0;
            memcpy(&cmp_op, f, sizeof(cmp_op));
            if (cmp_op == 0)
                op = METAOPS_ELEM_GE;
            else if (cmp_op == 1)
                op = METAOPS_ELEM_GT;
            else if (cmp_op == 2)
                op = METAOPS_ELEM_LE;
            else if (cmp_op == 3)
                op = METAOPS_ELEM_LT;
            else
                return 0;
            size_t total_in = (size_t)N * (size_t)in_sz;
            size_t total_out = (size_t)N;
            if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL)) return 0;
            unsigned char stack_a[4096], stack_b[4096], stack_out[4096];
            unsigned char *a_buf = total_in <= sizeof(stack_a) ? stack_a : (unsigned char *)malloc(total_in);
            unsigned char *b_buf = total_in <= sizeof(stack_b) ? stack_b : (unsigned char *)malloc(total_in);
            unsigned char *out_buf =
                total_out <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_out);
            if (!a_buf || !b_buf || !out_buf) {
                if (a_buf && a_buf != stack_a) free(a_buf);
                if (b_buf && b_buf != stack_b) free(b_buf);
                if (out_buf && out_buf != stack_out) free(out_buf);
                return 0;
            }
            metaops_elem_dev_read(a_buf, p1, total_in);
            metaops_elem_dev_read(b_buf, p2, total_in);
            int in_float = metaops_elem_is_float(in_tc);
            for (int i = 0; i < N; ++i) {
                int64_t a_i = 0, b_i = 0;
                double a_d = 0.0, b_d = 0.0;
                metaops_elem_read_val(a_buf + (size_t)i * (size_t)in_sz, in_tc, &a_i, &a_d);
                metaops_elem_read_val(b_buf + (size_t)i * (size_t)in_sz, in_tc, &b_i, &b_d);
                int r = 0;
                if (in_float) {
                    if (op == METAOPS_ELEM_GE)
                        r = (a_d >= b_d);
                    else if (op == METAOPS_ELEM_GT)
                        r = (a_d > b_d);
                    else if (op == METAOPS_ELEM_LE)
                        r = (a_d <= b_d);
                    else if (op == METAOPS_ELEM_LT)
                        r = (a_d < b_d);
                } else {
                    if (op == METAOPS_ELEM_GE)
                        r = (a_i >= b_i);
                    else if (op == METAOPS_ELEM_GT)
                        r = (a_i > b_i);
                    else if (op == METAOPS_ELEM_LE)
                        r = (a_i <= b_i);
                    else if (op == METAOPS_ELEM_LT)
                        r = (a_i < b_i);
                }
                out_buf[i] = r ? 1 : 0;
            }
            metaops_elem_dev_write(p0, out_buf, total_out);
            if (a_buf != stack_a) free(a_buf);
            if (b_buf != stack_b) free(b_buf);
            if (out_buf != stack_out) free(out_buf);
            return 1;
        }
    }

    {
        const char *bf = strstr(nm, "BinaryFunctorI");
        if (bf) {
            const char *tp = bf + strlen("BinaryFunctorI");
            in_tc = tp[0];
            char in2_tc = tp[1];
            out_tc = tp[2];
            int in_sz = metaops_elem_type_size(in_tc);
            int in2_sz = metaops_elem_type_size(in2_tc);
            int out_sz = metaops_elem_type_size(out_tc);
            if (in_sz <= 0 || in2_sz != in_sz || out_sz <= 0 || !p1 || !p2) return 0;
            op = metaops_elem_functor_kind(nm);
            if (op == METAOPS_ELEM_NONE) return 0;
            if (op == METAOPS_ELEM_EQ && f[0] != 0) op = METAOPS_ELEM_NE;
            size_t total_in = (size_t)N * (size_t)in_sz;
            size_t total_out = (size_t)N * (size_t)out_sz;
            if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL) ||
                total_out > (4ULL * 1024ULL * 1024ULL))
                return 0;
            unsigned char stack_a[4096], stack_b[4096], stack_out[4096];
            unsigned char *a_buf = total_in <= sizeof(stack_a) ? stack_a : (unsigned char *)malloc(total_in);
            unsigned char *b_buf = total_in <= sizeof(stack_b) ? stack_b : (unsigned char *)malloc(total_in);
            unsigned char *out_buf =
                total_out <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_out);
            if (!a_buf || !b_buf || !out_buf) {
                if (a_buf && a_buf != stack_a) free(a_buf);
                if (b_buf && b_buf != stack_b) free(b_buf);
                if (out_buf && out_buf != stack_out) free(out_buf);
                return 0;
            }
            metaops_elem_dev_read(a_buf, p1, total_in);
            metaops_elem_dev_read(b_buf, p2, total_in);
            int in_float = metaops_elem_is_float(in_tc);
            for (int i = 0; i < N; ++i) {
                int64_t a_i = 0, b_i = 0, r_i = 0;
                double a_d = 0.0, b_d = 0.0, r_d = 0.0;
                metaops_elem_read_val(a_buf + (size_t)i * (size_t)in_sz, in_tc, &a_i, &a_d);
                metaops_elem_read_val(b_buf + (size_t)i * (size_t)in_sz, in2_tc, &b_i, &b_d);
                if (in_float) {
                    switch (op) {
                    case METAOPS_ELEM_ADD:
                        r_d = a_d + b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_SUB:
                        r_d = a_d - b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_MUL:
                        r_d = a_d * b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_DIV:
                        r_d = a_d / b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_MAX:
                        r_d = a_d > b_d ? a_d : b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_MIN:
                        r_d = a_d < b_d ? a_d : b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_EQ:
                        r_i = (a_d == b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_NE:
                        r_i = (a_d != b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_LT:
                        r_i = (a_d < b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_LE:
                        r_i = (a_d <= b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_GT:
                        r_i = (a_d > b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_GE:
                        r_i = (a_d >= b_d);
                        r_d = (double)r_i;
                        break;
                    default:
                        break;
                    }
                } else {
                    switch (op) {
                    case METAOPS_ELEM_ADD:
                        r_i = a_i + b_i;
                        break;
                    case METAOPS_ELEM_SUB:
                        r_i = a_i - b_i;
                        break;
                    case METAOPS_ELEM_AND:
                        r_i = a_i & b_i;
                        break;
                    case METAOPS_ELEM_XOR:
                        r_i = a_i ^ b_i;
                        break;
                    case METAOPS_ELEM_OR:
                        r_i = a_i | b_i;
                        break;
                    case METAOPS_ELEM_MUL:
                        r_i = a_i * b_i;
                        break;
                    case METAOPS_ELEM_DIV:
                        r_i = (b_i == 0) ? 0 : (a_i / b_i);
                        break;
                    case METAOPS_ELEM_MAX:
                        r_i = a_i > b_i ? a_i : b_i;
                        break;
                    case METAOPS_ELEM_MIN:
                        r_i = a_i < b_i ? a_i : b_i;
                        break;
                    case METAOPS_ELEM_EQ:
                        r_i = (a_i == b_i);
                        break;
                    case METAOPS_ELEM_NE:
                        r_i = (a_i != b_i);
                        break;
                    case METAOPS_ELEM_LT:
                        r_i = (a_i < b_i);
                        break;
                    case METAOPS_ELEM_LE:
                        r_i = (a_i <= b_i);
                        break;
                    case METAOPS_ELEM_GT:
                        r_i = (a_i > b_i);
                        break;
                    case METAOPS_ELEM_GE:
                        r_i = (a_i >= b_i);
                        break;
                    default:
                        break;
                    }
                    if (op >= METAOPS_ELEM_EQ) r_i = r_i ? 1 : 0;
                    r_d = (double)r_i;
                }
                metaops_elem_write_val(out_buf + (size_t)i * (size_t)out_sz, out_tc, r_i, r_d);
            }
            metaops_elem_dev_write(p0, out_buf, total_out);
            if (a_buf != stack_a) free(a_buf);
            if (b_buf != stack_b) free(b_buf);
            if (out_buf != stack_out) free(out_buf);
            return 1;
        }
    }

    {
        const char *fill = strstr(nm, "FillFunctorI");
        if (fill) {
            in_tc = fill[strlen("FillFunctorI")];
            out_tc = in_tc;
            int esz = metaops_elem_type_size(in_tc);
            if (esz <= 0) return 0;
            int64_t v_i = 0;
            double v_d = 0.0;
            if (!metaops_elem_read_val(f, in_tc, &v_i, &v_d)) return 0;
            size_t total = (size_t)N * (size_t)esz;
            if (total == 0 || total > (4ULL * 1024ULL * 1024ULL)) return 0;
            unsigned char stack_out[4096] = {0};
            unsigned char *out_buf =
                total <= sizeof(stack_out) ? stack_out : (unsigned char *)calloc(total, 1);
            if (!out_buf) return 0;
            for (int i = 0; i < N; ++i) {
                metaops_elem_write_val(out_buf + (size_t)i * (size_t)esz, out_tc, v_i, v_d);
            }
            metaops_elem_dev_write(p0, out_buf, total);
            if (out_buf != stack_out) free(out_buf);
            return 1;
        }
    }

    (void)scalar_off;
    (void)compare_flag;
    return 0;
}

// TensorInfo contains a data pointer, sizes[25], strides[25] and an int dims.
// IndexType controls both arrays and all six scalar size and stride slots.
static uint64_t ctrl_index(const void *p, int width) {
    uint64_t value = 0;
    memcpy(&value, p, width);
    return value;
}

static unsigned char *ctrl_topk_row(const unsigned char *ti, int width, uint64_t row,
                                    uint64_t n, uint64_t stride, int esz) {
    unsigned char *data;
    int dims;
    memcpy(&data, ti, sizeof(data));
    memcpy(&dims, ti + 8 + 50 * width, 4);
    if (!data || dims < 1 || dims > 25 || !stride) return NULL;
    uint64_t off = 0;
    for (int d = dims - 1; d >= 0; --d) {
        uint64_t size = ctrl_index(ti + 8 + d * width, width);
        uint64_t step = ctrl_index(ti + 8 + (25 + d) * width, width);
        uint64_t term;
        if (!size || __builtin_mul_overflow(row % size, step, &term) ||
            __builtin_add_overflow(off, term, &off)) return NULL;
        row /= size;
    }
    uint64_t last;
    if (row || __builtin_mul_overflow(n - 1, stride, &last) ||
        __builtin_add_overflow(off, last, &last) || last >= PTRDIFF_MAX / (uint64_t)esz ||
        !metaops_dev_range_classify(data, (last + 1) * esz)) return NULL;
    return data + off * esz;
}

static int metaops_try_emulate_gather_topk(const char *nm, void **args, int width, int tsz) {
    uint64_t n = ctrl_index(args[1], width), k = ctrl_index(args[2], width);
    uint64_t rows = ctrl_index(args[4], width), stride = ctrl_index(args[5], width);
    uint64_t vs = ctrl_index(args[7], width), is = ctrl_index(args[9], width);
    int largest = *(unsigned char *)args[3];
    if (!n || n > 4096 || !k || k > n || k > 64 || !rows || rows > 65536 / n || largest > 1)
        return 0;
    const char *type = strstr(nm, "gatherTopKI") + strlen("gatherTopKI");
    for (uint64_t row = 0; row < rows; ++row) {
        unsigned char *in = ctrl_topk_row(args[0], width, row, n, stride, tsz);
        unsigned char *values = ctrl_topk_row(args[6], width, row, k, vs, tsz);
        unsigned char *indices = ctrl_topk_row(args[8], width, row, k, is, 8);
        if (!in || !values || !indices) return 0;
        unsigned char best[64][8];
        long double scores[64];
        int64_t positions[64];
        for (uint64_t i = 0; i < n; ++i) {
            unsigned char raw[8];
            if (metaops_read_control(raw, in + i * stride * tsz, tsz)) return 0;
            long double score;
            if (*type == 'N') {
                uint16_t bits;
                memcpy(&bits, raw, 2);
                score = !strncmp(type, "N3c104HalfE", 11) ? metaops_fp16_to_float(bits)
                                                          : metaops_bf16_to_float(bits);
            } else {
                double v;
                int64_t iv;
                if (!metaops_elem_read_val(raw, *type, &iv, &v)) return 0;
                score = metaops_elem_is_float(*type) ? (long double)v : (long double)iv;
            }
            uint64_t j = i < k ? i : k;
            while (j && (largest ? score > scores[j - 1] : score < scores[j - 1])) {
                if (j < k) {
                    scores[j] = scores[j - 1];
                    positions[j] = positions[j - 1];
                    memcpy(best[j], best[j - 1], tsz);
                }
                --j;
            }
            if (j < k) {
                scores[j] = score;
                positions[j] = i;
                memcpy(best[j], raw, tsz);
            }
        }
        for (uint64_t j = 0; j < k; ++j) {
            metaops_elem_dev_write(values + j * vs * tsz, best[j], tsz);
            metaops_elem_dev_write(indices + j * is * 8, &positions[j], 8);
        }
    }
    return 1;
}

/* PyTorch Tensor.scatter_(dim, index, scalar) fill kernel.  Lambda layout:
 * OffsetCalculator<2> @0 (504 bytes), index_ptr @504, index_size @512,
 * self_ptr @528, index_stride @536 (elements), numel @544, src_val @552. */
static int metaops_try_emulate_scatter_fill(void **args, int esz, int isz, int compact) {
    int n = 0;
    memcpy(&n, args[0], 4);
    if (n <= 0 || n > (1 << 20)) return 0;
    const unsigned char *p = (const unsigned char *)args[1];
    MetaOpsOffsetCalc oc;
    if (!metaops_load_offset_calc(p, 2, &oc)) return 0;
    uint64_t prod = 1;
    for (int d = 0; d < oc.dims; ++d) {
        prod *= (uint64_t)oc.sizes[d];
        if (prod > (1ULL << 31)) return 0;
    }
    if (prod < (uint64_t)n) return 0;
    void *index_ptr = NULL, *self_ptr = NULL;
    int64_t index_size, index_stride, numel;
    memcpy(&index_ptr, p + 504, 8);
    memcpy(&index_size, p + 512, 8);
    memcpy(&self_ptr, p + 528, 8);
    memcpy(&index_stride, p + 536, 8);
    memcpy(&numel, p + 544, 8);
    if (!index_ptr || !self_ptr || index_stride <= 0 || numel <= 0) return 0;
    // The compact test descriptor predates the explicit index_size field.
    if (compact) index_size = numel;

    int sk = metaops_dev_range_classify(self_ptr, (size_t)esz);
    int ik = metaops_dev_range_classify(index_ptr, (size_t)isz);
    if (sk == 0 || ik == 0) return 0;

    const unsigned char *src_val = p + 552;
    for (int i = 0; i < n; ++i) {
        uint32_t off0 = metaops_offset_calc_get(&oc, (uint32_t)i, 0);
        uint32_t off1 = metaops_offset_calc_get(&oc, (uint32_t)i, 1);
        int64_t idx = 0;
        const void *ip = (const unsigned char *)index_ptr + off1;
        if (!metaops_dev_range_classify(ip, (size_t)isz)) return 0;
        if (isz == 4) {
            int32_t idx32 = 0;
            metaops_elem_dev_read(&idx32, ip, 4);
            idx = (int64_t)idx32;
        } else {
            metaops_elem_dev_read(&idx, ip, 8);
        }
        uint64_t boff;
        if (idx < 0 || idx >= index_size ||
            __builtin_mul_overflow((uint64_t)idx, (uint64_t)index_stride, &boff) ||
            boff > (PTRDIFF_MAX - (uint64_t)off0) / esz) return 0;
        boff = off0 + boff * esz;
        void *dp = (unsigned char *)self_ptr + boff;
        if (!metaops_dev_range_classify(dp, (size_t)esz)) return 0;
        metaops_elem_dev_write(dp, src_val, (size_t)esz);
    }
    return 1;
}

static int metaops_nocast_copy_elem_size(const char *nm) {
    const char *base = strstr(nm, "gpu_kernel_impl_nocast");
    if (!base) return 0;
    const char *p = strstr(base, "EUl");
    if (!p) return 0;
    p += 3;
    if (strncmp(p, "N3c108BFloat16E", 15) == 0) return 2;
    if (strncmp(p, "N3c104HalfE", 11) == 0) return 2;
    return metaops_elem_type_size(*p);
}

/* Same-dtype contiguous/transpose copies executed through the nocast
 * elementwise path (gpu_kernel_impl_nocast<direct_copy_kernel_cuda<...>>).
 * Lambda layout: OffsetCalculator<2> @0 (504 bytes), data[0] @504,
 * data[1] @512, functor @520. */
static int metaops_try_emulate_nocast_direct_copy(const char *nm, void **args) {
    if (!nm || !args || !args[0] || !args[1]) return 0;
    if (!strstr(nm, "gpu_kernel_impl_nocast") || !strstr(nm, "direct_copy_kernel_cuda")) return 0;
    int n = 0;
    memcpy(&n, args[0], 4);
    if (n <= 0) return 0;
    int esz = metaops_nocast_copy_elem_size(nm);
    if (esz <= 0 || esz > 16) return 0;
    const unsigned char *p = (const unsigned char *)args[1];
    MetaOpsOffsetCalc oc;
    if (!metaops_load_offset_calc(p, 2, &oc)) return 0;
    uint64_t prod = 1;
    for (int d = 0; d < oc.dims; ++d) {
        prod *= (uint64_t)oc.sizes[d];
        if (prod > (1ULL << 30)) return 0;
    }
    if (prod < (uint64_t)n) return 0;
    void *pout = NULL, *pin = NULL;
    memcpy(&pout, p + 504, 8);
    memcpy(&pin, p + 512, 8);
    if (!pout || !pin) return 0;
    // Collapse the common contiguous prefix of the offset calculators.
    // Copy its validity map once per extent, preserving holes in strided views.
    size_t run = 1;
    for (int d = 0; d < oc.dims; ++d) {
        if (oc.sizes[d] == 1) continue;
        if (oc.strides[d][0] != run * esz || oc.strides[d][1] != run * esz) break;
        run *= oc.sizes[d];
    }
    size_t bytes = (size_t)n * esz;
    if (run >= (size_t)n && metaops_dev_range_classify(pout, bytes)) {
        if (n > (1 << 24) || !metaops_dev_range_classify(pin, bytes))
            return !metaops_apply_range(pout, NULL, bytes, -1);
        return !metaops_apply_range(pout, pin, bytes, 0);
    }
    if (n > (1 << 24) || (size_t)n > run * 65536) return 0;
    for (size_t i = 0; i < (size_t)n; i += run) {
        size_t len = ((size_t)n - i < run ? (size_t)n - i : run) * esz;
        void *dp = (char *)pout + metaops_offset_calc_get(&oc, i, 0);
        const void *sp = (char *)pin + metaops_offset_calc_get(&oc, i, 1);
        if (!metaops_dev_range_classify(dp, len) || !metaops_dev_range_classify(sp, len) ||
            metaops_apply_range(dp, sp, len, 0)) return 0;
    }
    return 1;
}

typedef struct { int dims, lanes; } CtrlCat;

// Only the first Dims entries are initialized. Vectorized output sizes count
// vectors, while offsets, concat sizes and numel in the input metadata do not.
static size_t ctrl_cat_count(CtrlCat cat, const void *ts) {
    size_t count = cat.lanes ? cat.lanes : 1;
    uint32_t sizes[4];
    memcpy(sizes, ts, sizeof(sizes));
    for (int d = 0; d < (cat.dims ? cat.dims : 4); ++d)
        if (__builtin_mul_overflow(count, sizes[d], &count)) return 0;
    return count;
}

static int metaops_try_emulate_cat(CtrlCat cat, int esz, unsigned n, void **args) {
    unsigned char *out;
    memcpy(&out, args[0], sizeof(out));
    size_t count = ctrl_cat_count(cat, args[2]);
    if (!count || count > (128u << 20) / esz || !metaops_dev_range_classify(out, count * esz)) return 0;
    int dim;
    uint32_t sizes[4], strides[4], inner;
    memcpy(&dim, args[3], 4);
    if (dim < 0 || dim >= (cat.dims ? cat.dims : 4)) return 0;
    memcpy(sizes, args[2], sizeof(sizes));
    memcpy(strides, (char *)args[2] + 16, sizeof(strides));
    if (cat.dims) memcpy(&inner, args[4], 4);
    else inner = strides[dim]; // Compact registration has only four slots.
    if (!inner) return 0;
    uint64_t row = (uint64_t)sizes[dim] * inner;
    if (cat.lanes) {
        if (dim != cat.dims - 1 || strides[dim] != 1) return 0;
        row = (uint64_t)sizes[dim] * cat.lanes;
    } else if (inner != strides[dim]) return 0;
    if (!row || count % row || row % inner) return 0;
    const size_t outer = count / row;
    const unsigned char *meta = args[1];
    // CatArrInputTensorMetadata<T, unsigned, 128, 1> has four parallel
    // arrays followed by contiguity flags and unused input strides.
    for (unsigned i = 0; i < n; ++i) {
        const unsigned char *in;
        uint32_t offset, size, numel;
        memcpy(&in, meta + 8 * i, 8);
        memcpy(&offset, meta + 1024 + 4 * i, 4);
        memcpy(&size, meta + 1536 + 4 * i, 4);
        memcpy(&numel, meta + 2048 + 4 * i, 4);
        if (!size && !numel) continue;
        uint64_t start = (uint64_t)offset * inner, length = (uint64_t)size * inner;
        if (!length || start > row || length > row - start || length * outer != numel ||
            (cat.lanes && (start % cat.lanes || length % cat.lanes)) ||
            !metaops_dev_range_classify(in, (size_t)numel * esz)) return 0;
        for (size_t j = 0; j < outer; ++j) {
            size_t bytes = length * esz;
            for (size_t done = 0; done < bytes;) {
                size_t chunk = bytes - done;
                if (chunk > (1u << 20)) chunk = 1u << 20;
                if (metaops_apply_range(out + (j * row + start) * esz + done,
                                        in + j * bytes + done, chunk, 0)) return 0;
                done += chunk;
            }
        }
    }
    return 1;
}

// cudaLaunchKernel supplies no length for argv. Resolve the complete ABI
// before touching any slot. Short registered names encode the same layouts
// as their ATen counterparts, without compiler-generated namespace IDs.
typedef enum { CTRL_REDUCE, CTRL_TOPK, CTRL_SCATTER, CTRL_NOCAST, CTRL_ELEMENT, CTRL_CAT } CtrlKind;
typedef struct {
    CtrlKind kind;
    CtrlReduce reduce;
    CtrlCat cat;
    int output_width, pointers, index_width;
    dim3 grid;
    void *argv[10];
    _Alignas(8) unsigned char payload[3072];
    char name[];
} CtrlLaunch;

static const char *ctrl_prefix(const char *name, const char *prefix) {
    size_t n = strlen(prefix);
    return name && !strncmp(name, prefix, n) ? name + n : NULL;
}

// Consume one length-prefixed compiler namespace, only at a namespace boundary.
// On a missing or malformed token leave the cursor for the exact matcher.
static const char *ctrl_skip_anon_ns(const char *p) {
    if (!p || *p < '1' || *p > '9') return p;
    const char *start = p;
    size_t len = 0;
    while (*p >= '0' && *p <= '9') {
        len = len * 10 + (*p++ - '0');
        if (len > 1024) return start;
    }
    const char *id = ctrl_prefix(p, "_GLOBAL__N__");
    if (!id || len <= (size_t)(id - p) || strlen(p) < len) return start;
    for (; id < p + len; ++id)
        if (!((*id >= 'a' && *id <= 'z') || (*id >= 'A' && *id <= 'Z') ||
              (*id >= '0' && *id <= '9') || *id == '_')) return start;
    return p + len;
}

static int ctrl_reduce_layout(const char *nm, size_t *op_size, CtrlReduce *r) {
    if (!strcmp(nm, "reduce_kernel_sum_functor8ReduceOpIl")) {
        *r = (CtrlReduce){METAOPS_REDUCE_SUM, 'l', 'l', 0};
        *op_size = ctrl_reduce_base(r) + 64;
        return 8;
    }
    const char *p = ctrl_prefix(nm, "_ZN2at6native13reduce_kernelILi");
    if (!p) return 0;
    const char *body = ctrl_prefix(p, "512ELi1E");
    if (!body) body = ctrl_prefix(p, "256ELi2E");
    if (!body) body = ctrl_prefix(p, "128ELi4E");
    if (!body || !(p = ctrl_prefix(body, "NS0_8ReduceOpI")) ||
        !*p || !strchr("lifdbh", *p)) return 0;
    char in = *p++;
    p = ctrl_prefix(p, "NS0_14func_wrapper_tI");
    if (!p || !*p || (*p != in && *p != 'b')) return 0;
    char out = *p++;
    int op;
    char suffix[128];
    const char *q;
    if ((q = ctrl_prefix(p, "NS0_"))) {
        q = ctrl_skip_anon_ns(q);
        if ((p = ctrl_prefix(q, "13MaxNanFunctorI"))) op = METAOPS_REDUCE_MAX;
        else if ((p = ctrl_prefix(q, "13MinNanFunctorI"))) op = METAOPS_REDUCE_MIN;
        else return 0;
        snprintf(suffix, sizeof(suffix), "%cEEEEj%cLi4ELi4EEEEEvT1_", in, in);
    } else if ((q = ctrl_prefix(p, "ZNS0_"))) {
        q = ctrl_skip_anon_ns(q);
        if ((p = ctrl_prefix(q, "11sum_functorI"))) op = METAOPS_REDUCE_SUM;
        else if ((p = ctrl_prefix(q, "12prod_functorI"))) op = METAOPS_REDUCE_PROD;
        else return 0;
        snprintf(suffix, sizeof(suffix), "%c%c%cEclERNS_14TensorIteratorEEUl%c%cE_EEj%cLi4ELi4EEEEEvT1_",
                 in, in, in, in, in, in);
    } else if ((q = ctrl_prefix(p, "ZZZNS0_"))) {
        q = ctrl_skip_anon_ns(q);
        if ((p = ctrl_prefix(q, "14or_kernel_cuda"))) op = METAOPS_REDUCE_OR;
        else if ((p = ctrl_prefix(q, "15and_kernel_cuda"))) op = METAOPS_REDUCE_AND;
        else if ((p = ctrl_prefix(q, "16prod_kernel_cuda"))) op = METAOPS_REDUCE_PROD;
        else return 0;
        p = ctrl_prefix(p, "ERNS_14TensorIteratorEENKUlvE_clEvENKUlvE");
        if (!p) return 0;
        // The scalar dispatch lambda discriminator varies with the build.
        while (*p >= '0' && *p <= '9') ++p;
        snprintf(suffix, sizeof(suffix), "_clEvEUl%c%cE_EEj%cLi4ELi4EEEEEvT1_", out, in, out);
    } else return 0;
    if (out != ((op == METAOPS_REDUCE_OR || op == METAOPS_REDUCE_AND) ? 'b' : in) ||
        strcmp(p, suffix)) return 0;
    int width = metaops_elem_type_size(out);
    // Empty wrapper, aligned accumulator identity, then 4-byte aligned ReduceConfig.
    *r = (CtrlReduce){op, in, out, width == 1 ? 4 : 2 * width};
    *op_size = ctrl_reduce_base(r) + 64;
    return width;
}

// Jiterator's extern "C" reduction_prod_kernel takes one ReduceJitOp by value.
// It omits the wrapper. Its identity (one) and accumulator size distinguish
// the supported layouts within their common prefix, before copying the tail.
static int ctrl_jit_prod_layout(const void *arg, size_t *op_size, CtrlReduce *r) {
    if (!arg) return 0;
    uint32_t words[3];
    memcpy(words, arg, sizeof(words));
    char tc;
    if (words[1] == 4 && words[0] == 1) tc = 'i';
    else if (words[1] == 4 && words[0] == 0x3f800000) tc = 'f';
    else if (words[2] == 8 && words[0] == 1 && words[1] == 0) tc = 'l';
    else if (words[2] == 8 && words[0] == 0 && words[1] == 0x3ff00000) tc = 'd';
    else return 0;
    int width = metaops_elem_type_size(tc);
    *r = (CtrlReduce){METAOPS_REDUCE_PROD, tc, tc, width};
    *op_size = ctrl_reduce_base(r) + 64;
    return width;
}

static int ctrl_type(const char *p, const char *end) {
    if (!p) return 0;
    if (metaops_elem_type_size(*p) && !strcmp(p + 1, end)) return metaops_elem_type_size(*p);
    const char *rest = ctrl_prefix(p, "N3c108BFloat16E");
    if (!rest) rest = ctrl_prefix(p, "N3c104HalfE");
    return rest && !strcmp(rest, end) ? 2 : 0;
}

// The final pointer in sbtopk is an optional precomputed kth value. We rank
// the inputs directly, so only slots 0..9 need to be snapshotted.
static int ctrl_topk_layout(const char *nm, int *index_width) {
    *index_width = 4;
    const char *p = ctrl_prefix(nm, "gatherTopKI");
    if (p) return ctrl_type(p, "");
    p = ctrl_prefix(nm, "_ZN2at6native6sbtopk10gatherTopKI");
    int sb = p != NULL;
    if (!sb) p = ctrl_prefix(nm, "_ZN2at6native10gatherTopKI");
    if (!p) return 0;
    int width = metaops_elem_type_size(*p);
    int nested = !width;
    if (nested) {
        const char *t = ctrl_prefix(p, "N3c104HalfE");
        if (!t) t = ctrl_prefix(p, "N3c108BFloat16E");
        if (!t) return 0;
        p = t;
        width = 2;
    } else ++p;
    if (*p == 'm' || *p == 'l') *index_width = 8;
    else if (*p != 'j') return 0;
    p = ctrl_prefix(p + 1, "Li");
    if (!p) return 0;
    if (!strncmp(p, "n1", 2)) p += 2;
    else if (*p >= '1' && *p <= '3') ++p;
    else return 0;
    p = ctrl_prefix(p, "ELb");
    if (!p || (*p != '0' && *p != '1')) return 0;
    p = ctrl_prefix(p + 1, "EEEvNS_4cuda6detail10TensorInfoI");
    if (!p) return 0;
    if (!sb) return !nested && !strcmp(p, "T_T0_EES6_S6_bS6_S6_S7_S6_NS4_IlS6_EES6_") ? width : 0;
    if (nested)
        return !strcmp(p, "KT_T0_EESA_SA_bSA_SA_NS7_IS8_SA_EESA_NS7_IlSA_EESA_PS8_") ? width : 0;
    return !strcmp(p, "KT_T0_EES8_S8_bS8_S8_NS5_IS6_S8_EES8_NS5_IlS8_EES8_PS6_") ||
           !strcmp(p, "T_T0_EES7_S7_bS7_S7_S8_S7_NS5_IlS7_EES7_PS6_") ? width : 0;
}

static int ctrl_scatter_layout(const char *nm, int *index_width) {
    const char *p = ctrl_prefix(nm, "_cuda_scatter_fill_internal_kernelOpaqueTypeILi");
    int compact = p != NULL, local = 0;
    if (!compact) {
        const char *ns = ctrl_prefix(nm, "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8EZNS0_");
        p = ctrl_skip_anon_ns(ns);
        local = p != ns;
        p = ctrl_prefix(p, "34_cuda_scatter_fill_internal_kernelI");
        ns = ctrl_prefix(p, "NS0_");
        if (local) {
            // When both types are local, the second reuses the namespace.
            if (!ns) ns = ctrl_prefix(p, "NS2_");
        } else {
            p = ctrl_skip_anon_ns(ns);
            local = p != ns;
            ns = p;
        }
        p = ctrl_prefix(ns, "10OpaqueTypeILi");
    }
    if (!p || !*p || !strchr("1248", *p)) return 0;
    int width = *p - '0';
    p = ctrl_prefix(p + 1, compact ? "E" : "EEE");
    if (!p || (*p != 'l' && *p != 'i')) return 0;
    *index_width = *p++ == 'l' ? 8 : 4;
    if (compact) return !*p ? width : 0;
    p = ctrl_prefix(p, "EclINS0_12TensorAssignEEEvRNS_14TensorIteratorES");
    if (!p || *p != (local ? '5' : '4')) return 0;
    return !strcmp(p + 1, "_lllRKT_EUliE_EEviT1_") ? width : 0;
}

static int ctrl_nocast_layout(const char *nm) {
    const char *t = ctrl_prefix(nm, "gpu_kernel_impl_nocastEUl");
    if (t) return ctrl_type(t, "_direct_copy_kernel_cuda");
    t = ctrl_prefix(nm, "_ZN2at6native18elementwise_kernelILi128ELi");
    if (!t || (*t != '2' && *t != '4')) return 0;
    t = ctrl_prefix(t + 1, "EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_"
                           "18TensorIteratorBaseEENKUlvE");
    if (!t) return 0;
    // The two lambda discriminators vary with the scalar dispatch case.
    for (int i = 0; i < 2; ++i) {
        while (*t >= '0' && *t <= '9') ++t;
        t = ctrl_prefix(t, i ? "_clEvEUl" : "_clEvENKUlvE");
        if (!t) return 0;
    }
    return ctrl_type(t, "E_EEvS4_RKT_EUliE_EEviT1_");
}

static int ctrl_cat_layout(const char *nm, CtrlCat *cat) {
    const char *p = ctrl_prefix(nm, "CatArrayBatchedCopy_alignedK_contigOpaqueTypeILi");
    if (p) return *p && strchr("1248", *p) && !strcmp(p + 1, "E") ? *p - '0' : 0;
    const char *ns = ctrl_prefix(nm, "_ZN2at6native");
    const char *type = ctrl_skip_anon_ns(ns);
    if (ns == type) return 0;
    p = ctrl_prefix(type, "30CatArrayBatchedCopy_vectorizedI");
    int vectorized = p != NULL;
    if (!p) p = ctrl_prefix(type, "35CatArrayBatchedCopy_alignedK_contigI");
    int aligned = !vectorized && p != NULL;
    if (!p) p = ctrl_prefix(type, "26CatArrayBatchedCopy_contigI");
    p = ctrl_prefix(p, "NS1_10OpaqueTypeILj");
    if (!p || !*p || !strchr("1248", *p)) return 0;
    int width = *p - '0';
    p = ctrl_prefix(p + 1, "EEEjLi");
    if (!p || *p < '1' || *p > '4') return 0;
    cat->dims = *p - '0';
    p = ctrl_prefix(p + 1, "ELi128ELi1");
    if (!p) return 0;
    if (vectorized) {
        char suffix[128];
        cat->lanes = 16 / width;
        snprintf(suffix, sizeof(suffix), "ELi16ELi%dEEEvPcNS1_25CatArrInputTensorMetadataIT_T0_XT2_EXT3_EEE"
                 "NS1_16TensorSizeStrideIS8_Lj4EEEiS8_", cat->lanes);
        if (strcmp(p, suffix)) return 0;
    } else {
        if (aligned) p = ctrl_prefix(p, !strncmp(p, "ELi8", 4) ? "ELi8" : "ELi16");
        if (!p || strcmp(p, "EEEvPT_NS1_25CatArrInputTensorMetadataIS5_T0_XT2_EXT3_EEE"
                            "NS1_16TensorSizeStrideIS8_Lj4EEEiS8_")) return 0;
    }
    return width;
}

static int ctrl_element_tail(const char *p) {
    return p && (!strcmp(p, "0EEEviT0_T1_") || !strcmp(p, "1EEEviT0_T1_"));
}

static int ctrl_element_layout(const char *nm, size_t sizes[10]) {
    const char *p = ctrl_prefix(nm, "vectorized_elementwise_kernel");
    const char *mangled = ctrl_prefix(nm, "_ZN2at6native29vectorized_elementwise_kernelILi");
    if (mangled) {
        if (!*mangled || !strchr("1248", *mangled) || mangled[1] != 'E') return 0;
        const char *lambda = ctrl_prefix(mangled + 2, "ZNS0_");
        if (lambda) {
            const char *t = ctrl_prefix(lambda, "21compare_scalar_kernelI");
            int compare = t != NULL;
            if (!compare) t = ctrl_prefix(lambda, "27converting_copy_kernel_cudaI");
            int w = t ? metaops_elem_type_size(*t) : 0;
            if (!w) return 0;
            const char *tail;
            if (compare) {
                tail = ctrl_prefix(t + 1, "EEvRNS_18TensorIteratorBaseENS0_");
                tail = ctrl_prefix(ctrl_skip_anon_ns(tail), "6OpTypeET_EUl");
            } else {
                if (*t != 'b' && *t != 'i') return 0;
                tail = ctrl_prefix(t + 1, "lEEvRNS_18TensorIteratorBaseEEUl");
            }
            if (!tail || *tail != *t ||
                !ctrl_element_tail(ctrl_prefix(tail + 1, "E_St5arrayIPcLm2EELb"))) return 0;
            sizes[0] = 4;
            sizes[1] = compare ? metaops_elem_align(4, w) + w : 1;
            sizes[2] = 2 * sizeof(void *);
            return compare ? 1 : 8;
        }
        p = ctrl_skip_anon_ns(ctrl_prefix(mangled + 2, "NS0_"));
    }
    if (!p) return 0;
    enum { SCALAR, PAIR, UNARY, COMPARE_SCALAR, COMPARE_PAIR, BINARY };
    static const struct {
        const char *name;
        int arity, capture;
    } layouts[] = {
        {"FillFunctor", 1, SCALAR},
        {"CUDAFunctorOnSelf_add", 2, PAIR}, {"CUDAFunctorOnOther_add", 2, PAIR},
        {"AUnaryFunctor", 2, UNARY}, {"BUnaryFunctor", 2, UNARY},
        {"compare_scalar_kernel", 2, COMPARE_SCALAR},
        {"CUDAFunctor_add", 3, SCALAR}, {"CUDAFunctor_sub", 3, SCALAR},
        {"CompareFunctor", 3, COMPARE_PAIR}, {"BinaryFunctor", 3, BINARY},
    };
    for (size_t i = 0; i < sizeof(layouts) / sizeof(*layouts); ++i) {
        const char *name = layouts[i].name;
        char token[48];
        if (mangled)
            snprintf(token, sizeof(token), "%zu%sI", strlen(name), name);
        else
            snprintf(token, sizeof(token), "%sI", name);
        const char *t = ctrl_prefix(p, token);
        if (!t) continue;
        int w = metaops_elem_type_size(*t);
        if (!w) return 0;
        int arity = layouts[i].arity, capture = layouts[i].capture;
        int output = capture == COMPARE_SCALAR || capture == COMPARE_PAIR ? 1 : w;
        const char *tail = t + 1;
        int functor_size = 1;
        if (capture == UNARY || capture == BINARY) {
            if (t[1] != t[0] || !(output = metaops_elem_type_size(t[2]))) return 0;
            const char *ops[] = {"SubFunctor", "AddFunctor", "MulFunctor", "DivFunctor",
                                 "MaximumFunctor", "MinimumFunctor", "CompareEqFunctor",
                                 "CompareLtFunctor", "CompareLeFunctor", "CompareGtFunctor",
                                 "CompareGeFunctor", "BitwiseAndFunctor", "BitwiseXorFunctor",
                                 "BitwiseOrFunctor"};
            const char *functor = mangled ? ctrl_skip_anon_ns(ctrl_prefix(t + 3, "NS0_")) : t + 3;
            tail = NULL;
            for (size_t j = 0; j < sizeof(ops) / sizeof(*ops); ++j) {
                if (mangled)
                    snprintf(token, sizeof(token), "%zu%sI%cEE", strlen(ops[j]), ops[j], *t);
                else
                    snprintf(token, sizeof(token), "%sI%cE", ops[j], *t);
                if ((tail = ctrl_prefix(functor, token))) {
                    if (!strncmp(ops[j], "Compare", 7) && t[2] != 'b') return 0;
                    if (!strcmp(ops[j], "CompareEqFunctor")) functor_size = 4;
                    break;
                }
            }
            if (!tail) return 0;
        }
        if (mangled) {
            snprintf(token, sizeof(token), "EESt5arrayIPcLm%dEELb", arity);
            tail = ctrl_prefix(tail, token);
            if (!ctrl_element_tail(tail)) return 0;
        } else if (*tail)
            return 0;
        sizes[0] = 4;
        switch (capture) {
        case COMPARE_SCALAR: sizes[1] = metaops_elem_align(4, w) + w; break;
        case COMPARE_PAIR: sizes[1] = 4; break;
        case BINARY: sizes[1] = functor_size; break;
        case SCALAR: sizes[1] = w; break;
        case UNARY: sizes[1] = metaops_elem_align(functor_size, w) + w; break;
        case PAIR: sizes[1] = 2 * w; break;
        }
        sizes[2] = arity * sizeof(void *);
        return output;
    }
    return 0;
}

static void ctrl_invalidate(const void *field, size_t count, size_t width) {
    void *out;
    memcpy(&out, field, sizeof(out));
    if (width && count && count <= SIZE_MAX / width && metaops_dev_range_classify(out, count * width))
        (void)metaops_apply_range(out, NULL, count * width, -1);
}

static void ctrl_fallback(CtrlLaunch *k) {
    void **a = k->argv;
    int n;
    if (k->kind == CTRL_REDUCE) {
        MetaOpsReduceConfig cfg;
        metaops_parse_reduce_config(&k->reduce, a[0], &cfg);
        size_t base = ctrl_reduce_base(&k->reduce);
        if (cfg.num_outputs > 0)
            ctrl_invalidate((char *)a[0] + base + 8, cfg.num_outputs, k->output_width);
    } else if (k->kind == CTRL_TOPK) {
        size_t top = ctrl_index(a[2], k->index_width), slices = ctrl_index(a[4], k->index_width);
        size_t count;
        if (__builtin_mul_overflow(top, slices, &count)) return;
        ctrl_invalidate(a[6], count, k->output_width);
        ctrl_invalidate(a[8], count, 8);
    } else if (k->kind == CTRL_SCATTER) {
        int64_t count;
        memcpy(&count, (char *)a[1] + 544, 8);
        if (count > 0) ctrl_invalidate((char *)a[1] + 528, count, k->output_width);
    } else if (k->kind == CTRL_CAT) {
        ctrl_invalidate(a[0], ctrl_cat_count(k->cat, a[2]), k->output_width);
    } else {
        memcpy(&n, a[0], 4);
        if (n <= 0) return;
        if (k->kind == CTRL_NOCAST) {
            MetaOpsOffsetCalc oc;
            if (!metaops_load_offset_calc(a[1], 2, &oc)) return;
            size_t dense = k->output_width;
            for (int d = 0; d < oc.dims; d++)
                for (int j = 0; j < oc.dims; j++)
                    if (oc.strides[j][0] == dense && oc.sizes[j] > 1) dense *= oc.sizes[j];
            if (dense >= (size_t)n * k->output_width)
                ctrl_invalidate((char *)a[1] + 504, n, k->output_width);
        } else {
            int width = k->output_width;
            if (a[6] && !metaops_dtype_size(*(unsigned char *)a[6], &width)) return;
            ctrl_invalidate(a[2], n, width);
        }
    }
}

static int run_ctrl(void *data) {
    CtrlLaunch *k = data;
    void **a = k->argv;
    const char *nm = k->name;
    virtual_input = ctrl_io_error = 0;
    int ok = 0;
    switch (k->kind) {
    case CTRL_REDUCE: ok = metaops_try_emulate_reduce_kernel(&k->reduce, a[0]); break;
    case CTRL_TOPK: ok = metaops_try_emulate_gather_topk(nm, a, k->index_width, k->output_width); break;
    case CTRL_SCATTER:
        ok = metaops_try_emulate_scatter_fill(a, k->output_width, k->index_width, !strncmp(nm, "_cuda_", 6));
        break;
    case CTRL_NOCAST: ok = metaops_try_emulate_nocast_direct_copy(nm, a); break;
    case CTRL_ELEMENT: ok = metaops_try_emulate_elementwise_kernel(nm, a, k->pointers); break;
    case CTRL_CAT: ok = metaops_try_emulate_cat(k->cat, k->output_width, k->grid.y, a); break;
    }
    // Emulation is optional. The launch boundary always submits modeled time.
    if (!ok || ctrl_io_error || virtual_input) ctrl_fallback(k);
    return 0;
}

static int launch_ctrl(const char *nm, dim3 grid, void **args, void *stream) {
    size_t sizes[10] = {0};
    CtrlKind kind;
    int width = 0;
    if (!nm || !args) return 0;
    int index_width = 0;
    CtrlReduce reduce = {0};
    CtrlCat cat = {0};
    if ((width = ctrl_reduce_layout(nm, &sizes[0], &reduce)) ||
        (!strcmp(nm, "reduction_prod_kernel") &&
         (width = ctrl_jit_prod_layout(args[0], &sizes[0], &reduce)))) {
        kind = CTRL_REDUCE;
    } else if ((width = ctrl_topk_layout(nm, &index_width))) {
        kind = CTRL_TOPK;
        sizes[0] = sizes[6] = sizes[8] = 12 + 50 * index_width;
        sizes[1] = sizes[2] = sizes[4] = sizes[5] = sizes[7] = sizes[9] = index_width;
        sizes[3] = 1;
    } else if ((width = ctrl_scatter_layout(nm, &index_width))) {
        kind = CTRL_SCATTER;
        sizes[0] = 4;
        sizes[1] = 552 + width;
    } else if ((width = ctrl_nocast_layout(nm))) {
        kind = CTRL_NOCAST;
        sizes[0] = 4;
        sizes[1] = 520;
    } else if (control_cast_signature(nm)) {
        kind = CTRL_ELEMENT;
        sizes[0] = 4;
        sizes[1] = 1;
        sizes[2] = 16;
        sizes[5] = sizes[6] = 8;
    } else if ((width = ctrl_element_layout(nm, sizes))) {
        kind = CTRL_ELEMENT;
    } else if ((width = ctrl_cat_layout(nm, &cat))) {
        if (!grid.y || grid.y > 128) return 0;
        kind = CTRL_CAT;
        sizes[0] = 8;
        sizes[1] = 2048 + 4 * grid.y;
        sizes[2] = 32;
        sizes[3] = 4;
        if (cat.dims) sizes[4] = 4;
    } else {
        if (getenv("METAOPS_STRICT")) fprintf(stderr, "[metaops] unmodeled kernel %s\n", nm);
        return 0;
    }
    CtrlLaunch *k = calloc(1, sizeof(*k) + strlen(nm) + 1);
    if (!k) return 2;
    strcpy(k->name, nm);
    // Do not interpret compiler-generated text as a functor name in the worker.
    if (kind == CTRL_ELEMENT) {
        char *p = k->name;
        while (*p) {
            const char *end = ctrl_skip_anon_ns(p);
            if (end == p) ++p;
            else memmove(p, end, strlen(end) + 1);
        }
    }
    k->grid = grid;
    k->kind = kind;
    k->reduce = reduce;
    k->cat = cat;
    k->index_width = index_width;
    k->output_width = width;
    k->pointers = sizes[2] / sizeof(void *);
    size_t pos = 0;
    for (int i = 0; i < 10; i++)
        if (sizes[i]) {
            if (!args[i] || pos + sizes[i] > sizeof(k->payload)) {
                free(k);
                return 0;
            }
            k->argv[i] = k->payload + pos;
            memcpy(k->argv[i], args[i], sizes[i]);
            pos += (sizes[i] + 23) & ~(size_t)7;
        }
    return metaops_kernel(stream, run_ctrl, k);
}
