/* Reduce per-rank control slices without assuming aligned wire buffers. */
static double nccl_elem_to_double(const void *p, int dt) {
    switch (dt) {
    case 0: {
        int8_t v;
        memcpy(&v, p, 1);
        return (double)v;
    }
    case 1: {
        uint8_t v;
        memcpy(&v, p, 1);
        return (double)v;
    }
    case 2: {
        int32_t v;
        memcpy(&v, p, 4);
        return (double)v;
    }
    case 3: {
        uint32_t v;
        memcpy(&v, p, 4);
        return (double)v;
    }
    case 4: {
        int64_t v;
        memcpy(&v, p, 8);
        return (double)v;
    }
    case 5: {
        uint64_t v;
        memcpy(&v, p, 8);
        return (double)v;
    }
    case 6: {
        uint16_t b;
        memcpy(&b, p, 2);
        return (double)metaops_fp16_to_float(b);
    }
    case 7: {
        float v;
        memcpy(&v, p, 4);
        return (double)v;
    }
    case 8: {
        double v;
        memcpy(&v, p, 8);
        return v;
    }
    case 9: {
        uint16_t b;
        memcpy(&b, p, 2);
        return (double)metaops_bf16_to_float(b);
    }
    default:
        return 0.0;
    }
}
static int nccl_dtype_is_fp8(int dt) {
    return dt == 10 || dt == 11;
}

static int reduce_arrays(void *dst, const unsigned char **slots, int nranks, size_t count, int dt, int op) {
    if (!dst || count == 0 || nranks <= 0) return 0;
    if (op < 0 || op > 4) return 4;
    if (nccl_dtype_is_fp8(dt)) return 4;

    if (dt == 0 || dt == 1 || dt == 2 || dt == 3) {
        int is_signed = (dt == 0 || dt == 2);
        int esz = (dt == 0 || dt == 1) ? 1 : 4;
        for (size_t i = 0; i < count; ++i) {
            unsigned char *d = (unsigned char *)dst + i * (size_t)esz;
            if (is_signed) {
                int64_t res = 0;
                switch (op) {
                case 1: {
                    uint64_t prod = 1;
                    for (int r = 0; r < nranks; ++r) {
                        const unsigned char *p = slots[r] + i * (size_t)esz;
                        int64_t v = (esz == 1)
                                        ? (int64_t)(int8_t)p[0]
                                        : (int64_t)(int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                                             ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                        prod *= (uint64_t)v;
                    }
                    res = (int64_t)prod;
                    break;
                }
                case 2:
                case 3: {
                    int have = 0;
                    int64_t best = 0;
                    for (int r = 0; r < nranks; ++r) {
                        const unsigned char *p = slots[r] + i * (size_t)esz;
                        int64_t v = (esz == 1)
                                        ? (int64_t)(int8_t)p[0]
                                        : (int64_t)(int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                                             ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                        if (!have) {
                            best = v;
                            have = 1;
                        } else if (op == 2 ? (v > best) : (v < best))
                            best = v;
                    }
                    res = best;
                    break;
                }
                default: {
                    int64_t acc = 0;
                    for (int r = 0; r < nranks; ++r) {
                        const unsigned char *p = slots[r] + i * (size_t)esz;
                        int64_t v = (esz == 1)
                                        ? (int64_t)(int8_t)p[0]
                                        : (int64_t)(int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                                             ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                        acc += v;
                    }
                    res = (op == 4) ? (acc / nranks) : acc;
                    break;
                }
                }
                if (esz == 1) {
                    int8_t t = (int8_t)res;
                    memcpy(d, &t, 1);
                } else {
                    int32_t t = (int32_t)res;
                    memcpy(d, &t, 4);
                }
            } else {
                uint64_t res = 0;
                switch (op) {
                case 1: {
                    uint64_t prod = 1;
                    for (int r = 0; r < nranks; ++r) {
                        const unsigned char *p = slots[r] + i * (size_t)esz;
                        uint64_t v = (esz == 1) ? (uint64_t)p[0]
                                                : (uint64_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                                             ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                        prod *= v;
                    }
                    res = prod;
                    break;
                }
                case 2:
                case 3: {
                    int have = 0;
                    uint64_t best = 0;
                    for (int r = 0; r < nranks; ++r) {
                        const unsigned char *p = slots[r] + i * (size_t)esz;
                        uint64_t v = (esz == 1) ? (uint64_t)p[0]
                                                : (uint64_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                                             ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                        if (!have) {
                            best = v;
                            have = 1;
                        } else if (op == 2 ? (v > best) : (v < best))
                            best = v;
                    }
                    res = best;
                    break;
                }
                default: {
                    uint64_t acc = 0;
                    for (int r = 0; r < nranks; ++r) {
                        const unsigned char *p = slots[r] + i * (size_t)esz;
                        uint64_t v = (esz == 1) ? (uint64_t)p[0]
                                                : (uint64_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                                             ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                        acc += v;
                    }
                    res = (op == 4) ? (acc / (uint64_t)nranks) : acc;
                    break;
                }
                }
                if (esz == 1) {
                    uint8_t t = (uint8_t)res;
                    memcpy(d, &t, 1);
                } else {
                    uint32_t t = (uint32_t)res;
                    memcpy(d, &t, 4);
                }
            }
        }
        return 0;
    }

    if (dt == 4 || dt == 5) {
        int is_signed = (dt == 4);
        for (size_t i = 0; i < count; ++i) {
            unsigned char *d = (unsigned char *)dst + i * 8;
            if (is_signed) {
                int64_t res = 0;
                switch (op) {
                case 1: {
                    uint64_t prod = 1;
                    for (int r = 0; r < nranks; ++r) {
                        int64_t v;
                        memcpy(&v, slots[r] + i * 8, 8);
                        prod *= (uint64_t)v;
                    }
                    res = (int64_t)prod;
                    break;
                }
                case 2:
                case 3: {
                    int have = 0;
                    int64_t best = 0;
                    for (int r = 0; r < nranks; ++r) {
                        int64_t v;
                        memcpy(&v, slots[r] + i * 8, 8);
                        if (!have) {
                            best = v;
                            have = 1;
                        } else if (op == 2 ? (v > best) : (v < best))
                            best = v;
                    }
                    res = best;
                    break;
                }
                default: {
                    __int128 acc = 0;
                    for (int r = 0; r < nranks; ++r) {
                        int64_t v;
                        memcpy(&v, slots[r] + i * 8, 8);
                        acc += (__int128)v;
                    }
                    res = (int64_t)((op == 4) ? (acc / nranks) : acc);
                    break;
                }
                }
                memcpy(d, &res, 8);
            } else {
                uint64_t res = 0;
                switch (op) {
                case 1: {
                    uint64_t prod = 1;
                    for (int r = 0; r < nranks; ++r) {
                        uint64_t v;
                        memcpy(&v, slots[r] + i * 8, 8);
                        prod *= v;
                    }
                    res = prod;
                    break;
                }
                case 2:
                case 3: {
                    int have = 0;
                    uint64_t best = 0;
                    for (int r = 0; r < nranks; ++r) {
                        uint64_t v;
                        memcpy(&v, slots[r] + i * 8, 8);
                        if (!have) {
                            best = v;
                            have = 1;
                        } else if (op == 2 ? (v > best) : (v < best))
                            best = v;
                    }
                    res = best;
                    break;
                }
                default: {
                    unsigned __int128 acc = 0;
                    for (int r = 0; r < nranks; ++r) {
                        uint64_t v;
                        memcpy(&v, slots[r] + i * 8, 8);
                        acc += (unsigned __int128)v;
                    }
                    res = (uint64_t)((op == 4) ? (acc / (unsigned)nranks) : acc);
                    break;
                }
                }
                memcpy(d, &res, 8);
            }
        }
        return 0;
    }

    if (!(dt >= 6 && dt <= 9)) return 4;
    size_t esz = (dt == 8) ? 8 : ((dt == 7) ? 4 : 2);
    for (size_t i = 0; i < count; ++i) {
        double res = 0.0;
        switch (op) {
        case 1: {
            double prod = 1.0;
            for (int r = 0; r < nranks; ++r) {
                prod *= nccl_elem_to_double(slots[r] + i * esz, dt);
            }
            res = prod;
            break;
        }
        case 2:
        case 3: {
            double best = nccl_elem_to_double(slots[0] + i * esz, dt);
            for (int r = 1; r < nranks; ++r) {
                double v = nccl_elem_to_double(slots[r] + i * esz, dt);
                if (op == 2 ? (v > best) : (v < best)) best = v;
            }
            res = best;
            break;
        }
        default: {
            double acc = 0.0;
            for (int r = 0; r < nranks; ++r) {
                acc += nccl_elem_to_double(slots[r] + i * esz, dt);
            }
            res = (op == 4) ? (acc / (double)nranks) : acc;
            break;
        }
        }
        unsigned char *d = (unsigned char *)dst + i * esz;
        if (dt == 8) {
            memcpy(d, &res, 8);
        } else if (dt == 7) {
            float f = (float)res;
            memcpy(d, &f, 4);
        } else if (dt == 6) {
            uint16_t h = metaops_float_to_fp16((float)res);
            memcpy(d, &h, 2);
        } else {
            uint16_t b = metaops_float_to_bf16((float)res);
            memcpy(d, &b, 2);
        }
    }
    return 0;
}

int metaops_reduce(void *dst, const unsigned char **slots, int n, size_t bytes, int dt, int op) {
    return reduce_arrays(dst, slots, n, bytes / nccl_dtype_bytes(dt), dt, op);
}
