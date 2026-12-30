"""Linux tests for the opt-in FIFO and process transport.

Each rank starts with a fresh ELF loader. The C ABI tests run on CPU CI.
The NCCL integration test also requires a CUDA-built PyTorch wheel.
"""

import ctypes as C
import itertools
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ptr, B, Int, Z = C.c_void_p, C.byref, C.c_int, C.c_size_t
M = 1 << 20
N = 1000000
now = time.monotonic
lib = C.CDLL(None)
folder = Path()
rank = world = 0
case = ""


def until(predicate, timeout=15):
    end = now() + timeout
    while not predicate():
        assert now() < end, "timeout"
        time.sleep(0.001)


def threads():
    names = {}
    for path in Path("/proc/self/task").glob("*/comm"):
        try:
            names[path.read_text().strip()] = path.parent
        except FileNotFoundError:
            pass
    return names


class UID(C.Structure):
    _fields_ = [("data", C.c_char * 128)]


def barrier(name):
    (folder / f"{name}.{rank}").touch()
    until(lambda: all((folder / f"{name}.{i}").exists() for i in range(world)), 60)


def check(rc):
    assert rc == 0, rc


def comm(name, root=0):
    uid, handle = UID(), ptr()
    path = folder / name
    if rank == root:
        check(lib.ncclGetUniqueId(B(uid)))
        path.with_suffix(".tmp").write_bytes(bytes(uid))
        path.with_suffix(".tmp").rename(path)
    else:
        until(path.exists)
        uid = UID.from_buffer_copy(path.read_bytes())
    check(lib.ncclCommInitRank(B(handle), world, uid, rank))
    return handle


def stream():
    s = ptr()
    check(lib.cudaStreamCreate(B(s)))
    return s


def alloc(n):
    p = ptr()
    check(lib.cudaMalloc(B(p), Z(n)))
    return p


def copy(dst, src, n, kind, s=None):
    check(lib.cudaMemcpyAsync(dst, src, Z(n), kind, s))


def copy_control(dst, src, n, s):
    previous = lib.metaops_cuda_h2d_control(1)
    try:
        copy(dst, src, n, 1, s)
    finally:
        lib.metaops_cuda_h2d_control(previous)


def read(src, n, s=None):
    buf = (C.c_ubyte * n)()
    copy(buf, src, n, 2, s)
    return bytes(buf)


def send(buf, n, peer, c, s, dt=1):
    check(lib.ncclSend(buf, Z(n), dt, peer, c, s))


def recv(buf, n, peer, c, s, dt=1):
    check(lib.ncclRecv(buf, Z(n), dt, peer, c, s))


def sync(s):
    check(lib.cudaStreamSynchronize(s))


def cycle():
    c, s = comm("cycle"), stream()
    b = C.c_int(rank)
    recv(B(b), 4, 1 - rank, c, s)
    send(B(b), 4, 1 - rank, c, s)
    t = now()
    assert lib.cudaStreamSynchronize(s) == 999
    assert now() - t < 4


def mesh():
    c, d = comm("world"), comm("second", world - 1)
    a, b = stream(), stream()
    peers = [i for i in range(world) if i != rank]
    count = 128
    outgoing = (C.c_int * (world * count))()
    incoming = (C.c_int * (world * count))()
    event = ptr()
    # Rank 1's b stream has a predecessor on a different Comm. Rank 0
    # must see no rank-1 group data before releasing that predecessor.
    gate = C.c_int(27)
    if rank == 1:
        recv(B(gate), 4, 0, d, b)
    check(lib.cudaEventCreate(B(event)))
    check(lib.ncclGroupStart())
    check(lib.ncclGroupStart())
    for i in peers:
        for j in range(count):
            k = i * count + j
            outgoing[k] = rank * 100000 + i * 1000 + j
            send(B(outgoing, 4 * k), 4, i, c, a)
        send(None, 0, i, c, a)
    check(lib.ncclGroupEnd())
    assert lib.cudaStreamQuery(a) == 0
    for i in reversed(peers):
        for j in range(count):
            recv(B(incoming, 4 * (i * count + j)), 4, i, c, b)
        recv(None, 0, i, c, b)
    check(lib.ncclGroupEnd())
    check(lib.cudaEventRecord(event, a))
    if rank == 1:
        assert lib.cudaEventQuery(event) == lib.cudaStreamQuery(b) == 600
        (folder / "waiting").touch()
    if rank == 0:
        until((folder / "waiting").exists)
        time.sleep(0.08)
        assert lib.cudaEventQuery(event) == 600 and not incoming[count]
        separate = stream()
        send(B(gate), 4, 1, d, separate)
        sync(separate)
    check(lib.cudaEventSynchronize(event))
    sync(b)
    for i in peers:
        assert list(incoming[i * count : (i + 1) * count]) == [
            i * 100000 + rank * 1000 + j for j in range(count)
        ]
    # Exercise reductions, root-only buffers, and destination-dependent slices.
    x = (C.c_int * world)(*(10 * rank + i for i in range(world)))
    y = (C.c_int * world)()
    total = sum(10 * i for i in range(world))
    for name, extra, expected in [
        ("AllGather", (), [10 * i for i in range(world)]),
        ("AllReduce", (0,), [total]),
        ("ReduceScatter", (0,), [total + rank * world]),
        ("Broadcast", (1,), [10]),
        ("Gather", (1,), [10 * i for i in range(world)] if rank == 1 else []),
        ("Scatter", (1,), [10 + rank]),
        ("AlltoAll", (), [10 * i + rank for i in range(world)]),
    ]:
        C.memset(y, 99, C.sizeof(y))
        check(getattr(lib, "nccl" + name)(x, y, Z(1), 2, *extra, d, b))
        sync(b)
        assert list(y)[: len(expected)] == expected, (name, list(y), expected)
    peak = (Z * 4)()
    lib.metaops_cuda_tcp_peaks(peak)
    assert peak[0] == 64 and all(0 < v <= 64 * M for v in peak[1:]), list(peak)

    assert lib.metaops_cuda_tcp_links() == world - 1
    barrier("finish")
    check(lib.ncclCommDestroy(c))
    check(lib.ncclCommDestroy(d))


class Dim(C.Structure):
    _fields_ = [(i, C.c_uint) for i in "xyz"]


def launch(name, s, *args, rows=1):
    fn = ptr(0x12340)
    lib.__cudaRegisterFunction(None, fn, None, name.encode(), 0, None, None, None, None, None)
    argv = (ptr * len(args))(*(C.addressof(a) for a in args))
    check(lib.cudaLaunchKernel(fn, Dim(1, rows, 1), Dim(1, 1, 1), argv, Z(0), s))
    for a in args:
        C.memset(B(a), 0xDB, C.sizeof(a))
    C.memset(argv, 0, C.sizeof(argv))


def kernels():
    import struct

    pack = struct.pack_into
    Long = C.c_int64
    c = comm("kernels")
    a, b = stream(), stream()
    x = alloc(16)
    if rank:
        until((folder / "submitted").exists)
        time.sleep(0.1)
        data = (Long * 2)(2, 11)
        send(data, 16, 0, c, a)
        sync(a)
    else:
        outputs = [alloc(32) for _ in range(7)]
        for dst in outputs:
            check(lib.cudaMemsetAsync(dst, 0, Z(32), b))
        copy(x, (Long * 2)(0, 1), 16, 1, a)
        recv(x, 16, 1, c, a)
        e = ptr()
        check(lib.cudaEventCreate(B(e)))
        check(lib.cudaEventRecord(e, a))
        check(lib.cudaStreamWaitEvent(b, e, 0))
        temp = (C.c_ubyte * 100000)()
        C.memset(temp, 31, len(temp))
        staged = alloc(len(temp))
        copy_control(staged, temp, len(temp), b)
        C.memset(temp, 42, len(temp))
        # ReduceConfig + 404/504 byte OffsetCalculators + aligned tail.
        op = C.create_string_buffer(1040)
        pack("16i", op, 0, 8, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1)
        pack("ii", op, 64, 1, 2)
        pack("i", op, 368, 8)
        pack("QQ", op, 976, x.value, outputs[0].value)
        pack("B", op, 1033, 1)
        pack("i", op, 1036, 1)
        launch("reduce_kernel_sum_functor8ReduceOpIl", b, op)

        def info(p):
            t = C.create_string_buffer(212)
            pack("Qi", t, 0, p.value, 2)
            pack("i", t, 108, 1)
            pack("i", t, 208, 1)
            return t

        launch(
            "gatherTopKIl",
            b,
            info(x),
            Int(2),
            Int(1),
            Int(1),
            Int(1),
            Int(1),
            info(outputs[1]),
            Int(1),
            info(outputs[2]),
            Int(1),
        )
        op = C.create_string_buffer(560)
        pack("ii", op, 0, 1, 1)
        pack("Q", op, 504, x.value)
        pack("QQQQ", op, 528, outputs[3].value, 1, 4, 99)
        launch("_cuda_scatter_fill_internal_kernelOpaqueTypeILi8El", b, Int(1), op)
        op = C.create_string_buffer(520)
        pack("ii", op, 0, 1, 2)
        pack("ii", op, 304, 8, 8)
        pack("QQ", op, 504, outputs[4].value, x.value)
        launch("gpu_kernel_impl_nocastEUll_direct_copy_kernel_cuda", b, Int(2), op)
        launch(
            "vectorized_elementwise_kernelCUDAFunctor_addIl", b, Int(2), Long(1), (ptr * 3)(outputs[5], x, x)
        )
        meta = C.create_string_buffer(2052)
        pack("Q", meta, 0, x.value)
        for i in (1536, 2048):
            pack("i", meta, i, 2)
        launch(
            "CatArrayBatchedCopy_alignedK_contigOpaqueTypeILi8E",
            b,
            ptr(outputs[6].value),
            meta,
            (Int * 8)(2, 1, 1, 1, 1, 1, 1, 1),
            Int(0),
        )
        assert lib.cudaStreamQuery(b) == 600
        (folder / "submitted").touch()
        for dst, expected in zip(outputs, [(13,), (11,), (1,), (0, 0, 99), (2, 11), (4, 22), (2, 11)]):
            got = read(dst, len(expected) * 8, b)
            assert got == bytes((Long * len(expected))(*expected)), (expected, got)
        assert read(staged, len(temp), b) == bytes([31]) * len(temp)
        assert "metaops-ctrl" in threads()
    barrier("kernel_done")
    check(lib.ncclCommDestroy(c))


def mixed_reduce():
    # DP logging packs virtual loss and a real token count into one vector.
    c, s = comm("mixed"), stream()
    x, y = alloc(16), alloc(16)
    for out in (x, y):
        values = (C.c_float * 4)(1 + rank, 20, 100 + rank, 40)
        copy(x, B(values), 16, 1, s)
        for off in (4, 12):
            check(lib.metaops_cuda_h2d_tensor(ptr(x.value + off), Z(4), s))
        check(lib.ncclAllReduce(x, out, Z(4), 7, 0, c, s))
        sync(s)
        result = (C.c_float * 4).from_buffer_copy(read(out, 16, s))
        assert (result[0], result[2]) == (3, 201)
        assert result[1] != 20 and result[3] != 40
    barrier("mixed_done")
    check(lib.ncclCommDestroy(c))


def mixed_disagree():
    c, s = comm("disagree"), stream()
    x = alloc(8)
    copy(x, b"a" * 8, 8, 1, s)
    check(lib.metaops_cuda_h2d_tensor(ptr(x.value + 4 * rank), Z(4), s))
    check(lib.ncclAllReduce(x, x, Z(2), 7, 0, c, s))
    assert lib.cudaStreamSynchronize(s) == 999


def ranges():
    c, d = comm("ranges"), comm("small", 1)
    s, t = stream(), stream()
    peer = 1 - rank
    n = 2 * M
    block = alloc(10 * M)
    view = ptr(block.value + 37)
    dst = ptr(block.value + 4 * M + 17)
    sentinel = b"m" * n
    for i in range(3):
        copy_control(block, b"a" * 37 + sentinel + b"b" * 15, n + 52, s)
        copy(dst, view, n, 3, s)
        assert read(dst, n, s) == sentinel
        check(lib.ncclAllReduce(view, view, Z(n // 2), 9, 0, c, s))
        copy(dst, view, n, 3, s)
        result = read(block, n + 52, s)
        assert result[:37] == b"a" * 37 and result[-15:] == b"b" * 15
        assert result[37:-15] != sentinel
        assert read(dst, 1024, s) != sentinel[:1024]
        check(lib.cudaMemsetAsync(view, 77, Z(n), s))
        assert read(view, n, s) == b"M" * n
        copy_control(view, sentinel, n, s)
        assert read(view, n, s) == sentinel
    # Explicit TENSOR H2D carries no host pointer into the queue.
    check(lib.metaops_cuda_h2d_tensor(view, Z(n), s))
    assert read(view, 1024, s) != sentinel[:1024]
    copy_control(view, sentinel, n, s)
    handle = ptr()
    check(lib.cublasCreate_v2(B(handle)))
    check(lib.cublasSetStream_v2(handle, s))
    check(lib.cublasSgemm_v2(handle, 0, 0, 8, 2, 1, None, None, 8, None, 1, None, view, 16))
    result = read(view, 128, s)
    assert result[:32] != sentinel[:32] and result[64:96] != sentinel[:32]
    assert result[32:64] == result[96:] == sentinel[:32]
    check(lib.cublasDestroy_v2(handle))
    n = 64 * M + 19
    src = alloc(n)
    output = alloc(2 * n)
    valid = n if rank else 213
    # Clear the dirty tail as the object padding hook does after resize_.
    check(lib.cudaMemsetAsync(src, 17, Z(n), s))
    copy_control(src, bytes([rank + 21]) * valid, valid, s)
    if valid < n:
        check(lib.cudaMemsetAsync(ptr(src.value + valid), 0, Z(n - valid), s))
    sync(s)
    check(lib.ncclAllGather(src, output, Z(n), 1, c, s))
    barrier("large")
    msg, reply = C.c_int(51 + rank), C.c_int()
    check(lib.ncclGroupStart())
    send(B(msg), 4, peer, d, t)
    recv(B(reply), 4, peer, d, t)
    check(lib.ncclGroupEnd())
    sync(t)
    assert reply.value == 51 + peer
    sync(s)
    for i in range(2):
        buf = read(ptr(output.value + n * i), n, s)
        k = n if i else 213
        assert buf[:k] == bytes([21 + i]) * k and not any(buf[k:])
    peak = (Z * 4)()
    lib.metaops_cuda_tcp_peaks(peak)
    assert all(0 < v <= 64 * M for v in peak[1:]), list(peak)
    barrier("ranges_done")
    check(lib.ncclCommDestroy(c))
    check(lib.ncclCommDestroy(d))


def uid(name, root=0):
    path = folder / name
    if rank == root:
        u = UID()
        check(lib.ncclGetUniqueId(B(u)))
        temp = folder / (name + "-tmp")
        temp.write_bytes(bytes(u))
        temp.rename(path)
    until(path.exists, 60)
    return UID.from_buffer_copy(path.read_bytes())


def init(name):
    c = ptr()
    check(lib.ncclCommInitRank(B(c), world, uid(name), rank))
    return c


def create(fn):
    h = ptr()
    check(fn(B(h)))
    return h


def collect(c, order, marker=0):
    n = len(order)
    size, me = Int(), Int()
    check(lib.ncclCommCount(c, B(size)))
    check(lib.ncclCommUserRank(c, B(me)))
    assert (size.value, me.value) == (n, order.index(rank))
    s = create(lib.cudaStreamCreate)
    value, total, data = Int(marker + rank), Int(), (Int * n)()
    check(lib.ncclAllReduce(B(value), B(total), Z(1), 2, 0, c, s))
    check(lib.ncclAllGather(B(value), data, Z(1), 2, c, s))
    check(lib.cudaStreamSynchronize(s))
    assert list(data) == [marker + i for i in order], list(data)
    assert total.value == sum(data), total.value
    check(lib.cudaStreamDestroy(s))


def split(c, colors, keys, marker=0):
    child = ptr(123)
    color = colors[rank]
    check(lib.ncclCommSplit(c, color, keys[rank], B(child), None))
    if color < 0:
        assert child.value is None
        return
    order = sorted((i for i in range(world) if colors[i] == color), key=keys.__getitem__)
    collect(child, order, marker)
    for i, r in enumerate(order):
        g, node = Int(), Int()
        check(lib.metaops_cuda_tcp_route(child, i, B(g), B(node)))
        expected = 4 * r + 1 if case == "route" else r
        assert (g.value, node.value) == (expected, expected // 8)
    check(lib.ncclCommDestroy(child))


def scale():
    c = init("world")
    collect(c, range(world))
    split(c, [0] * world, [-i for i in range(world)], 1000)
    barrier("complete")
    check(lib.ncclCommDestroy(c))


def route():
    c = init("world")
    split(c, [1] * 4, [0] * 4)
    split(c, [-1, 2, 2, 2], [0, 7, -1, -1])
    split(c, [3, 2, 3, 2], [1, 0, 0, 0])
    barrier("complete")
    check(lib.ncclCommDestroy(c))


def scalable():
    with ThreadPoolExecutor(2) as pool:
        cs = list(pool.map(init, ["first", "second"]))
        list(pool.map(collect, cs, [range(world)] * 2, [100, 900]))
    ids = (UID * 3)(uid("one"), uid("two", 1), uid("three", 2))
    h = ptr()
    check(lib.ncclCommInitRankScalable(B(h), world, rank, 3, ids, None))
    collect(h, range(world))
    split(h, [i % 2 for i in range(world)], [-i for i in range(world)])
    assert lib.metaops_cuda_tcp_links() == world - 1
    barrier("finish")
    for group in [*cs, h]:
        check(lib.ncclCommDestroy(group))


def fault():
    c = init("world")
    collect(c, range(world))
    if case == "fork":
        check(lib.cudaSetDevice(0))
        before = len(os.listdir("/proc/self/fd"))
        pid = os.fork()
        if not pid:
            err = Int()
            ok = (
                len(os.listdir("/proc/self/fd")) <= before - 4
                and lib.ncclCommGetAsyncError(c, B(err)) == 0
                and err.value == 2
                and lib.ncclCommCount(c, B(Int())) != 0
                and lib.ncclRecv(B(Int()), Z(1), 2, 1 - rank, c, None) != 0
                and lib.cudaDeviceSynchronize() == 999
            )
            signal.alarm(3)
            trace = str(folder / f"rank{rank}.jsonl")
            ok &= not any(os.path.realpath(f) == trace for f in Path("/proc/self/fd").iterdir())
            pipes = [os.pipe() for _ in range(5)]
            nested = os.fork()
            if not nested:
                for rd, wr in pipes:
                    os.write(wr, b"x")
                    if os.read(rd, 1) != b"x":
                        os._exit(2)
                os._exit(0)
            ok &= os.waitpid(nested, 0)[1] == 0
            os._exit(0 if ok else 1)
        assert os.waitpid(pid, 0)[1] == 0
        collect(c, range(world), 100)
        barrier("done")
        check(lib.ncclCommDestroy(c))
        return
    if case == "abort":
        other = init("second")
        collect(other, range(world))
        if rank:
            until((folder / "posted").exists)
            check(lib.ncclCommAbort(c))
            until((folder / "observed").exists)
            return
    if rank and case not in ("race", "abort"):
        until((folder / "posted").exists)
        if case == "half":
            # The sole connected socket is idle. Truncate a header on the wire.
            for path in Path("/proc/self/fd").iterdir():
                try:
                    if not os.readlink(path).startswith("socket:"):
                        continue
                    with socket.fromfd(int(path.name), socket.AF_INET, socket.SOCK_STREAM) as sock:
                        sock.getpeername()
                        sock.sendall(b"x" * 37)
                        sock.shutdown(socket.SHUT_WR)
                        return
                except OSError:
                    continue
            raise AssertionError("no business socket")
        os.kill(os.getpid(), signal.SIGKILL)
    a, b = [create(lib.cudaStreamCreate) for _ in range(2)]
    e, done = [create(lib.cudaEventCreate) for _ in range(2)]
    buf = Int()
    if case == "abort":
        check(lib.ncclGroupStart())
        second = Int()
        check(lib.ncclRecv(B(second), Z(1), 2, 1 - rank, other, b))
    check(lib.ncclRecv(B(buf), Z(1), 2, 1 - rank, c, a))
    if case == "abort":
        check(lib.ncclGroupEnd())
    check(lib.cudaEventRecord(e, a))
    check(lib.cudaStreamWaitEvent(b, e, 0))
    check(lib.cudaEventRecord(done, b))
    assert lib.cudaEventQuery(done) == 600
    t = now()
    with ThreadPoolExecutor(8) as pool:
        waits = [
            pool.submit(fn, arg)
            for fn, arg in [
                (lib.cudaStreamSynchronize, a),
                (lib.cuStreamSynchronize, b),
                (lib.cudaEventSynchronize, done),
                (lib.cuEventSynchronize, done),
            ]
        ]
        if case == "race":
            barrier("armed")
            start = threading.Barrier(4)

            def race(fn, h):
                start.wait()
                check(fn(h))

            jobs = [
                pool.submit(race, fn, h)
                for fn, h in [
                    (lib.ncclCommAbort, c),
                    (lib.cudaEventDestroy, e),
                    (lib.ncclCommDestroy, c),
                    (lib.ncclCommAbort, c),
                ]
            ]
            for job in jobs:
                job.result(3)
        else:
            (folder / "posted").touch()
        assert all(w.result(3) == 999 for w in waits)
    assert now() - t < 4
    err = Int()
    check(lib.ncclCommGetAsyncError(c, B(err)))
    assert err.value == 2
    if case == "abort":
        check(lib.ncclCommGetAsyncError(other, B(err)))
        assert err.value == 2
        (folder / "observed").touch()
        check(lib.ncclCommDestroy(other))
    check(lib.ncclCommAbort(c))
    check(lib.cudaEventDestroy(done))
    if case != "race":
        check(lib.cudaEventDestroy(e))
    for stream in (a, b):
        check(lib.cudaStreamDestroy(stream))


def subgroup(folder, name, rank, size):
    uid, handle = UID(), ptr()
    file = folder / name
    if not rank:
        check(lib.ncclGetUniqueId(B(uid)))
        file.with_suffix(".tmp").write_bytes(bytes(uid))
        file.with_suffix(".tmp").rename(file)
    else:
        until(file.exists)
        uid = UID.from_buffer_copy(file.read_bytes())
    check(lib.ncclCommInitRank(B(handle), size, uid, rank))
    return handle


def delay(us, stream=None):
    check(lib.metaops_cuda_compute(stream, C.c_double(us)))


def frontier():
    check(lib.cudaDeviceSynchronize())
    return lib.metaops_cuda_frontier()


def timing():
    lib.metaops_cuda_frontier.restype = C.c_double
    lib.metaops_cuda_context(3, 7, -1, 2)
    p = alloc(N)
    if case == "pace":
        delay(1)
        time.sleep(0.025)
        assert frontier() == 1
        return
    if case in ("causal", "local_estimate", "eager"):
        group = subgroup(folder, "pair", rank, 2)
        delay(5 if not rank else 100)
        if case == "eager":
            op = lib.ncclSend if not rank else lib.ncclRecv
            check(op(p, N // 4, 7, 1 - rank, group, None))
            expected = 110
        else:
            check(lib.ncclAllReduce(p, p, N // 4, 7, 0, group, None))
            expected = 210 if case == "causal" or rank else 115
        assert math.isclose(frontier(), expected)
    elif case == "chain":
        if rank < 2:
            tp = subgroup(folder, "tp", rank, 2)
            if not rank:
                delay(777)
            check(lib.ncclAllReduce(p, p, N // 4, 7, 0, tp, None))
            assert math.isclose(frontier(), 789)
        if rank:
            pp = subgroup(folder, "pp", rank - 1, 2)
            stream = ptr()
            check(lib.cudaStreamCreate(B(stream)))
            op = lib.ncclSend if rank == 1 else lib.ncclRecv
            check(op(p, N // 4, 7, 2 - rank, pp, stream))
            assert math.isclose(frontier(), 894)
    elif case == "mismatch":
        tp = subgroup(folder, "bad", rank, 2)
        check(lib.ncclAllReduce(p, p, N // 4 - rank, 7, 0, tp, None))
        assert lib.cudaDeviceSynchronize() != 0
    else:
        pp = subgroup(folder, f"pair{rank % 8}", rank // 8, 2)
        delay(20 if rank >= 8 else 3)
        op = lib.ncclRecv if rank >= 8 else lib.ncclSend
        check(op(p, N // 4, 7, 1 - rank // 8, pp, None))
        assert math.isclose(frontier(), 125)
    (folder / f"done{rank}").touch()
    until(lambda: len(list(folder.glob("done*"))) == int(os.environ["WORLD_SIZE"]))


def events():
    # T01/T02/T07. Query without a synchronizing API until progress completes.
    visible = Int()
    check(lib.cudaGetDeviceCount(B(visible)))
    assert visible.value == 2
    c = comm("events")
    a, b = stream(), stream()
    data = alloc(24)
    e = create(lib.cudaEventCreate)
    for i in range(7):
        shape = (C.c_int64 * 3)(42 + i, 7, 8192)
        if rank:
            until((folder / f"ready{i}").exists)
            copy(data, shape, 24, 1, a)
            shape[0] = -1
            send(data, 24, 0, c, a)
            sync(a)
        else:
            recv(data, 24, 1, c, a)
            check(lib.cuEventRecord(e, a))
            check(lib.cudaStreamWaitEvent(b, e, 0))
            assert lib.cudaEventQuery(e) == lib.cuEventQuery(e) == lib.cuStreamQuery(b) == 600
            if not i:
                check(lib.cudaEventRecord(e, None))
                check(lib.cudaEventSynchronize(e))
                assert lib.cudaStreamQuery(b) == 600
            (folder / f"ready{i}").touch()
            until(lambda: lib.cuEventQuery(e) == lib.cudaEventQuery(e) == lib.cudaStreamQuery(b) == 0)
            assert read(data, 24, b) == bytes(shape)
    end = create(lib.cudaEventCreate)
    check(lib.cudaEventRecord(e, b))
    delay(1250, b)
    check(lib.cudaEventRecord(end, b))
    check(lib.cuEventSynchronize(end))
    elapsed = C.c_float()
    check(lib.cuEventElapsedTime(B(elapsed), e, end))
    assert elapsed.value == 1.25
    check(lib.cudaEventDestroy(end))
    check(lib.cudaEventDestroy(e))
    check(lib.cudaFreeAsync(data, b))
    check(lib.cudaDeviceSynchronize())
    barrier("complete")


def duplex():
    # T04a/c and T05. Match opposite communicator orders and grouped duplex.
    x, y = comm("x"), comm("y")
    a, b = stream(), stream()
    value, got = Int(rank + 11), Int()
    recv(B(got), 4, 1 - rank, x if rank else y, a)
    send(B(value), 4, 1 - rank, y if rank else x, b)
    sync(a)
    sync(b)
    assert got.value == 12 - rank
    values = (Int * 2)(rank + 100, rank + 200)
    out = (Int * 2)()
    check(lib.ncclGroupStart())
    for j, h in enumerate((x, y)):
        recv(B(out, 4 * j), 4, 1 - rank, h, a)
    for j, h in [(1, y), (0, x)]:
        send(B(values, 4 * j), 4, 1 - rank, h, a)
    check(lib.ncclGroupEnd())
    sync(a)
    assert list(out) == [101 - rank, 201 - rank]
    barrier("complete")


def overlap():
    x, y = comm("x"), comm("y")
    a, b = stream(), stream()
    value, recvbuf, total = Int(rank + 2), Int(), Int()
    for i in range(6):
        # Force opposite readiness order even though the two streams are independent.
        def reduce_first():
            check(lib.ncclAllReduce(B(value), B(recvbuf), Z(1), 2, 0, x, a))

        def reduce_second():
            check(lib.ncclAllReduce(B(value), B(total), Z(1), 2, 0, y, b))

        def transfer():
            (recv if rank else send)(B(recvbuf if rank else value), 4, 1 - rank, x, a)

        ops = [reduce_first if i % 2 else transfer, reduce_second]
        if rank:
            ops.reverse()
        ops[0]()
        barrier(f"posted{i}")
        # Give the progress threads a chance to send the first votes.
        time.sleep(0.02)
        ops[1]()
        sync(a)
        sync(b)
        assert total.value == 5
        if i % 2 or rank:
            assert recvbuf.value == (5 if i % 2 else 2)
        barrier(f"round{i}")
    # Same submission order, different stream traversal order, same communicator.
    for h in (x, y):
        check(lib.ncclAllReduce(B(value), B(recvbuf), Z(1), 2, 0, x, a))
        check(lib.ncclAllReduce(B(value), B(total), Z(1), 2, 0, h, b))
        sync(b)
        sync(a)
        assert (recvbuf.value, total.value) == (5, 5)
    barrier("complete")


def bandwidth():
    lib.metaops_cuda_frontier.restype = C.c_double
    c, s = comm("network"), stream()
    p = alloc(N * world)
    for name, extra, size, expected in [
        ("Broadcast", (0,), N, (world - 1) * 5 + 100),
        ("Reduce", (0, 0), N, (world - 1) * 5 + 100),
        ("AllReduce", (0,), N, 2 * (world - 1) * (5 + 100 / world)),
        ("AllGather", (), N // world, (world - 1) * (5 + 100 / world)),
        ("ReduceScatter", (0,), N // world, (world - 1) * (5 + 100 / world)),
        ("AlltoAll", (), N // world, (world - 1) * (5 + 100 / world)),
    ]:
        before = frontier()
        check(getattr(lib, "nccl" + name)(p, p, Z(size // 4), 7, *extra, c, s))
        elapsed = frontier() - before
        assert math.isclose(elapsed, expected if world > 1 else 0), (name, elapsed)
    barrier("complete")


def fp8():
    c, s = comm("fp8"), stream()
    p = alloc(N)
    for dtype in (10, 11):
        check(lib.cudaMemsetAsync(p, 11, Z(N), s))
        check(lib.ncclAllReduce(p, p, Z(N), dtype, 0, c, s))
        assert read(p, 8, s) == bytes(8)
        (recv if rank else send)(p, N, 1 - rank, c, s, dtype)
        sync(s)
    assert lib.ncclAllReduce(p, p, Z(N), 12, 0, c, s) == 4
    barrier("complete")


def idle():
    c = ptr()
    check(lib.ncclCommInitRank(B(c), 2, uid("incomplete"), 0))
    check(lib.ncclCommDestroy(c))
    until(lambda: lib.metaops_cuda_tcp_comms() == 0, 2)


def driver():
    c, s = comm("driver"), stream()
    for name in [
        "cuEventQuery",
        "cuStreamQuery",
        "cuEventElapsedTime",
        "cuMemcpyAsync",
        "cuStreamWaitEvent",
        "cuEventRecord",
        "cuStreamSynchronize",
        "cuMemcpyDtoDAsync_v2",
        "cuMemcpyHtoDAsync_v2",
        "cuMemcpyDtoHAsync_v2",
    ]:
        fn = ptr()
        check(lib.cuGetProcAddress(name.encode(), B(fn), 12000, Z(0)))
        assert fn.value == C.cast(getattr(lib, name), ptr).value, name
    value = Int(33)
    device, result = alloc(4), Int()
    for name, dst, src in [
        (b"cuMemcpyHtoDAsync", device, B(value)),
        (b"cuMemcpyDtoHAsync", B(result), device),
    ]:
        check(lib.cuGetProcAddress(name, B(fn), 12000, Z(0)))
        check(C.CFUNCTYPE(Int, ptr, ptr, Z, ptr)(fn.value)(dst, src, 4, s))
    assert result.value == 33
    if not rank:
        recv(B(value), 4, 1, c, s)
        fn = ptr()
        check(lib.cuGetProcAddress(b"cuStreamQuery", B(fn), 12000, Z(0)))
        assert C.CFUNCTYPE(Int, ptr)(fn.value)(s) == 600
        (folder / "pending").touch()
    else:
        until((folder / "pending").exists)
        send(B(value), 4, 0, c, s)
    sync(s)
    barrier("complete")


def operators():
    s, p = stream(), alloc(128)
    h = create(lib.cublasCreate_v2)
    check(lib.cublasSetStream_v2(h, s))
    start, end = create(lib.cudaEventCreate), create(lib.cudaEventCreate)
    check(lib.cudaEventRecord(start, s))

    def dirty():
        check(lib.cudaMemsetAsync(p, 45, Z(128), s))

    def check_cells(*cells):
        expected = bytearray(b"-" * 128)
        for offset, length in cells:
            expected[offset : offset + length] = bytes(length)
        assert read(p, 128, s) == expected

    dirty()
    check(
        lib.cublasSgemmStridedBatched_64(
            h, 0, 0, Z(2), Z(2), Z(2), None, None, Z(2), Z(4), None, Z(2), Z(4), None, p, Z(3), Z(8), Z(2)
        )
    )
    check_cells((0, 8), (12, 8), (32, 8), (44, 8))
    dirty()
    targets = alloc(16)
    copy(targets, (ptr * 2)(p, p.value + 64), 16, 1, s)
    check(lib.cublasSgemmBatched(h, 0, 0, 2, 2, 2, None, None, 2, None, 2, None, targets, 2, 2))
    check_cells((0, 16), (64, 16))
    dirty()
    layout = ptr()
    check(lib.cublasLtMatrixLayoutCreate(B(layout), 0, Z(2), Z(3), Z(4)))
    for attr, val in [(1, Int(1)), (5, Int(2)), (6, Z(12))]:
        check(lib.cublasLtMatrixLayoutSetAttribute(layout, attr, B(val), Z(C.sizeof(val))))
    check(
        lib.cublasLtMatmul(
            None, None, None, None, None, None, None, None, None, None, p, layout, None, None, Z(0), s
        )
    )
    check_cells((0, 12), (16, 12), (48, 12), (64, 12))
    check(lib.cudaEventRecord(end, s))
    sync(s)
    ms = C.c_float()
    check(lib.cudaEventElapsedTime(B(ms), start, end))
    assert ms.value > 0

    def desc(kind):
        d = ptr()
        check(lib.cudnnBackendCreateDescriptor(kind, B(d)))
        return d

    def attr(d, key, kind, *items):
        scalar = {1: Int, 3: C.c_int64, 6: ptr, 15: ptr}[kind]
        check(lib.cudnnBackendSetAttribute(d, key, kind, Z(len(items)), (scalar * len(items))(*items)))

    dirty()
    dnn = create(lib.cudnnCreate)
    check(lib.cudnnSetStream(dnn, s))
    tensor, op, graph, engine, cfg, plan, pack = map(desc, (17, 19, 15, 2, 3, 5, 16))
    attr(tensor, 901, 1, 0)
    attr(tensor, 902, 3, 2, 3)
    attr(tensor, 903, 3, 3, 1)
    attr(tensor, 906, 3, 12)
    attr(op, 1522, 15, tensor)
    attr(graph, 801, 15, op)
    attr(engine, 1300, 15, graph)
    attr(cfg, 300, 15, engine)
    attr(plan, 401, 15, cfg)
    attr(pack, 1000, 3, 12, 10, 11)
    attr(pack, 1001, 6, p.value + 32, p, p.value + 64)
    for d in (tensor, op, graph, engine, cfg):
        check(lib.cudnnBackendDestroyDescriptor(d))
    check(lib.cudaEventRecord(start, s))
    check(lib.cudnnBackendExecute(dnn, plan, pack))
    check(lib.cudaEventRecord(end, s))
    check_cells((32, 24))
    check(lib.cudaEventElapsedTime(B(ms), start, end))
    assert math.isclose(ms.value, 0.025, rel_tol=1e-6)


def large_weights():
    import mmap

    n = 128 * M
    s, dst = stream(), alloc(n)
    check(lib.cudaMemsetAsync(dst, 17, Z(n), s))
    sync(s)
    assert not lib.metaops_cuda_is_host_accessible(dst, Z(64))
    # An unreadable source catches even temporary staging, independently of RSS sampling.
    source = mmap.mmap(-1, n)
    data = ptr(C.addressof(C.c_char.from_buffer(source)))
    check(lib.mprotect(data, Z(n), 0))
    copy(dst, data, n, 1, s)
    assert read(dst, 16, s) == bytes(16)
    check(lib.mprotect(data, Z(n), mmap.PROT_WRITE | mmap.PROT_READ))
    source.close()
    copy(dst, b"x" * 65536, 65536, 1, s)
    assert read(dst, 65536, s) == b"x" * 65536


# Linux PyTorch 2.16 CUDA registration names. Keep these independent of the
# matcher so a truncated symbol or an incorrect substitution fails the test.
REDUCE = "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIlNS0_14func_wrapper_tI"
SUM = REDUCE + "lZNS0_11sum_functorIlllEclERNS_14TensorIteratorEEUlllE_EEjlLi4ELi4EEEEEvT1_"
MAXIMUM = REDUCE + "lNS0_13MaxNanFunctorIlEEEEjlLi4ELi4EEEEEvT1_"
MINIMUM = REDUCE + "lNS0_13MinNanFunctorIlEEEEjlLi4ELi4EEEEEvT1_"
LOGICAL = "ERNS_14TensorIteratorEENKUlvE_clEvENKUlvE2_clEvEUlblE_EEjbLi4ELi4EEEEEvT1_"
ANY = REDUCE + "bZZZNS0_14or_kernel_cuda" + LOGICAL
ALL = REDUCE + "bZZZNS0_15and_kernel_cuda" + LOGICAL
TOPK = (
    "_ZN2at6native6sbtopk10gatherTopKIljLi1ELb0EEEvNS_4cuda6detail10TensorInfoIKT_T0_"
    "EES8_S8_bS8_S8_NS5_IS6_S8_EES8_NS5_IlS8_EES8_PS6_"
)
SCATTER = (
    "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8EZNS0_34_cuda_scatter_fill_internal_kernel"
    "INS0_10OpaqueTypeILi8EEElEclINS0_12TensorAssignEEEvRNS_14TensorIteratorES4_lllRKT_EUliE_EEviT1_"
)
COMPARE = (
    "_ZN2at6native29vectorized_elementwise_kernelILi8EZNS0_21compare_scalar_kernelIlEEvRNS_"
    "18TensorIteratorBaseENS0_50_GLOBAL__N__30bf7ff7_17_CompareKernels_cu_8f1b29aa6OpTypeET_"
    "EUllE_St5arrayIPcLm2EELb0EEEviT0_T1_"
)
CAT = "_ZN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c"
VECTORIZED = (
    CAT + "30CatArrayBatchedCopy_vectorizedINS1_10OpaqueTypeILj8EEEjLi1ELi128ELi1ELi16ELi2EEEv"
    "PcNS1_25CatArrInputTensorMetadataIT_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_"
)
CONTIG = (
    CAT + "26CatArrayBatchedCopy_contigINS1_10OpaqueTypeILj1EEEjLi1ELi128ELi1EEEv"
    "PT_NS1_25CatArrInputTensorMetadataIS5_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_"
)
ALIGNED = (
    CAT.replace("f1f992fe", "ab01cdef") + "35CatArrayBatchedCopy_alignedK_contigINS1_10OpaqueTypeILj8EEE"
    "jLi1ELi128ELi1ELi16EEEvPT_NS1_25CatArrInputTensorMetadataIS5_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_"
)


def launch_guarded(name, s, *args, rows=1):
    """Place each by-value payload immediately before an inaccessible page."""
    import mmap

    page = mmap.PAGESIZE
    with mmap.mmap(-1, 2 * len(args) * page) as region:
        base = C.addressof(C.c_char.from_buffer(region))
        guarded = []
        for i, arg in enumerate(args):
            end = base + (2 * i + 1) * page
            check(lib.mprotect(ptr(end), Z(page), 0))
            size = C.sizeof(arg)
            assert size <= page
            C.memmove(end - size, B(arg), size)
            guarded.append((C.c_ubyte * size).from_address(end - size))
        launch(name, s, *guarded, rows=rows)


def aten_reduce():
    import struct

    pack = struct.pack_into
    s, x, dst = stream(), alloc(32), alloc(16)
    Long = C.c_int64

    def reduce(name, expected, dtype=Long, data=(3, 9, 1, 7), output=None, jit=False):
        source = (dtype * len(data))(*data)
        copy(x, source, C.sizeof(source), 1, s)
        output = output or dtype
        width = C.sizeof(output)
        # ReduceOp has an empty functor before the identity. ReduceJitOp starts at the identity.
        config = max(4, width if jit else 2 * width)
        base = (config + 64 + 404 + 504 + 7) & ~7
        op = C.create_string_buffer(base + 64)
        if jit:
            pack({Long: "q", Int: "i", C.c_float: "f", C.c_double: "d"}[dtype], op, 0, 1)
        pack("16i", op, config, width, len(data), 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1)
        pack("ii", op, config + 64, 1, len(data))
        pack("i", op, config + 368, C.sizeof(dtype))
        pack("QQ", op, base, x.value, dst.value)
        pack("B", op, base + 57, 1)
        pack("i", op, base + 60, 1)
        before = read(dst, 16, s)
        launch_guarded(name, s, op)
        result = read(dst, 16, s)
        assert result == bytes(output(expected)) + before[width:], (name, result, expected)

    # Reuse the same dirty allocation, including the bytes beyond a bool output.
    check(lib.cudaMemsetAsync(dst, 0x5A, Z(16), s))
    reduce(SUM, 20)
    reduce(MAXIMUM, 9)
    reduce(MINIMUM, 1)
    reduce(ANY, True, output=C.c_bool)
    reduce(ALL, False, data=(3, 0, 1, 7), output=C.c_bool)
    reduce(ALL, True, output=C.c_bool)
    reduce(ANY, False, data=(0, 0, 0, 0), output=C.c_bool)
    reduce("reduction_prod_kernel", 189, jit=True)
    # CUDA Jiterator uses the plain C symbol above. Also cover compiled products.
    reduce(SUM.replace("11sum_functor", "12prod_functor"), 42, data=(1, 2, 3, 7))
    product = REDUCE + "lZZZNS0_16prod_kernel_cuda" + LOGICAL.replace("EUlblE_EEjb", "EUlllE_EEjl")
    reduce(product, 189)
    for code, dtype in (("i", Int), ("f", C.c_float), ("d", C.c_double), ("h", C.c_uint8), ("b", C.c_bool)):
        name = MAXIMUM.replace("Il", "I" + code).replace("jlLi", "j" + code + "Li")
        reduce(name, 201, dtype, (3, 201, 1, 7))
        if code in "ifd":
            reduce("reduction_prod_kernel", 189, dtype, jit=True)
    reduce(MAXIMUM.replace("13Max", "18_GLOBAL__N__abcdef13Max"), 9)


def aten_index():
    import struct

    pack = struct.pack_into
    s, x, values, indices = stream(), alloc(32), alloc(16), alloc(16)
    Long = C.c_int64
    copy(x, (Long * 4)(3, 9, 1, 7), 32, 1, s)

    def info(p, index):
        width = C.sizeof(index)
        t = C.create_string_buffer(12 + 50 * width)
        pack("Q", t, 0, p.value)
        for offset in (8, 8 + 25 * width, 8 + 50 * width):
            pack("i", t, offset, 1)
        return t

    nonconst = TOPK.split("IKT_")[0] + "IT_T0_EES7_S7_bS7_S7_S8_S7_NS5_IlS7_EES7_PS6_"
    for name, index, largest in (
        (TOPK, Int, True),
        (TOPK.replace("IljLi1ELb0", "IllLin1ELb1"), Long, False),
        (nonconst, Int, False),
        (TOPK.replace("IljLi", "IlmLi"), Long, True),
    ):
        check(lib.cudaMemsetAsync(values, 0, Z(16), s))
        check(lib.cudaMemsetAsync(indices, 0, Z(16), s))
        launch_guarded(
            name,
            s,
            info(x, index),
            index(4),
            index(2),
            C.c_bool(largest),
            index(1),
            index(1),
            info(values, index),
            index(1),
            info(indices, index),
            index(1),
            ptr(),
        )
        expected = (9, 7) if largest else (1, 3)
        positions = (1, 3) if largest else (2, 0)
        assert read(values, 16, s) == bytes((Long * 2)(*expected))
        assert read(indices, 16, s) == bytes((Long * 2)(*positions))

    local = SCATTER.replace("10OpaqueType", "18_GLOBAL__N__abcdef10OpaqueType").replace("ES4_", "ES5_")
    for name, fill in ((SCATTER, 21), (local, 31)):
        op = C.create_string_buffer(560)
        pack("ii", op, 0, 1, 2)
        pack("ii", op, 304, 0, 8)
        pack("QQ", op, 504, indices.value, 4)
        pack("QQQQ", op, 528, x.value, 1, 4, fill)
        launch_guarded(name, s, Int(2), op)
        assert read(x, 32, s) == bytes((Long * 4)(3, fill, 1, fill))


def aten_element():
    import struct

    pack = struct.pack_into
    s, x, dst = stream(), alloc(32), alloc(64)
    Long = C.c_int64
    copy(x, (Long * 4)(3, 21, 20, 40), 32, 1, s)
    for name in (COMPARE, COMPARE.replace("30bf7ff7", "feedcafe").replace("Lb0E", "Lb1E")):
        check(lib.cudaMemsetAsync(dst, 0, Z(64), s))
        launch_guarded(name, s, Int(4), (Long * 2)(1, 20), (ptr * 2)(dst, x))
        assert read(dst, 4, s) == bytes([0, 1, 0, 1])
    for side in ("A", "B"):
        name = (
            f"_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13{side}UnaryFunctorIllb"
            "NS0_51_GLOBAL__N__c0ffee12_18_CompareEQKernel_cu_d8008c9616CompareGtFunctorIlEEEE"
            "St5arrayIPcLm2EELb0EEEviT0_T1_"
        )
        launch_guarded(name, s, Int(4), (Long * 2)(0, 20), (ptr * 2)(dst, x))
        assert read(dst, 4, s) == bytes([1, 0, 0, 0] if side == "A" else [0, 1, 0, 1])

    for name, size, inner, dtype in (
        (VECTORIZED, 2, 1, Long),
        (VECTORIZED, 2, 2, Long),
        (ALIGNED, 4, 1, Long),
        (CONTIG, 4, 1, C.c_uint8),
    ):
        width = C.sizeof(dtype)
        copy(x, (dtype * 4)(3, 21, 20, 40), 4 * width, 1, s)
        check(lib.cudaMemsetAsync(dst, 0, Z(64), s))
        meta = C.create_string_buffer(2720)
        pack("QQ", meta, 0, x.value + 2 * width, x.value)
        pack("II", meta, 1024, 0, 2 // inner)
        pack("II", meta, 1536, 2 // inner, 2 // inner)
        pack("II", meta, 2048, 2, 2)
        launch_guarded(name, s, ptr(dst.value), meta, (Int * 8)(size, 0, 0, 0, 1), Int(0), Int(inner), rows=2)
        assert read(dst, 4 * width, s) == bytes((dtype * 4)(20, 40, 3, 21))


def control_fallback():
    import mmap
    import struct

    s, x, out, idx = stream(), alloc(16), alloc(16), alloc(16)
    copy(x, (Int * 2)(10, 20), 8, 1, s)
    for side, op, expected in [
        ("B", "Sub", (7, 17)),
        ("A", "Sub", (-7, -17)),
        ("B", "Div", (3, 6)),
        ("A", "Div", (0, 0)),
    ]:
        launch(
            f"vectorized_elementwise_kernel{side}UnaryFunctorIiii{op}FunctorIiE",
            s,
            Int(2),
            (Int * 2)(0, 3),
            (ptr * 2)(out, x),
        )
        assert read(out, 8, s) == bytes((Int * 2)(*expected)), (side, op)
    subtract = (
        "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13BUnaryFunctorIiii"
        "NS0_10SubFunctorIiEEEESt5arrayIPcLm2EELb0EEEviT0_T1_"
    )
    launch(subtract, s, Int(2), (Int * 2)(0, 3), (ptr * 2)(out, x))
    assert read(out, 8, s) == bytes((Int * 2)(7, 17))
    launch("vectorized_elementwise_kernelCUDAFunctor_addIi", s, Int(2), Int(-2), (ptr * 3)(out, x, x))
    assert read(out, 8, s) == bytes((Int * 2)(-10, -20))
    copy(x, (C.c_float * 2)(10, 20), 8, 1, s)
    launch("vectorized_elementwise_kernelCUDAFunctor_addIf", s, Int(2), C.c_float(0.5), (ptr * 3)(out, x, x))
    assert read(out, 8, s) == bytes((C.c_float * 2)(15, 30))
    cast = (
        "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cudaERNS_"
        "18TensorIteratorBaseEENKUlvE1_clEvENKUlvE2_clEvEUllE_St5arrayIPcLm2EELi4E23TrivialOffsetCalculatorILi1EjESB_"
        "NS0_6memory12LoadWithCastILi1EEENSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_"
    )
    # A near-match may have no argument slots at all. Even the timing
    # estimator must leave the inaccessible argument vector alone.
    guard = mmap.mmap(-1, mmap.PAGESIZE)
    argv = ptr(C.addressof(C.c_char.from_buffer(guard)))
    check(lib.mprotect(argv, Z(mmap.PAGESIZE), 0))
    start, end = create(lib.cudaEventCreate), create(lib.cudaEventCreate)
    check(lib.cudaEventRecord(start, s))
    for name in (
        MAXIMUM.replace("Li512E", "Li511E"),
        MINIMUM.replace("T1_", "T2_"),
        ANY.replace("EUlbl", "EUlbi"),
        ALL.replace("jbLi", "jlLi"),
        "reduction_prod_kernel_extra",
        TOPK[:-1],
        TOPK.replace("Lb0", "Lb2"),
        TOPK.replace("IKT_", "IT_"),
        SCATTER.replace("TensorAssign", "ReduceAssign"),
        SCATTER.replace("ES4_", "ES5_"),
        SCATTER.replace("ILi8EEE", "ILi3EEE"),
        COMPARE.replace("50_GLOBAL", "49_GLOBAL"),
        COMPARE.replace("30bf", "3!bf"),
        VECTORIZED.replace("Li16ELi2", "Li16ELi4"),
        VECTORIZED.replace("PcNS1_", "PT_NS1_"),
        ALIGNED + "garbage",
        CONTIG.replace("Li128E", "Li64E"),
        "unrelated_RMSNorm_gatherTopKIf",
        subtract.replace("Lm2E", "Lm3E"),
        cast.replace("LoadWithCast", "LoadNoCast"),
        "other_gatherTopKIl",
        "gatherTopKIl_extra",
        "reduce_kernel_sum_functor8ReduceOpIlX",
        "unrolled_elementwise_kernelTrivialOffsetCalculator_direct_copy_kernel_cuda",
        "vectorized_elementwise_kernelCUDAFunctor_addIinvalid",
    ):
        fn = ptr(0x12340)
        lib.__cudaRegisterFunction(None, fn, None, name.encode(), 0, None, None, None, None, None)
        check(lib.cudaLaunchKernel(fn, Dim(1, 1, 1), Dim(1, 1, 1), argv, Z(0), s))
    check(lib.cudaEventRecord(end, s))
    sync(s)
    guard.close()
    ms = C.c_float()
    check(lib.cudaEventElapsedTime(B(ms), start, end))
    assert ms.value > 0
    assert read(out, 8, s) == bytes((C.c_float * 2)(15, 30))

    copy(x, bytes([1, 0]), 2, 1, s)
    launch(
        cast,
        s,
        Int(2),
        C.c_byte(),
        (ptr * 2)(out, x),
        C.c_byte(),
        C.c_byte(),
        (Int * 2)(11, 1),
        (Int * 2)(4, 8),
    )
    assert read(out, 16, s) == bytes((C.c_int64 * 2)(1, 0))

    def info(p):
        t = C.create_string_buffer(212)
        struct.pack_into("Qi", t, 0, p.value, 2)
        struct.pack_into("i", t, 108, 1)
        struct.pack_into("i", t, 208, 1)
        return t

    check(lib.metaops_cuda_h2d_tensor(x, Z(8), s))
    check(lib.cudaMemsetAsync(idx, 7, Z(16), s))
    launch(
        "_ZN2at6native10gatherTopKIfjLi1ELb1EEEvNS_4cuda6detail10TensorInfoIT_T0_EES6_S6_bS6_S6_S7_S6_NS4_IlS6_EES6_",
        s,
        info(x),
        Int(2),
        Int(1),
        Int(1),
        Int(1),
        Int(1),
        info(out),
        Int(1),
        info(idx),
        Int(1),
    )
    assert read(out, 4, s) == bytes(4)
    assert read(idx, 8, s) == bytes(8)
    for n in (1 << 23, (1 << 24) + 1):
        src, dst = alloc(n * 8), alloc(n * 8)
        check(lib.cudaMemsetAsync(src, 27, Z(n * 8), s))
        check(lib.cudaMemsetAsync(dst, 13, Z(n * 8), s))
        op = C.create_string_buffer(520)
        struct.pack_into("ii", op, 0, 1, n)
        struct.pack_into("ii", op, 304, 8, 8)
        struct.pack_into("QQ", op, 504, dst.value, src.value)
        launch(
            "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_"
            "18TensorIteratorBaseEENKUlvE1_clEvENKUlvE2_clEvEUllE_EEvS4_RKT_EUliE_EEviT1_",
            s,
            Int(n),
            op,
        )
        assert read(ptr(dst.value + n * 8 - 8), 8, s) == bytes([0 if n > 1 << 24 else 27]) * 8
    copy(out, b"ok", 2, 1, s)
    assert read(out, 2, s) == b"ok"


def torch_cuda():
    import torch
    import torch.distributed as dist

    from metaops.object_hints import install_object_hints

    torch.cuda.set_device(rank)
    install_object_hints()
    dist.init_process_group("nccl", init_method=(folder / "store").as_uri(), rank=rank, world_size=world)
    try:
        for length in (7, 65537):
            objects = [{"rank": i, "data": bytes([65 + i]) * (length + 17 * i)} for i in range(world)]
            result = [None] * world
            dist.all_gather_object(result, objects[rank])
            assert result == objects

        t = torch.tensor([3, 9, 1, 7], device="cuda")
        assert t.sum().item() == 20
        assert t.max().item() == 9
        assert t.min().item() == 1
        assert t.any().item() is True
        assert t.all().item() is True
        assert t.prod().item() == 189
        for dtype in (torch.int32, torch.uint8, torch.bool, torch.float32, torch.float64):
            data = [3, 9, 1, 7] if dtype != torch.bool else [True, False, True, True]
            u = torch.tensor(data, device="cuda", dtype=dtype)
            for op in (sum, max, min, any, all, math.prod):
                assert getattr(u, op.__name__)().item() == op(data), (dtype, op.__name__)
            if dtype == torch.uint8:
                assert torch.cat([u, u]).tolist() == data * 2
        values, indices = torch.topk(t, 2)
        assert values.tolist() == [9, 7]
        assert indices.tolist() == [1, 3]
        t.scatter_(0, indices, 21)
        assert t.tolist() == [3, 21, 1, 21]
        assert (t > 20).tolist() == [False, True, False, True]
        assert torch.cat([t, values]).tolist() == [3, 21, 1, 21, 9, 7]
    finally:
        dist.destroy_process_group()


def legacy():
    u = UID()
    check(lib.ncclGetUniqueId(B(u)))
    assert bytes(u).startswith(b"tcp://" if case == "star" else b"/mops_n_")
    assert lib.metaops_cuda_compute(None, C.c_double(1)) != 0
    assert lib.metaops_cuda_tcp_links() == 0
    check(lib.cudaDeviceSynchronize())


def run(shim, folder, case, ranks, density=16):
    folder.mkdir(exist_ok=True)
    processes = []
    try:
        for i, global_rank in enumerate(ranks):
            env = {k: v for k, v in os.environ.items() if not k.startswith("METAOPS_")}
            env.update(
                LD_PRELOAD=str(shim),
                RANK=str(global_rank),
                WORLD_SIZE=str(len(ranks)),
                LOCAL_WORLD_SIZE=str(len(ranks)),
                METAOPS_NCCL_IF_IP="127.0.0.1",
            )
            if case == "star":
                env["METAOPS_NCCL_TCP"] = "1"
            elif case != "shm":
                env.update(
                    METAOPS_NCCL_TRANSPORT="async_tcp",
                    METAOPS_VISIBLE_GPUS="2",
                    METAOPS_SIM_TRACE_DIR=str(folder),
                    METAOPS_COLL_MODE=case if case in ("local_estimate", "strict") else "causal",
                    METAOPS_P2P_MODEL="eager" if case == "eager" else "rendezvous",
                    METAOPS_BIND_ADDR=f"127.0.0.{1 + i // density}",
                    METAOPS_NICS_PER_NODE="2",
                    METAOPS_RDMA_GBPS="40",
                    METAOPS_RDMA_ALPHA_US="5",
                    METAOPS_NVLINK_P2P_GBPS="100",
                    METAOPS_NVLINK_P2P_ALPHA_US="1",
                    METAOPS_TIMEOUT_MS="800" if case in ("cycle", "overlap") else "30000",
                    METAOPS_TIME_MODE={"pace": "paced_exec", "events": "io_replay"}.get(
                        case, "virtual_fidelity"
                    ),
                )
            flags = [] if case == "torch_cuda" else ["-S"]
            with (folder / f"log{i}").open("w") as log:
                processes.append(
                    subprocess.Popen(
                        [sys.executable, *flags, __file__, str(folder), case, str(i)],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        deadline = now() + 100
        for i, proc in enumerate(processes):
            rc = proc.wait(timeout=max(0.1, deadline - now()))
            output = (folder / f"log{i}").read_text()
            assert rc == (-signal.SIGKILL if case == "kill" and i else 0), output
            if case == "pace":
                assert "unreachable=1" in output
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return sorted(
        (e["global_rank"], e["kind"], e["start_us"], e["dur_us"], e["path"])
        for file in folder.glob("rank*.jsonl")
        for e in map(json.loads, file.read_text().splitlines())
        if e["kind"] in ("Send", "Recv", "Collective")
    )


if __name__ == "__main__":
    folder, case, rank = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    world = int(os.environ["WORLD_SIZE"])
    if case == "strict":
        assert lib.ncclGetUniqueId(B(UID())) != 0
    elif case in ("shm", "star"):
        legacy()
    elif case in ("fork", "kill", "half", "race", "abort"):
        fault()
    elif case in ("chain", "pace", "rails", "causal", "local_estimate", "eager", "mismatch"):
        timing()
    else:
        actions = {
            f.__name__: f
            for f in [
                scale,
                route,
                scalable,
                events,
                cycle,
                mesh,
                duplex,
                kernels,
                ranges,
                mixed_reduce,
                mixed_disagree,
                bandwidth,
                overlap,
                idle,
                driver,
                fp8,
                large_weights,
                operators,
                control_fallback,
                torch_cuda,
                aten_reduce,
                aten_index,
                aten_element,
            ]
        }
        actions[case]()
else:
    import pytest

    from metaops.cuda_interposer import build_cuda_interposer

    pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ELF, epoll and futex")

    @pytest.fixture(scope="module")
    def shim(tmp_path_factory):
        return build_cuda_interposer(tmp_path_factory.mktemp("async-shim"))

    def test_torch_cuda_nccl(tmp_path):
        import re

        import torch

        if torch.version.cuda is None:
            pytest.skip("CUDA-built PyTorch required for the LD_PRELOAD NCCL object collective")
        # Match the Runtime ABI of the wheel, including toolkit headers installed by pip.
        major = torch.version.cuda.split(".")[0]
        roots = [Path(p) / "nvidia" / f"cu{major}" for p in sys.path]
        roots.append(Path(os.getenv("CUDA_HOME", "/usr/local/cuda")))
        roots.extend(Path(p) / "triton/backends/nvidia" for p in sys.path)
        include = None
        for root in roots:
            header = root / "include/cuda_runtime_api.h"
            if not header.is_file() or not (header.parent / "crt/host_defines.h").is_file():
                continue
            if re.search(rf"^#define\s+CUDART_VERSION\s+{major}\d{{3}}\b", header.read_text(), re.MULTILINE):
                include = header.parent
                break
        if include is None and major != "12":
            pytest.fail(f"CUDA {major} runtime and CRT headers required to build the matching preload shim")
        so = build_cuda_interposer(tmp_path / "shim", cuda_include_dir=include)
        run(so, tmp_path, "torch_cuda", [0, 1])

    @pytest.mark.parametrize(
        "case",
        [
            "shm",
            "star",
            "strict",
            "pace",
            "idle",
            "large_weights",
            "control_fallback",
            "operators",
            "aten_reduce",
            "aten_index",
            "aten_element",
        ],
    )
    def test_modes(shim, tmp_path, case):
        run(shim, tmp_path, case, [0])

    @pytest.mark.parametrize(
        "case",
        [
            "events",
            "cycle",
            "duplex",
            "kernels",
            "ranges",
            "mixed_reduce",
            "mixed_disagree",
            "fork",
            "kill",
            "half",
            "race",
            "abort",
            "mismatch",
            "causal",
            "local_estimate",
            "eager",
        ],
    )
    def test_pair(shim, tmp_path, case):
        run(shim, tmp_path, case, [0, 9] if case in ("causal", "local_estimate", "eager") else [0, 1])

    @pytest.mark.parametrize(
        "case,n", [("mesh", 4), ("route", 4), ("scalable", 8), ("scale", 65), ("scale", 128)]
    )
    def test_communicators(shim, tmp_path, case, n):
        run(shim, tmp_path, case, [4 * i + 1 for i in range(n)] if case == "route" else range(n))

    def test_causal_chain(shim, tmp_path):
        chain = run(shim, tmp_path, "chain", [1, 6, 11])
        assert len(chain) == 4 and chain[-1][2:] == (789, 105, "RDMA")

    def test_static_share(shim, tmp_path):
        a = run(shim, tmp_path / "one", "rails", range(16))
        b = run(shim, tmp_path / "two", "rails", range(16), 8)
        assert a == b and len(a) == 16
        assert all(e[2:] == (20, 105, "RDMA") for e in a)
        assert sum(N / (e[3] - 5) / 1000 for e in a if e[1] == "Send") == 80

    @pytest.mark.parametrize("n", [1, 2, 4])
    def test_bandwidth(shim, tmp_path, n):
        run(shim, tmp_path, "bandwidth", [9 * i for i in range(n)])

    @pytest.mark.parametrize("case", ["overlap", "driver", "fp8"])
    def test_remote_streams(shim, tmp_path, case):
        run(shim, tmp_path, case, [0, 9])
        for r in [0, 9]:
            nodes = [json.loads(row) for row in (tmp_path / f"rank{r}.jsonl").read_text().splitlines()]
            comms = [e for e in nodes if e["kind"] in ("Send", "Recv", "Collective")]
            assert all(
                e["comm_uid"] and e["peer"] == (-1 if e["kind"] == "Collective" else 9 - r) for e in comms
            )
            if case == "fp8":
                assert [e["dur_us"] for e in comms] == [110, 105, 110, 105]
            if case == "overlap":
                assert len({e["comm_uid"] for e in comms}) == 2
                ordered = sorted(comms, key=lambda e: e["start_us"])
                for prev, cur in itertools.pairwise(ordered):
                    assert cur["start_us"] + 1e-5 >= prev["start_us"] + prev["dur_us"]

    def test_large_collective_resources_and_interrupted_accept(tmp_path):
        # Exercise the 256+ rank boundary without allocating a full mesh or
        # hundreds of megabytes of actual control data on each rank.
        csrc = Path(__file__).parents[1] / "src/metaops/csrc"
        probe = tmp_path / "probe.c"
        probe.write_text(r"""
#define _GNU_SOURCE
#include <sys/socket.h>
#include <assert.h>
#include <errno.h>
static int attempts;
static int interrupted(int fd, struct sockaddr *a, socklen_t *b, int flags) {
    (void)fd; (void)a; (void)b; (void)flags;
    errno = ++attempts == 1 ? EINTR : EAGAIN;
    return -1;
}
#define accept4 interrupted
#include "metaops_tcp_transport.c"
int main(void) {
    assert(accept_client() == -1 && attempts == 2);
    for (int n = 256; n <= 1024; n *= 2) {
        MetaOpsComm c = {.n = n};
        State s = {.mode = 1, .voted = 1};
        Request r = {.comm = &c, .state = &s, .kind = ALLREDUCE, .bytes = CHUNK, .dtype = 4};
        size_t len = chunk(&r);
        assert(len && len % 8 == 0 && len <= PAYLOAD_LIMIT / (n + 1));
        scratch = PAYLOAD_LIMIT;
        assert(reserve_scratch(&r, &s) == 0 && !s.slots && !s.allocated);
        scratch = 0;
        assert(reserve_scratch(&r, &s) == 1 && s.slots && scratch == len * (n + 1));
        free(s.slots);
        for (s.offset = 0; s.offset < CHUNK; ) {
            size_t next = chunk(&r);
            assert(next && next <= len && next % 8 == 0);
            s.offset += next;
        }
        assert(s.offset == CHUNK);
    }
}
""")
        binary = tmp_path / "probe"
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-I",
                csrc,
                "-ffunction-sections",
                "-Wl,--gc-sections",
                probe,
                "-lm",
                "-pthread",
                "-o",
                binary,
            ],
            check=True,
        )
        subprocess.run([binary], check=True)
