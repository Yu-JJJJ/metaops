import unittest

from metaops.pp_metrics import critical_exposure, distances, intersection, union


class Metrics(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(intersection(union([(1, 4), (3, 8)]), [(0, 2), (5, 10)]), 4)

    def test_chain(self):
        def e(kind, start, duration):
            return {"kind": kind, "start_us": start, "dur_us": duration}

        self.assertAlmostEqual(
            critical_exposure(
                {
                    0: [e("Compute", 0, 4), e("Send", 4, 6)],
                    1: [e("Compute", 0, 7), e("Recv", 4, 6), e("Compute", 10, 2)],
                }
            ),
            0.003,
        )

    def test_distances(self):
        real = {
            "step_sim_ms": 2,
            "exposed_p2p_ms": 0.3,
            "comm_ms": 0.5,
            "intersection_ms": 0.1,
            "phase_bubble_pct": {"0.steady": 50},
            "ckpt_start_skew_ms": 0.1,
            "progress_error_count": 0,
        }
        result = distances(dict(real, step_sim_ms=2.2, intersection_ms=0.3), real)
        self.assertAlmostEqual(result["step_time_rel_dist"], 0.1)
        self.assertAlmostEqual(result["overlap_ratio_abs_dist"]["ms"], 0.2)
        self.assertIsNone(result["io_pattern_dist"])


def test_merge_and_validate_rank_traces(tmp_path):
    import json

    import pytest

    from metaops.pp_metrics import evaluate

    def trace(rank, mode="io_replay", count=2):
        rows = []
        for step in range(count):
            rows.append(
                json.dumps(
                    {
                        "global_rank": rank,
                        "step": step,
                        "phase": "steady",
                        "stream": 5,
                        "time_mode": mode,
                        "start_us": rank + step * 1000,
                        "dur_us": 500,
                        "kind": "Compute",
                        "error": 0,
                    }
                )
            )
        (tmp_path / f"rank{rank}.jsonl").write_text("\n".join(rows))

    trace(0)
    trace(1)
    path = tmp_path / "perfetto.json"
    metrics = evaluate(tmp_path, path, warmup=0, steady=1, tp=2)
    assert metrics["step_samples_ms"] == [1]
    assert metrics["time_mode"] == "io_replay"
    assert metrics["phase_bubble_pct"] == {"0.steady": 0}
    events = json.loads(path.read_text())["traceEvents"]
    assert [(e["pid"], e["tid"], e["ts"], e["dur"]) for e in events] == [
        (0, 5, 0, 500),
        (0, 5, 1000, 500),
        (1, 5, 1, 500),
        (1, 5, 1001, 500),
    ]
    trace(1, count=1)
    with pytest.raises(ValueError, match="incomplete step"):
        evaluate(tmp_path, warmup=0, steady=1)
    trace(1, mode="paced_exec")
    with pytest.raises(ValueError, match="mixed clock modes"):
        evaluate(tmp_path, warmup=0, steady=1)


def test_object_padding_is_one_shot_and_stream_ordered(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    import torch
    import torch.distributed.distributed_c10d as c10d

    from metaops.object_hints import install_object_hints

    events = []
    tensor = SimpleNamespace(
        is_cuda=True,
        dtype=torch.uint8,
        is_contiguous=lambda: True,
        device=0,
        numel=lambda: 3,
        data_ptr=lambda: 100,
    )

    def clear(*args):
        events.append(args)
        return 0

    def gather(outputs, value=None, **kwargs):
        assert (value or kwargs.get("input_tensor") or kwargs["tensor"]) is tensor
        events.append("gather")

    monkeypatch.setattr(c10d, "_object_to_tensor", lambda: (tensor, 3))
    inputs = {
        "all_gather": "tensor",
        "all_gather_single": "input_tensor",
        "all_gather_into_tensor": "input_tensor",
    }
    for name in inputs:
        monkeypatch.setattr(c10d, name, gather, raising=False)
    monkeypatch.delenv("METAOPS_NCCL_TRANSPORT", raising=False)
    install_object_hints()
    assert c10d.all_gather is gather
    monkeypatch.setenv("METAOPS_NCCL_TRANSPORT", "async_tcp")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=9))
    scope = []

    def control(enabled):
        previous = scope[-1] if scope else 0
        scope.append(enabled)
        return previous

    runtime = SimpleNamespace(cudaMemsetAsync=clear, metaops_cuda_h2d_control=control)
    monkeypatch.setattr(ctypes, "CDLL", lambda _: runtime)
    install_object_hints()
    install_object_hints()
    for name, keyword in inputs.items():
        tensor.numel = lambda: 3
        value, _ = c10d._object_to_tensor()
        assert scope == [1, 0]
        scope.clear()
        value.numel = lambda: 10
        getattr(c10d, name)([], **{keyword: value})
        getattr(c10d, name)([], value)
        assert events == [(103, 0, 7, 9), "gather", "gather"]
        events.clear()


def test_replica_edges_use_communicator_direction_and_peer():
    def event(kind, start, duration, uid, peer=-1):
        return {"kind": kind, "start_us": start, "dur_us": duration, "comm_uid": uid, "peer": peer}

    for kind in ("Collective", "Recv"):
        last = event(kind, 10, 5, "a", 1 if kind == "Recv" else -1)
        actual = event("Send" if kind == "Recv" else kind, 10, 5, "a", 0 if kind == "Recv" else -1)
        unrelated = event(kind, 10, 5, "b", 3 if kind == "Recv" else -1)
        ranks = {
            0: [last, event("Compute", 15, 5, "")],
            1: [event("Recv", 0, 10, "up", 4), actual],
            2: [event("Compute", 9, 1, ""), unrelated],
            3: [event("Compute", 8, 2, ""), event("Send", 10, 5, "a", 2)],
        }
        assert critical_exposure(ranks) == (0.015 if kind == "Recv" else 0.01)


def _object_worker(rank, rendezvous):
    import os

    import torch
    import torch.distributed as dist
    from torch.utils._python_dispatch import TorchDispatchMode

    from metaops.object_hints import install_object_hints

    os.environ["METAOPS_NCCL_TRANSPORT"] = "async_tcp"
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    cleared = []

    class ObservePadding(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.zero_.default and args[0].dtype == torch.uint8:
                cleared.append(args[0].numel())
            return func(*args, **(kwargs or {}))

    try:
        install_object_hints()
        install_object_hints()
        values = ["a", "a" * 101]
        result = [None, None]
        with ObservePadding():
            dist.all_gather_object(result, values[rank])
        assert result == values
        assert cleared == ([] if rank else [100]), cleared
    finally:
        dist.destroy_process_group()


def test_real_object_gather_padding(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_object_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)


def test_async_disables_control_plane(tmp_path):
    from metaops.cuda_interposer import cuda_interposer_env

    env = cuda_interposer_env(
        lib_path=tmp_path / "shim.so",
        base_env={"METAOPS_NCCL_TRANSPORT": "async_tcp", "METAOPS_CUDA_CONTROL_PLANE_CPU": "1"},
    )
    assert env.get("METAOPS_CUDA_CONTROL_PLANE_CPU") != "1"
    assert "_blackbox_hook" not in env.get("PYTHONPATH", "")
