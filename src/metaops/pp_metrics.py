"""Merge per-rank JSONL. Durations in us internally, ms at the report boundary."""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median

P2P = {"Send", "Recv"}
COMM = P2P | {"Collective"}


def union(spans):
    out = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def length(spans):
    return sum(b - a for a, b in spans)


def intersection(a, b):
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def interval(e):
    return e["start_us"], e["start_us"] + e["dur_us"]


def spans(events, kinds):
    return union(interval(e) for e in events if e["kind"] in kinds)


def summarize(rows):
    return {k: median(row[k] for row in rows if k in row) for k in set().union(*rows)}


def step_metrics(ranks, tp):
    values = defaultdict(float)
    bubbles = defaultdict(list)
    ends = []
    for rank, events in ranks.items():
        comp = spans(events, {"Compute"})
        comm = spans(events, COMM)
        p2p = spans(events, P2P)
        active = union(comp + comm)
        if not active:
            raise ValueError(f"no timed work on rank {rank}")
        ends.append(active[-1][1])
        values["comm_ms"] += length(comm) / 1000
        values["intersection_ms"] += intersection(comp, comm) / 1000
        values["p2p_ms"] += length(p2p) / 1000
        for phase in ("warmup", "steady", "cooldown"):
            group = [e for e in events if e["phase"] == phase]
            if not group:
                continue
            lo = min(interval(e)[0] for e in group)
            hi = max(interval(e)[1] for e in group)
            if hi > lo:
                bubbles[f"{rank // tp}.{phase}"].append(
                    100 * (1 - intersection(comp, [(lo, hi)]) / (hi - lo))
                )
    values["overlap_ratio"] = values["intersection_ms"] / values["comm_ms"] if values["comm_ms"] else 0
    values["end_us"] = max(ends)
    values["bubble_pct"] = 100 * (
        1
        - sum(length(spans(es, {"Compute"})) for es in ranks.values())
        / (len(ranks) * (max(ends) - min(e["start_us"] for es in ranks.values() for e in es if e["dur_us"])))
    )
    values["exposed_p2p_ms"] = critical_exposure(ranks)
    return dict(values), {k: sum(v) / len(v) for k, v in bubbles.items()}


def critical_exposure(ranks):
    # Backtrack zero-slack edges. Each logical rendezvous occurs on both
    # participants. Cross rank boundaries only at a shared communication.
    compute = {r: spans(es, {"Compute"}) for r, es in ranks.items()}
    by_end = defaultdict(list)
    shared = defaultdict(set)
    work = []
    identities = []
    for r, events in ranks.items():
        for e in events:
            if not e["dur_us"]:
                continue
            a, b = interval(e)
            item = (b, a, r, e["kind"], len(identities))
            # Sequence numbers belong to a communicator generation and, for
            # P2P, a directed global rank pair. Legacy traces stay rank-local.
            key = None
            if e["kind"] in COMM and e.get("comm_uid"):
                endpoints = ()
                if e["kind"] in P2P:
                    peer = e.get("peer", -1)
                    endpoints = (r, peer) if e["kind"] == "Send" else (peer, r)
                seq = e.get("seq", (round(a, 4), round(b, 4)))
                key = (e["comm_uid"], e.get("generation"), seq, endpoints)
                shared[key].add(r)
            identities.append(key)
            work.append(item)
            by_end[r, round(b, 4)].append(item)
    item = max(work)
    exposed = 0
    while item:
        b, a, r, kind, index = item
        if kind in P2P:
            exposed += b - a - intersection(compute[r], [(a, b)])
        peers = shared.get(identities[index], (r,))
        item = max(
            (
                x
                for p in peers
                for key in range(round(a * 10000) - 1, round(a * 10000) + 2)
                for x in by_end.get((p, key / 10000), ())
                if x[1] < a
            ),
            default=None,
        )
    return exposed / 1000


def evaluate(directory, output=None, warmup=3, steady=10, tp=1):
    steps = defaultdict(lambda: defaultdict(list))
    checkpoints = defaultdict(dict)
    errors = 0
    modes = set()
    files = sorted(Path(directory).glob("rank*.jsonl"))
    if tp <= 0 or steady <= 0 or warmup < 0:
        raise ValueError("expected positive tp and steady, and nonnegative warmup")
    with open(output, "w") if output else nullcontext() as fp:
        first = True
        if fp:
            fp.write('{"traceEvents":[')
        for file in files:
            with file.open() as src:
                for line in src:
                    e = json.loads(line)
                    rank, step = e["global_rank"], e["step"]
                    modes.add(e["time_mode"])
                    errors += e["error"]
                    if isinstance(step, int):
                        steps[step][rank].append(e)
                    if e["kind"] == "Checkpoint":
                        checkpoints[e["ckpt_id"]][rank] = e["start_us"]
                    if fp:
                        if not first:
                            fp.write(",")
                        first = False
                        json.dump(
                            {
                                "ph": "X",
                                "pid": rank,
                                "tid": e["stream"],
                                "name": e["kind"],
                                "ts": e["start_us"],
                                "dur": e["dur_us"],
                                "args": e,
                            },
                            fp,
                            separators=(",", ":"),
                        )
        if fp:
            fp.write("]}")
    if len(modes) != 1 or not files:
        raise ValueError("missing or mixed clock modes")
    rows, phases = [], []
    previous = None
    for step in range(warmup, warmup + steady + 1):
        if len(steps[step]) != len(files):
            raise ValueError(f"incomplete step {step}")
        row, bubble = step_metrics(steps.pop(step), tp)
        end = row.pop("end_us")
        if previous is not None:
            row["step_sim_ms"] = (end - previous) / 1000
            rows.append(row)
            phases.append(bubble)
        previous = end
    skew = [(max(x.values()) - min(x.values())) / 1000 for x in checkpoints.values() if len(x) == len(files)]
    return dict(
        summarize(rows),
        phase_bubble_pct=summarize(phases),
        step_samples_ms=[r["step_sim_ms"] for r in rows],
        ckpt_start_skew_ms=max(skew, default=None),
        progress_error_count=errors,
        time_mode=modes.pop(),
        ranks=len(files),
    )


def distances(sim, real):
    """Return None when a reference is absent. Never count missing I/O as a pass."""

    def delta(key):
        return abs(sim[key] - real[key])

    def rel(key):
        return delta(key) / real[key]

    io = None
    if "io" in sim and "io" in real:
        io = {
            k: abs(sim["io"][k] - real["io"][k])
            for k in [
                "trigger_ms",
                "staging_ms",
                "write_ms",
                "fsync_ms",
                "async_complete_ms",
                "logical_bytes",
            ]
        }
    phases = {
        key: abs(sim["phase_bubble_pct"][key] - value) for key, value in real["phase_bubble_pct"].items()
    }
    return {
        "step_time_rel_dist": rel("step_sim_ms"),
        "pp_bubble_pp_dist": phases,
        "p2p_exposed_dist": (
            {"ms": delta("exposed_p2p_ms")}
            if real["exposed_p2p_ms"] < 1
            else {"relative": rel("exposed_p2p_ms")}
        ),
        "overlap_ratio_abs_dist": (
            {"ms": delta("intersection_ms")} if real["comm_ms"] < 1 else {"ratio": delta("overlap_ratio")}
        ),
        "ckpt_start_skew_dist": (
            delta("ckpt_start_skew_ms") / real["step_sim_ms"]
            if None not in (sim["ckpt_start_skew_ms"], real["ckpt_start_skew_ms"])
            else None
        ),
        "io_pattern_dist": io,
        "progress_error_count": sim["progress_error_count"],
        "logical_bytes_abs_dist": io["logical_bytes"] if io else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--perfetto", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steady", type=int, default=10)
    args = parser.parse_args()
    result = evaluate(args.directory, args.perfetto, warmup=args.warmup, steady=args.steady, tp=args.tp)
    if args.reference:
        result["distances"] = distances(result, json.loads(args.reference.read_text()))
    print(json.dumps(result, indent=2))
