"""Multi-round self-play for stage 2 of issue #37. See docs/mcts-selfplay-tuning.md.

Each round:
  1. play --careers self-play careers with the current bot (round 1: the
     shipped search over DQN; later rounds: search with the latest V),
  2. fit V on the last --buffer-rounds rounds of data (round 1: actual
     outcomes, then n-step; later rounds: n-step, warm-started),
  3. score search with the new V against the baseline (search over DQN) on
     the paired evaluation seeds.

Everything lands in --out: per-round data (data_rK.pkl), weights (vnet_rK.pt),
evaluation rows (eval_baseline.json, eval_rK.json), and summary.jsonl.

    uv run python experiments/stage2/loop.py --out runs/stage2 --procs 64
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import multiprocessing as mp
import pathlib
import pickle
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import selfplay

_Q = None
_V_CACHE: dict[str, object] = {}


def _init_worker(checkpoint: str) -> None:
    global _Q
    torch.set_num_threads(1)
    from umamusime.bots import dqn

    _Q = selfplay.numpy_q(dqn.load_bot(pathlib.Path(checkpoint))._agent._q_network)


def _v(path):
    if path is None:
        return None
    if path not in _V_CACHE:
        _V_CACHE[path] = selfplay.numpy_v(selfplay.load_vnet(path))
    return _V_CACHE[path]


def _job(args):
    seed, vpath, sims, record = args
    started = time.perf_counter()
    out = selfplay.play_career(seed, _Q, _v(vpath), sims=sims, record=record)
    out["seconds"] = time.perf_counter() - started
    return out


def _run(pool, seeds, vpath, sims, record):
    return pool.map(_job, [(s, vpath, sims, record) for s in seeds], chunksize=1)


def _paired(base_rows, rows):
    b = {r["seed"]: r["score"] for r in base_rows}
    d = [r["score"] - b[r["seed"]] for r in rows]
    return {
        "mean": statistics.fmean(r["score"] for r in rows),
        "diff": statistics.fmean(d),
        "se": statistics.stdev(d) / math.sqrt(len(d)),
        "higher": sum(x > 0 for x in d),
        "lower": sum(x < 0 for x in d),
        "finished": sum(r["ending"] == "finished" for r in rows),
        "seconds": statistics.fmean(r["seconds"] for r in rows),
    }


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "records"} for r in rows]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument(
        "--careers", type=int, default=1000, help="self-play careers per round"
    )
    p.add_argument("--procs", type=int, default=os.cpu_count())
    p.add_argument(
        "--sims", type=int, default=300, help="simulations per decision in self-play"
    )
    p.add_argument("--eval-sims", type=int, default=300)
    p.add_argument(
        "--n", type=int, default=8, help="n-step target length, in decisions"
    )
    p.add_argument("--inner-rounds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument(
        "--first-epochs", type=int, default=120, help="epochs for round 1's outcome fit"
    )
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--buffer-rounds", type=int, default=2)
    p.add_argument(
        "--eval-seeds",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "eval_seeds.txt",
    )
    p.add_argument("--eval-count", type=int, default=400)
    p.add_argument("--checkpoint", default="dqn_checkpoint.pt")
    p.add_argument(
        "--seed",
        type=int,
        default=20261218,
        help="root seed for self-play career seeds",
    )
    p.add_argument(
        "--start-round",
        type=int,
        default=1,
        help="resume at this round, reading earlier rounds' V and data from --out",
    )
    p.add_argument(
        "--skip-eval",
        action="store_true",
        help="only play and fit; score the rounds later with evaluate_rounds.py",
    )
    args = p.parse_args()
    if not 1 <= args.start_round <= args.rounds:
        p.error("--start-round must be between 1 and --rounds")
    for rnd in range(args.start_round, args.rounds + 1):
        if args.start_round > 1 and (args.out / f"vnet_r{rnd}.pt").exists():
            p.error(f"round {rnd} already exists in {args.out}")

    args.out.mkdir(parents=True, exist_ok=True)
    summary = (args.out / "summary.jsonl").open("a")

    def log(msg):
        print(msg, flush=True)

    def record(entry):
        summary.write(json.dumps(entry) + "\n")
        summary.flush()
        log(json.dumps(entry))

    eval_seeds = [int(x) for x in args.eval_seeds.read_text().split()][
        : args.eval_count
    ]
    round_streams = np.random.SeedSequence(args.seed).spawn(args.rounds)
    torch.set_num_threads(min(8, args.procs))
    # A resumed run shuffles its fits differently from the run it continues.
    torch.manual_seed(args.seed + args.start_round - 1)
    from umamusime.bots import dqn

    dqn_mlp = dqn.load_bot(pathlib.Path(args.checkpoint))._agent._q_network.cpu()

    with mp.get_context("spawn").Pool(
        args.procs, _init_worker, (args.checkpoint,)
    ) as pool:
        base_path = args.out / "eval_baseline.json"
        if args.skip_eval:
            baseline = []
        elif base_path.exists():
            baseline = json.loads(base_path.read_text())
        else:
            t = time.perf_counter()
            baseline = _strip(_run(pool, eval_seeds, None, args.eval_sims, False))
            base_path.write_text(json.dumps(baseline))
            record(
                {
                    "stage": "baseline",
                    "careers": len(baseline),
                    "mean": statistics.fmean(r["score"] for r in baseline),
                    "finished": sum(r["ending"] == "finished" for r in baseline),
                    "wall_s": round(time.perf_counter() - t),
                }
            )

        vpath = None
        net = selfplay.VNet(dqn_mlp)
        buffer: list[list[dict]] = []
        if args.start_round > 1:
            last = args.start_round - 1
            vpath = str(args.out / f"vnet_r{last}.pt")
            net = selfplay.load_vnet(vpath)
            for rnd in range(max(1, last - args.buffer_rounds + 2), last + 1):
                with (args.out / f"data_r{rnd}.pkl").open("rb") as f:
                    buffer.append(pickle.load(f))
        for rnd in range(args.start_round, args.rounds + 1):
            rng = np.random.default_rng(round_streams[rnd - 1])
            seeds = [int(s) for s in rng.integers(0, 2**32, args.careers)]
            t = time.perf_counter()
            careers = _run(pool, seeds, vpath, args.sims, True)
            with (args.out / f"data_r{rnd}.pkl").open("wb") as f:
                pickle.dump(careers, f)
            record(
                {
                    "stage": "selfplay",
                    "round": rnd,
                    "careers": len(careers),
                    "decisions": sum(len(c["records"]) for c in careers),
                    "mean": statistics.fmean(c["score"] for c in careers),
                    "finished": sum(c["ending"] == "finished" for c in careers),
                    "wall_s": round(time.perf_counter() - t),
                }
            )

            buffer = (buffer + [careers])[-args.buffer_rounds :]
            pooled = [c for chunk in buffer for c in chunk]
            order = np.random.default_rng(rnd).permutation(len(pooled))
            n_val = max(1, len(pooled) // 10)
            val = [pooled[i] for i in order[:n_val]]
            train = [pooled[i] for i in order[n_val:]]
            t = time.perf_counter()
            if rnd == 1:
                selfplay.fit_v(
                    net,
                    train,
                    val,
                    n=None,
                    inner_rounds=1,
                    epochs=args.first_epochs,
                    lr=args.lr,
                    log=log,
                )
            selfplay.fit_v(
                net,
                train,
                val,
                n=args.n,
                inner_rounds=args.inner_rounds,
                epochs=args.epochs,
                lr=args.lr,
                log=log,
            )
            vpath = str(args.out / f"vnet_r{rnd}.pt")
            torch.save(net.state_dict(), vpath)
            fit_s = round(time.perf_counter() - t)
            if args.skip_eval:
                record({"stage": "fit", "round": rnd, "fit_s": fit_s})
                continue

            t = time.perf_counter()
            rows = _strip(_run(pool, eval_seeds, vpath, args.eval_sims, False))
            (args.out / f"eval_r{rnd}.json").write_text(json.dumps(rows))
            record(
                {
                    "stage": "eval",
                    "round": rnd,
                    "fit_s": fit_s,
                    "wall_s": round(time.perf_counter() - t),
                    **_paired(baseline, rows),
                }
            )


if __name__ == "__main__":
    main()
