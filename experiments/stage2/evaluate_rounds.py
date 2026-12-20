"""Score every round of one or more loop.py runs on shared fresh seeds.

Plays search over DQN (no V) and search with each round's V on the same
careers, then compares blocks of --block rounds: a block's score on a seed is
the mean over its rounds, which averages out most of the round-to-round noise.

    uv run python experiments/stage2/evaluate_rounds.py --out runs/leveloff \\
        --run runs/stage2=dqn_checkpoint.pt --run runs/stage2_b=runs/stage2_b/dqn.pt

Seeds come from --seeds, or are drawn with secrets.randbits(32), and are kept in
--out/seeds.txt. See docs/mcts-selfplay-tuning.md for results. Finished
players are kept in --out, so a stopped evaluation continues where it left off.
"""

import loop  # isort: skip  (first: it limits BLAS threads before NumPy loads)

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import secrets
import time

import numpy as np


def _seeds(path: pathlib.Path, count: int, source: pathlib.Path | None) -> list[int]:
    if source is not None and not path.exists():
        path.write_text(source.read_text())
    if path.exists():
        seeds = [int(x) for x in path.read_text().split()]
        if len(seeds) != count:
            raise SystemExit(f"{path} holds {len(seeds)} seeds, not {count}")
        return seeds
    used = pathlib.Path(__file__).resolve().parent / "eval_seeds.txt"
    taken = {int(x) for x in used.read_text().split()}
    seeds = []
    while len(seeds) < count:
        seed = secrets.randbits(32)
        if seed not in taken:
            taken.add(seed)
            seeds.append(seed)
    path.write_text(" ".join(map(str, seeds)) + "\n")
    return seeds


def _stats(d: np.ndarray) -> dict:
    mean, se = float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5)
    return {
        "diff": round(mean, 1),
        "se": round(se, 1),
        "ci95": [round(mean - 1.96 * se, 1), round(mean + 1.96 * se, 1)],
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--run", action="append", required=True, metavar="DIR=CHECKPOINT")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--count", type=int, default=800)
    p.add_argument("--seeds", type=pathlib.Path, help="file of seeds to play")
    p.add_argument("--sims", type=int, default=300)
    p.add_argument("--procs", type=int, default=os.cpu_count())
    args = p.parse_args()
    if args.rounds % args.block:
        p.error("--rounds must be a multiple of --block")

    args.out.mkdir(parents=True, exist_ok=True)
    seeds = _seeds(args.out / "seeds.txt", args.count, args.seeds)
    contrasts = []
    for spec in args.run:
        directory, checkpoint = spec.split("=", 1)
        run = pathlib.Path(directory)
        players = []
        with mp.get_context("spawn").Pool(
            args.procs, loop._init_worker, (checkpoint,)
        ) as pool:
            for rnd in range(args.rounds + 1):
                path = args.out / f"{run.name}_r{rnd}.json"
                if path.exists():
                    rows = json.loads(path.read_text())
                else:
                    t = time.perf_counter()
                    vpath = str(run / f"vnet_r{rnd}.pt") if rnd else None
                    rows = loop._strip(loop._run(pool, seeds, vpath, args.sims, False))
                    path.write_text(json.dumps(rows))
                    print(f"{path.name}: {time.perf_counter() - t:.0f}s", flush=True)
                if [r["seed"] for r in rows] != seeds:
                    raise SystemExit(f"{path} was played on other seeds")
                players.append(rows)
        scores = np.array([[r["score"] for r in rows] for rows in players])
        for rnd, rows in enumerate(players):
            entry = {
                "run": run.name,
                "round": rnd,
                "mean": round(float(scores[rnd].mean()), 1),
                "finished": sum(r["ending"] == "finished" for r in rows),
            }
            if rnd:
                entry |= _stats(scores[rnd] - scores[0])
            print(json.dumps(entry), flush=True)
        blocks = scores[1:].reshape(-1, args.block, len(seeds)).mean(1)
        for i, block in enumerate(blocks):
            name = f"rounds {i * args.block + 1}-{(i + 1) * args.block}"
            print(json.dumps({"run": run.name, name: _stats(block - scores[0])}))
        if len(blocks) > 1:
            contrasts.append(blocks[-1] - blocks[-2])
            print(
                json.dumps({"run": run.name, "last block gain": _stats(contrasts[-1])}),
                flush=True,
            )
    if len(contrasts) > 1:
        # Averaged per seed, because the runs share careers.
        print(json.dumps({"all runs, last block gain": _stats(np.mean(contrasts, 0))}))


if __name__ == "__main__":
    main()
