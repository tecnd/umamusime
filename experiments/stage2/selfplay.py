"""Stage 2 of issue #37: learn a state-value network from search self-play.

Experiment code, not part of the package. See experiments/stage2/HANDOFF.md.

The search is the shipped MCTS-over-DQN bot (umamusime.bots.mcts_dqn) with one
change: when a value network V is given, a decision state is worth
score + V(s), and an unvisited action starts at score + V(s) + Q(s,a) - max Q(s).
The DQN's Q-values are kept only to rank actions (priors and those starting
estimates). Without V the bot is the shipped search.

Both networks run in NumPy (about 30% faster per game than the shipped Torch
call), and one observation is built per expansion for both.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from umamusime.bots import base, mcts_dqn
from umamusime.rng import split_rngs

# V predicts score still to come in thousands of points.
SCALE = 1000.0
# Sample the action in proportion to root visits for this many opening
# decisions of each self-play career, for some variety in the data.
EXPLORE_DECISIONS = 10


def _linears(module: nn.Module) -> list[nn.Linear]:
    return [m for m in module.modules() if isinstance(m, nn.Linear)]


class VNet(nn.Module):
    """State value, warm-started from the DQN's hidden layers.

    The output layer starts as the average of the DQN's action outputs, so a
    fresh VNet predicts roughly the DQN's mean Q.
    """

    def __init__(
        self, dqn_mlp: nn.Module | None = None, hidden: int = 64, inputs: int = 115
    ):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.head = nn.Linear(hidden, 1)
        if dqn_mlp is not None:
            first, second, last = _linears(dqn_mlp)
            self.trunk[0].load_state_dict(first.state_dict())
            self.trunk[2].load_state_dict(second.state_dict())
            with torch.no_grad():
                self.head.weight.copy_(last.weight.mean(0, keepdim=True) / SCALE)
                self.head.bias.copy_(last.bias.mean().reshape(1) / SCALE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score still to come, in score points."""
        return self.head(self.trunk(x))[..., 0] * SCALE


def load_vnet(path: str) -> VNet:
    net = VNet()
    net.load_state_dict(torch.load(path))
    return net.eval()


class NumpyMLP:
    """A ReLU MLP's linear layers evaluated in NumPy (float64)."""

    def __init__(self, module: nn.Module, output_scale: float = 1.0) -> None:
        self._layers = [
            (
                m.weight.detach().cpu().numpy().T.astype(np.float64),
                m.bias.detach().cpu().numpy().astype(np.float64),
            )
            for m in _linears(module)
        ]
        weight, bias = self._layers[-1]
        self._layers[-1] = (weight * output_scale, bias * output_scale)

    def __call__(self, observation: Sequence[float]) -> np.ndarray:
        hidden = np.asarray(observation, dtype=np.float64)
        last = len(self._layers) - 1
        for index, (weight, bias) in enumerate(self._layers):
            hidden = hidden @ weight + bias
            if index < last:
                np.maximum(hidden, 0.0, out=hidden)
        return hidden


def numpy_q(dqn_mlp: nn.Module) -> NumpyMLP:
    return NumpyMLP(dqn_mlp)


def numpy_v(vnet: VNet) -> NumpyMLP:
    return NumpyMLP(vnet, output_scale=SCALE)


class HybridBot(mcts_dqn.MCTSDQNBot):
    """The shipped search, with leaves scored by V when one is given."""

    def __init__(self, q: NumpyMLP, v: NumpyMLP | None, **kwargs) -> None:
        # The parent only reads `network` in _expand, which is replaced here.
        super().__init__(nn.Identity(), **kwargs)
        self._q = q
        self._v = v

    def _expand(self, state):
        actions = state.legal_actions()
        observation = state.observation_tensor()
        q = self._q(observation)[actions]
        score = state.returns()[0]
        if self._v is None:
            estimates = score + q
            value = float(estimates.max())
        else:
            value = score + float(self._v(observation)[0])
            estimates = value + (q - q.max())
        node = mcts_dqn._Node(
            actions, estimates, mcts_dqn._priors(q, self._prior_temperature)
        )
        return node, value


def play_career(seed, q, v, *, sims, record=False, explore=EXPLORE_DECISIONS):
    """One career on `seed` (career and search RNGs from split_rngs).

    With record=True, returns every decision's observation, score, chosen
    action, root visits and values, and the score still to come; the first
    `explore` decisions sample the action in proportion to visits.
    """
    rngs = split_rngs(seed)
    inner = HybridBot(q, v, max_simulations=sims, random_state=rngs.bot_rng)
    records: list[dict] = []

    class Recorder:
        def predict(self, state):
            prediction = inner.predict(state)
            if not record:
                return prediction
            visits = prediction.values["visits"]
            action = prediction.action
            if len(records) < explore:
                acts = list(visits)
                weights = np.array([visits[a] for a in acts], float)
                action = acts[
                    int(rngs.bot_rng.choice(len(acts), p=weights / weights.sum()))
                ]
            records.append(
                {
                    "obs": np.asarray(state.observation_tensor(), np.float32),
                    "turn": state.turn,
                    "score": state.returns()[0],
                    "visits": dict(visits),
                    "value": dict(prediction.values["value"]),
                    "action": action,
                }
            )
            return base.Prediction(action=action, values=prediction.values)

    result = base.play(Recorder(), seed=seed)
    final = result.state.returns()[0]
    failed = result.state.failed_race()
    for r in records:
        r["to_go"] = final - r["score"]
    return {
        "seed": seed,
        "score": final,
        "ending": failed.name if failed else "finished",
        "records": records,
    }


# ----- Fitting V -----------------------------------------------------------


def _flatten(careers):
    obs, to_go, score, cid, pos = [], [], [], [], []
    for ci, c in enumerate(careers):
        for k, r in enumerate(c["records"]):
            obs.append(r["obs"])
            to_go.append(r["to_go"])
            score.append(r["score"])
            cid.append(ci)
            pos.append(k)
    lengths = np.array([len(c["records"]) for c in careers])
    return (
        torch.tensor(np.array(obs)),
        np.array(to_go),
        np.array(score),
        np.array(cid),
        np.array(pos),
        lengths,
    )


def _targets(data, n, frozen):
    """n-step targets: score gained over n decisions + V there; else actual."""
    obs, to_go, score, cid, pos, lengths = data
    out = to_go.copy()
    if n is None:
        return out
    with torch.no_grad():
        v = frozen(obs).numpy().astype(np.float64)
    ok = pos + n < lengths[cid]
    j = np.nonzero(ok)[0] + n  # decision t+n of the same career, flat index
    out[ok] = (score[j] - score[ok]) + v[j]
    return out


def _fit(net, obs, tgt, val_obs, val_tgt, *, epochs, lr, batch=256):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t = torch.tensor(tgt / SCALE, dtype=torch.float32)
    vt = torch.tensor(val_tgt / SCALE, dtype=torch.float32)
    best = (float("inf"), copy.deepcopy(net.state_dict()))
    for _ in range(epochs):
        perm = torch.randperm(len(obs))
        for i in range(0, len(perm), batch):
            idx = perm[i : i + batch]
            loss = ((net(obs[idx]) / SCALE - t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = ((net(val_obs) / SCALE - vt) ** 2).mean().item()
        if val < best[0]:
            best = (val, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1])
    return best[0]


def fit_v(net, train_careers, val_careers, *, n, inner_rounds, epochs, lr, log=print):
    """Fit V in place: inner_rounds of n-step targets (n=None: actual outcomes).

    Each inner round recomputes targets with a frozen copy of the current V,
    then refits, keeping the epoch with the lowest validation error.
    """
    tr, va = _flatten(train_careers), _flatten(val_careers)
    for k in range(1, inner_rounds + 1):
        frozen = copy.deepcopy(net).eval()
        net.train()
        val_mse = _fit(
            net,
            tr[0],
            _targets(tr, n, frozen),
            va[0],
            _targets(va, n, frozen),
            epochs=epochs,
            lr=lr,
        )
        with torch.no_grad():
            actual = float(((net(va[0]).numpy() - va[1]) ** 2).mean() ** 0.5)
        log(
            f"  fit n={n} inner {k}: val rmse vs targets {val_mse**0.5 * SCALE:.0f}, "
            f"vs actual remaining score {actual:.0f}"
        )
    return net.eval()
