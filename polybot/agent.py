"""A trained network as a player: picks moves for many games at once (the Rust pool or an `engine_fast.Batch`)."""
from __future__ import annotations

import numpy as np
import torch

from polybot.encoding import features
from polybot.model import ModelConfig, PolicyValueNet, segment_log_softmax
from polybot.shards import RATING_MEAN, RATING_SCALE

RESIGN = 35


def amp_dtype(device):
    """Mixed precision for playing: bf16 where the GPU does it natively (compute capability 8.0+), else fp16 (a T4)."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device) >= (8, 0) else torch.float16


def load_model(path: str, device) -> tuple[PolicyValueNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = PolicyValueNet(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def to_device(a: np.ndarray, device) -> torch.Tensor:
    """`a` on `device`; to a GPU through pinned memory, so that the copy waits for nothing already queued there."""
    t = torch.from_numpy(np.ascontiguousarray(a))
    if device.type == "cuda":
        t = t.pin_memory()
    return t.to(device, non_blocking=True)


def raw_batch(views, offsets, rows, slots: np.ndarray, device):
    """The raw view tensors and the flat move list of `slots`, on `device` (`views` may carry the step-1 inputs as two
    more arrays; see `raw_extras`)."""
    tiles, scalars, players, tech = views[:4]
    starts, ends = offsets[slots], offsets[slots + 1]
    counts = ends - starts
    total = int(counts.sum())
    flat_start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    every = len(slots) == len(tiles) and (len(slots) == 0 or (slots[0] == 0 and slots[-1] == len(slots) - 1))

    def t(a, dt=None):
        return to_device(a if dt is None else a.astype(dt, copy=False), device)

    move_pos = torch.repeat_interleave(torch.arange(len(slots), device=device),  # output_size: no wait on the GPU
                                       t(counts, np.int64), output_size=total)
    if every:  # every position in order (a pool's batch): no gathering copies
        moves = t(rows[offsets[0]:offsets[0] + total]).long()
        return (t(tiles), t(scalars), t(players, np.int32), t(tech), moves, move_pos, counts, flat_start)
    move_rows = np.repeat(starts - flat_start, counts) + np.arange(total)
    return (t(tiles[slots]), t(scalars[slots]), t(players[slots], np.int32), t(tech[slots]),
            t(rows[move_rows]).long(), move_pos, counts, flat_start)


def raw_extras(views, slots: np.ndarray, device):
    """The step-1 inputs of `slots` on `device`, or (None, None) when `views` has none."""
    if len(views) < 6:
        return None, None
    xg, xp = views[4], views[5]
    if len(slots) == len(xg) and (len(slots) == 0 or (slots[0] == 0 and slots[-1] == len(slots) - 1)):
        return to_device(xg, device), to_device(xp, device)
    return to_device(xg[slots], device), to_device(xp[slots], device)


class Agent:
    """Greedy (temperature 0) or sampled play from a checkpoint; Resign is never chosen."""

    def __init__(self, path: str | None, device, temperature: float = 0.0, rating: float = 2000.0,
                 name: str | None = None, model: PolicyValueNet | None = None, rating_conditioned: bool = False):
        """From a checkpoint `path`, or (path None) from a network in memory, which then plays as it is now."""
        if model is None:
            model, ck = load_model(path, device)
            rating_conditioned = bool(ck["args"].get("rating_conditioned", False))
        self.model = model
        self.name = name or path
        self.device = device
        self.temperature = temperature
        self.rating_conditioned = rating_conditioned
        self.rating = (rating - RATING_MEAN) / RATING_SCALE
        self.dtype = amp_dtype(device)
        self.extras = int(getattr(model.cfg, "extras", 0))  # version of the extra inputs it needs (views of 6 arrays)

    def _inputs(self, views, slots: np.ndarray):
        tiles, scalars, players, tech = (torch.from_numpy(np.ascontiguousarray(a[slots])).to(self.device)
                                         for a in views[:4])
        rating = torch.full((len(slots),), self.rating, device=self.device) if self.rating_conditioned else None
        xg, xp = raw_extras(views, slots, self.device) if self.extras else (None, None)
        if self.extras and xg is None:
            raise ValueError(f"{self.name} needs the step-1 inputs: play it on a pool made with extras=True")
        return features(tiles, scalars, players.int(), tech, rating, xg, xp, version=self.extras)

    @torch.no_grad()
    def scores(self, views, offsets, rows, slots: np.ndarray):
        """(move logits with Resign at -1e4, each move's position, each position's first move, win chances)."""
        tiles, scalars, players, tech, moves, move_pos, counts, flat_start = raw_batch(
            views, offsets, rows, slots, self.device)
        rating = torch.full((len(slots),), self.rating, device=self.device) if self.rating_conditioned else None
        xg, xp = raw_extras(views, slots, self.device) if self.extras else (None, None)
        if self.extras and xg is None:
            raise ValueError(f"{self.name} needs the step-1 inputs: play it on a pool made with extras=True")
        with torch.autocast(self.device.type, enabled=self.dtype is not None, dtype=self.dtype or torch.float32):
            x, g = features(tiles, scalars, players, tech, rating, xg, xp, version=self.extras)
            logits, value = self.model(x, g, moves, move_pos)
        logits = logits.float().masked_fill(moves[:, 0] == RESIGN, -1e4)
        return logits, move_pos, flat_start, torch.sigmoid(value.float())

    @torch.no_grad()
    def values(self, views, slots: np.ndarray) -> np.ndarray:
        """Win chances of the positions `slots` from the mover's side, from the value alone."""
        if len(slots) == 0:
            return np.zeros(0, np.float32)
        with torch.autocast(self.device.type, enabled=self.dtype is not None, dtype=self.dtype or torch.float32):
            x, g = self._inputs(views, slots)
            return torch.sigmoid(self.model.value_only(x, g).float()).cpu().numpy()

    @torch.no_grad()
    def act(self, views, offsets, rows, slots: np.ndarray, rng: np.random.Generator | None = None):
        """Row index (within each slot's own list) for every slot in `slots`; also the value estimates."""
        if len(slots) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        logits, move_pos, flat_start, value = self.scores(views, offsets, rows, slots)
        n = len(slots)
        if self.temperature <= 0:
            best = torch.full((n,), float("-inf"), device=self.device).scatter_reduce(
                0, move_pos, logits, reduce="amax", include_self=True)
            is_best = logits >= best[move_pos]
            # the first best row of each position
            idx = torch.arange(len(logits), device=self.device)
            first = torch.full((n,), len(logits), device=self.device, dtype=torch.long).scatter_reduce(
                0, move_pos[is_best], idx[is_best], reduce="amin", include_self=True)
            pick = first.cpu().numpy() - flat_start
        else:
            logp = segment_log_softmax(logits / self.temperature, move_pos, n)
            gumbel = -torch.log(-torch.log(torch.rand_like(logp).clamp(1e-9, 1 - 1e-9)))
            score = logp + gumbel
            best = torch.full((n,), float("-inf"), device=self.device).scatter_reduce(
                0, move_pos, score, reduce="amax", include_self=True)
            idx = torch.arange(len(score), device=self.device)
            hit = score >= best[move_pos]
            first = torch.full((n,), len(score), device=self.device, dtype=torch.long).scatter_reduce(
                0, move_pos[hit], idx[hit], reduce="amin", include_self=True)
            pick = first.cpu().numpy() - flat_start
        return pick.astype(np.int64), value.cpu().numpy()
