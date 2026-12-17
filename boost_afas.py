"""Zero-retraining inference wrapper for SEM-FASTGym RL agents.

Adds an episode-wide relative sharpness cache, anti-oscillation loop breaking,
and an uphill-prioritized 1-step neighbor verifier around any frozen policy.
"""

from __future__ import annotations

from typing import Any
import numpy as np

from sem_fastgym.actions import MOVES, Action
from sem_fastgym.agent.evaluation import (
    LEFT_AREA,
    SUCCESS,
    TRUNCATED,
    WRONG_STOP,
    EpisodeResult,
)
from sem_fastgym.env import is_task_success

DELTA_TO_ACTION: dict[tuple[str, int], int] = {v: int(k) for k, v in MOVES.items()}
DIRS_6: list[tuple[str, int, tuple[int, int, int]]] = [
    ("Z", -1, (-1, 0, 0)),
    ("Z", +1, (+1, 0, 0)),
    ("X", -1, (0, -1, 0)),
    ("X", +1, (0, +1, 0)),
    ("Y", -1, (0, 0, -1)),
    ("Y", +1, (0, 0, +1)),
]


class BoostAFASPolicy:
    """Drop-in inference wrapper around any trained SEM-FASTGym policy."""

    def __init__(self, base_model: Any, max_steps: int = 50) -> None:
        self.base_model = base_model
        self.max_steps = int(max_steps)
        self.curr: tuple[int, int, int] = (0, 0, 0)
        self.seen_sharp: dict[tuple[int, int, int], float] = {}
        self.visit_counts: dict[tuple[int, int, int], int] = {}
        self.invalid_pairs: set[tuple[tuple[int, int, int], int]] = set()
        self.verifying_return: bool = False
        self.steps: int = 0

    def reset(self, initial_obs: np.ndarray) -> None:
        """Clear episode memory at the start of a new autofocus run."""
        self.curr = (0, 0, 0)
        self.seen_sharp = {self.curr: float(initial_obs[0])}
        self.visit_counts = {self.curr: 1}
        self.invalid_pairs = set()
        self.verifying_return = False
        self.steps = 0

    def _step_toward(self, target: tuple[int, int, int]) -> int:
        diffs = [
            ("Z", target[0] - self.curr[0]),
            ("X", target[1] - self.curr[1]),
            ("Y", target[2] - self.curr[2]),
        ]
        diffs.sort(key=lambda item: abs(item[1]), reverse=True)
        for axis, d in diffs:
            if d == 0:
                continue
            step_size = 2 if abs(d) >= 2 else 1
            sign = 1 if d > 0 else -1
            act = DELTA_TO_ACTION[(axis, sign * step_size)]
            if (self.curr, act) not in self.invalid_pairs:
                return act
            if step_size == 2:
                fine_act = DELTA_TO_ACTION[(axis, sign)]
                if (self.curr, fine_act) not in self.invalid_pairs:
                    return fine_act
        return 0

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> int:
        """Choose the next verified microscope action (0..12)."""
        if not self.seen_sharp:
            self.reset(obs)

        remaining = self.max_steps - self.steps
        best_pos = max(self.seen_sharp, key=self.seen_sharp.get)
        best_val = self.seen_sharp[best_pos]

        raw_act, _ = self.base_model.predict(obs, deterministic=deterministic)
        act = int(np.asarray(raw_act).reshape(-1)[0])

        # 1. Return directly to best_pos after probing a worse neighbor
        if self.verifying_return and self.curr != best_pos:
            act = self._step_toward(best_pos)
            self.verifying_return = False

        # 2. Break oscillation loops if the agent visits a coordinate >= 3 times
        elif self.visit_counts.get(self.curr, 0) >= 3 and act != 0:
            if self.curr != best_pos:
                act = self._step_toward(best_pos)
            else:
                for axis, delta, offset in DIRS_6:
                    nb = (
                        self.curr[0] + offset[0],
                        self.curr[1] + offset[1],
                        self.curr[2] + offset[2],
                    )
                    probe_act = DELTA_TO_ACTION[(axis, delta)]
                    if nb not in self.seen_sharp and (self.curr, probe_act) not in self.invalid_pairs:
                        act = probe_act
                        self.verifying_return = True
                        break

        # 3. Intercept STOP: snap to sharpest cached spot or verify an unvisited neighbor
        if act == 0:
            if self.curr != best_pos and self.seen_sharp[self.curr] < best_val - 1e-4 and remaining >= 2:
                act = self._step_toward(best_pos)
            elif self.curr == best_pos and remaining >= 3:
                candidates = []
                for axis, delta, offset in DIRS_6:
                    nb = (
                        self.curr[0] + offset[0],
                        self.curr[1] + offset[1],
                        self.curr[2] + offset[2],
                    )
                    opp = (
                        self.curr[0] - offset[0],
                        self.curr[1] - offset[1],
                        self.curr[2] - offset[2],
                    )
                    probe_act = DELTA_TO_ACTION[(axis, delta)]
                    if nb not in self.seen_sharp and (self.curr, probe_act) not in self.invalid_pairs:
                        opp_worse = 1 if (opp in self.seen_sharp and self.seen_sharp[opp] < best_val) else 0
                        candidates.append((opp_worse, probe_act))
                if candidates:
                    candidates.sort(key=lambda x: x[0], reverse=True)
                    act = candidates[0][1]
                    self.verifying_return = True

        # 4. Commit STOP on the final step if standing on the sharpest cached coordinate
        if remaining == 1 and self.curr == best_pos:
            act = 0

        return act

    def update(self, next_obs: np.ndarray, action: int, info: dict[str, Any] | None = None) -> None:
        """Record the outcome of the executed action into the episode cache."""
        self.steps += 1
        info = info or {}
        if info.get("invalid_action"):
            self.invalid_pairs.add((self.curr, action))
            return
        if action != 0:
            axis, delta = MOVES[Action(action)]
            nxt = list(self.curr)
            nxt[{"Z": 0, "X": 1, "Y": 2}[axis]] += delta
            self.curr = tuple(nxt)
            self.seen_sharp[self.curr] = max(self.seen_sharp.get(self.curr, -1e9), float(next_obs[0]))
            self.visit_counts[self.curr] = self.visit_counts.get(self.curr, 0) + 1


def run_verified_episode(
    policy: BoostAFASPolicy,
    env: Any,
    grid_id: str,
    start: tuple[int, int, int],
    *,
    deterministic: bool = True,
) -> EpisodeResult:
    """Evaluate BoostAFASPolicy on one SEM-FASTGym episode."""
    obs, info = env.reset(options={"grid_id": grid_id, "start": start})
    policy.reset(obs)
    initial_distance = int(info["distance"])

    actions: list[int] = []
    invalid = 0
    terminated = truncated = False
    last_info = info

    while not (terminated or truncated):
        act = policy.predict(obs, deterministic=deterministic)
        obs, _r, terminated, truncated, info = env.step(act)
        policy.update(obs, act, info)

        actions.append(act)
        if info.get("invalid_action"):
            invalid += 1
        last_info = info

    if terminated and last_info.get("left_area"):
        outcome = LEFT_AREA
    elif terminated:
        outcome = SUCCESS if is_task_success(terminated, last_info) else WRONG_STOP
    else:
        outcome = TRUNCATED

    return EpisodeResult(
        grid_id=grid_id,
        start=tuple(int(s) for s in start),
        initial_distance=initial_distance,
        outcome=outcome,
        final_distance=int(last_info["distance"]),
        steps=policy.steps,
        invalid_actions=invalid,
        actions=actions,
    )
