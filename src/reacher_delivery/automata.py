"""Task automata for ReacherDelivery.

Each task is a small deterministic automaton over events. The events are the *onsets* of ball touches (the substep in
which the fingertip comes within the touch radius of a ball it was not touching in the previous substep) and, in tasks
that use it, an exogenous signal ``s``. The reward depends on the event history only through the automaton state, which
the observation does not show.

The environment advances the automaton once per touch evaluation (every physics substep with the default swept touch
test) with :meth:`TaskAutomaton.step`, which applies these rules in order:

1. If the signal fires in this substep, it is processed first (``s``).
2. Onsets of distractor balls (``d0`` .. ``d3``) are ignored.
3. No task-ball onset: the state is unchanged. Two or more task-ball onsets in the same substep: the order is ambiguous
   and the automaton rejects. Exactly one: the transition for that ball is taken.

Every task is strict: from each state exactly one ball is required (or, in Switch, one ball given whether the signal has
fired), and the onset of any other task ball moves to an absorbing rejecting state. Onsets, not touch levels, are the
events because labels are evaluated per substep: right after the fingertip reaches the required ball it is still on
that ball for a few substeps while the automaton already waits for the next one. Staying on the ball that caused the
last transition is therefore not an event; leaving it and touching it again is a new onset, and rejects.

Ball events: ``r``, ``g``, ``b``, ``y`` for the red, green, blue and yellow balls.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Collection, Mapping

__all__ = [
    "BALL_EVENTS",
    "COLOUR_NAMES",
    "SIGNAL",
    "TaskAutomaton",
    "make_task",
    "sequence_task",
    "switch_task",
    "task_names",
]

BALL_EVENTS: tuple[str, ...] = ("r", "g", "b", "y")
COLOUR_NAMES: Mapping[str, str] = {"r": "red", "g": "green", "b": "blue", "y": "yellow"}
SIGNAL = "s"


class TaskAutomaton:
    """A deterministic automaton over ball-touch onsets and an optional exogenous signal.

    Args:
        name: Task name.
        n_states: Number of states, numbered ``0 .. n_states - 1``; includes the accepting and rejecting states.
        initial: Initial state.
        accepting: The accepting state (absorbing).
        rejecting: The rejecting state (absorbing).
        transitions: ``{(state, event): next_state}`` for ball events and ``s``. A ball event without an entry
            rejects; a signal without an entry leaves the state unchanged.
    """

    def __init__(
        self,
        name: str,
        n_states: int,
        initial: int,
        accepting: int,
        rejecting: int,
        transitions: Mapping[tuple[int, str], int],
    ):
        self.name = name
        self.n_states = int(n_states)
        self.states: tuple[int, ...] = tuple(range(self.n_states))
        for u in (initial, accepting, rejecting):
            if u not in self.states:
                raise ValueError(f"state {u} is not in 0..{self.n_states - 1}")
        if accepting == rejecting:
            raise ValueError("the accepting and rejecting states must differ")
        self.initial = int(initial)
        self.accepting = int(accepting)
        self.rejecting = int(rejecting)
        self.terminal = frozenset({self.accepting, self.rejecting})
        delta: dict[tuple[int, str], int] = {}
        for (u, event), v in transitions.items():
            if u not in self.states or v not in self.states:
                raise ValueError(f"transition {(u, event)} -> {v} uses a state outside 0..{self.n_states - 1}")
            if event not in BALL_EVENTS + (SIGNAL,):
                raise ValueError(f"unknown event {event!r}; events are {BALL_EVENTS + (SIGNAL,)}")
            if u in self.terminal:
                raise ValueError("the accepting and rejecting states are absorbing and take no transitions")
            delta[(int(u), event)] = int(v)
        self.transitions: Mapping[tuple[int, str], int] = dict(delta)
        self.uses_signal = any(event == SIGNAL for _, event in delta)
        self._distance = self._distances_to_accept()
        if self._distance[self.initial] is None:
            raise ValueError(f"task {name!r} cannot be accepted from its initial state")

    def next_state(self, u: int, event: str) -> int:
        """The state after a single event in state ``u``."""
        if u in self.terminal:
            return u
        if event in BALL_EVENTS:
            return self.transitions.get((u, event), self.rejecting)
        if event == SIGNAL:
            return self.transitions.get((u, event), u)
        return u

    def step(self, u: int, onsets: Collection[str], signal: bool = False) -> int:
        """The state after one touch evaluation: the signal (if it fires) first, then the task-ball onsets."""
        if signal:
            u = self.next_state(u, SIGNAL)
        balls = [e for e in onsets if e in BALL_EVENTS]
        if not balls:
            return u
        if len(balls) > 1:
            return u if u in self.terminal else self.rejecting
        return self.next_state(u, balls[0])

    def _distances_to_accept(self) -> dict[int, int | None]:
        """Fewest ball onsets from each state to acceptance, with the signal not firing."""
        reverse: dict[int, set[int]] = {u: set() for u in self.states}
        for u in self.states:
            for e in BALL_EVENTS:
                v = self.next_state(u, e)
                if v != u:
                    reverse[v].add(u)
        distance: dict[int, int | None] = {u: None for u in self.states}
        distance[self.accepting] = 0
        queue = deque([self.accepting])
        while queue:
            v = queue.popleft()
            for u in reverse[v]:
                if distance[u] is None:
                    distance[u] = distance[v] + 1
                    queue.append(u)
        return distance

    def distance_to_accept(self, u: int) -> int | None:
        """Fewest ball touches that take state ``u`` to acceptance (no signal); ``None`` once rejected."""
        return self._distance[u]

    def progress(self, u: int) -> float:
        """Graded progress in [0, 1]: 1 at acceptance, 0 at the start and after rejection."""
        d, d0 = self._distance[u], self._distance[self.initial]
        if d is None or not d0:
            return 1.0 if u == self.accepting else 0.0
        return max(0.0, min(1.0, (d0 - d) / d0))

    def shortest_word(self, u: int | None = None) -> str:
        """The shortest ball sequence that takes state ``u`` (default: initial) to acceptance with no signal."""
        u = self.initial if u is None else u
        if self._distance[u] is None:
            raise ValueError(f"state {u} cannot reach acceptance")
        word = []
        while u != self.accepting:
            for e in BALL_EVENTS:
                v = self.next_state(u, e)
                if v != u and self._distance[v] is not None and self._distance[v] < self._distance[u]:
                    word.append(e)
                    u = v
                    break
        return "".join(word)

    def __repr__(self) -> str:
        return (
            f"TaskAutomaton(name={self.name!r}, n_states={self.n_states}, accepting={self.accepting}, "
            f"rejecting={self.rejecting}, uses_signal={self.uses_signal})"
        )


def sequence_task(colours: str, name: str | None = None) -> TaskAutomaton:
    """Touch the balls in ``colours`` (e.g. ``"rgb"``) in that order, and no other task ball in between.

    States ``0 .. k-1`` wait for the ``i``-th ball; ``k`` accepts and ``k+1`` rejects.
    """
    if not colours or any(c not in BALL_EVENTS for c in colours):
        raise ValueError(f"colours must be a non-empty string over {''.join(BALL_EVENTS)}")
    k = len(colours)
    transitions = {(i, c): i + 1 for i, c in enumerate(colours)}
    return TaskAutomaton(name or f"sequence_{colours}", k + 2, 0, k, k + 1, transitions)


def switch_task(name: str = "switch") -> TaskAutomaton:
    """Touch red; then yellow if the signal has fired by then, otherwise blue; then green.

    States: 0 wait for red (no signal yet), 1 wait for red (signal fired), 2 wait for blue, 3 wait for yellow, 4 wait
    for green, 5 accept, 6 reject. The second ball is decided when it is touched: a signal after it changes nothing.
    """
    transitions = {
        (0, "s"): 1,
        (0, "r"): 2,
        (1, "r"): 3,
        (2, "s"): 3,
        (2, "b"): 4,
        (3, "y"): 4,
        (4, "g"): 5,
    }
    return TaskAutomaton(name, 7, 0, 5, 6, transitions)


def task_names() -> tuple[str, ...]:
    return tuple(f"sequence{k}" for k in range(1, 5)) + ("switch",)


def make_task(name: str) -> TaskAutomaton:
    """Build a task by name: ``sequence1`` .. ``sequence4`` (prefixes of red, green, blue, yellow) or ``switch``."""
    key = name.lower()
    if key == "switch":
        return switch_task()
    m = re.fullmatch(r"sequence([1-4])", key)
    if m:
        return sequence_task("rgby"[: int(m.group(1))], name=key)
    raise ValueError(f"unknown task {name!r}; choose from {task_names()}")
