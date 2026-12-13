from itertools import combinations

import pytest

from reacher_delivery.automata import (
    BALL_EVENTS,
    SIGNAL,
    TaskAutomaton,
    make_task,
    sequence_task,
    switch_task,
    task_names,
)

DISTRACTORS = ("d0", "d1", "d2", "d3")
LABELS = BALL_EVENTS + DISTRACTORS
ALL_EVENT_SETS = [frozenset(c) for k in range(len(LABELS) + 1) for c in combinations(LABELS, k)]


# ------------------------------------------------------------------------------------------ independent references
def reference_sequence(colours, state, onsets, signal):
    """Strict ordered sequence, stated directly: ``state`` = number of balls done, ``k`` accept, ``k+1`` reject."""
    k = len(colours)
    if state in (k, k + 1):
        return state
    balls = sorted(e for e in onsets if e in "rgby")
    if not balls:
        return state
    if len(balls) > 1:
        return k + 1
    return state + 1 if balls[0] == colours[state] else k + 1


SWITCH_DECODE = {0: ("red", False), 1: ("red", True), 2: ("second", False), 3: ("second", True), 4: ("green", None)}
SWITCH_ENCODE = {v: k for k, v in SWITCH_DECODE.items()}


def reference_switch(state, onsets, signal):
    """Switch, stated directly: red; then yellow if the signal has fired, else blue; then green."""
    if state in (5, 6):
        return state
    phase, fired = SWITCH_DECODE[state]
    if signal and phase in ("red", "second"):
        fired = True
    balls = sorted(e for e in onsets if e in "rgby")
    if not balls:
        return SWITCH_ENCODE[(phase, fired)] if phase != "green" else 4
    if len(balls) > 1:
        return 6
    ball = balls[0]
    if phase == "red":
        return SWITCH_ENCODE[("second", fired)] if ball == "r" else 6
    if phase == "second":
        return 4 if ball == ("y" if fired else "b") else 6
    return 5 if ball == "g" else 6


REFERENCES = {f"sequence{k}": (lambda u, e, s, c="rgby"[:k]: reference_sequence(c, u, e, s)) for k in range(1, 5)}
REFERENCES["switch"] = reference_switch


# ------------------------------------------------------------------------------------------ exhaustive transitions
@pytest.mark.parametrize("name", task_names())
def test_every_transition_matches_the_reference(name):
    automaton = make_task(name)
    reference = REFERENCES[name]
    checked = 0
    for u in automaton.states:
        for onsets in ALL_EVENT_SETS:
            for signal in (False, True):
                assert automaton.step(u, onsets, signal=signal) == reference(u, onsets, signal), (u, onsets, signal)
                checked += 1
    assert checked == automaton.n_states * 2 ** len(LABELS) * 2


@pytest.mark.parametrize("name", task_names())
def test_accepting_and_rejecting_states_are_absorbing(name):
    a = make_task(name)
    for u in a.terminal:
        for onsets in ALL_EVENT_SETS:
            assert a.step(u, onsets, signal=True) == u
            assert a.step(u, onsets) == u


@pytest.mark.parametrize("name", task_names())
def test_simultaneous_task_ball_onsets_reject(name):
    a = make_task(name)
    for u in set(a.states) - a.terminal:
        for pair in combinations(BALL_EVENTS, 2):
            assert a.step(u, pair) == a.rejecting
            assert a.step(u, set(pair) | {"d0"}) == a.rejecting


@pytest.mark.parametrize("name", task_names())
def test_distractors_alone_never_move_the_automaton(name):
    a = make_task(name)
    for u in a.states:
        for k in range(1, 5):
            for ds in combinations(DISTRACTORS, k):
                assert a.step(u, ds) == u


def test_sequences_are_strict():
    for k in range(1, 5):
        colours = "rgby"[:k]
        a = sequence_task(colours)
        assert a.n_states == k + 2 and a.accepting == k and a.rejecting == k + 1
        assert a.shortest_word() == colours
        for i, c in enumerate(colours):
            assert a.step(i, [c]) == i + 1
            for wrong in set(BALL_EVENTS) - {c}:
                assert a.step(i, [wrong]) == a.rejecting
        assert not a.uses_signal


def test_sequence4_word_semantics():
    a = make_task("sequence4")

    def run(word):
        u = a.initial
        for e in word:
            u = a.step(u, [e])
        return u

    assert run("rgby") == a.accepting
    assert run("rgbyr") == a.accepting  # accept is absorbing
    for word in ("rgyb", "grby", "rrgby", "rgbby", "ybgr"):
        assert run(word) == a.rejecting
    assert run("rgb") == 3


def test_level_versus_onset_pitfall():
    # The automaton reads onsets. Staying on red after the red onset gives no new red event; a second red onset rejects.
    a = make_task("sequence2")
    u = a.step(a.initial, ["r"])
    assert u == 1
    for _ in range(5):
        u = a.step(u, [])  # still touching red: no onset
    assert u == 1
    assert a.step(u, ["r"]) == a.rejecting


def test_switch_branches_and_latch():
    a = switch_task()
    assert a.uses_signal
    # No signal: red, blue, green.
    u = a.step(a.step(a.step(0, ["r"]), ["b"]), ["g"])
    assert u == a.accepting
    # Signal before red: red, yellow, green; blue rejects.
    u = a.step(0, [], signal=True)
    assert u == 1 and a.step(a.step(a.step(u, ["r"]), ["y"]), ["g"]) == a.accepting
    assert a.step(a.step(u, ["r"]), ["b"]) == a.rejecting
    # Signal between red and the second ball: the latch is read at the second onset, so yellow is required.
    u = a.step(a.step(0, ["r"]), [], signal=True)
    assert u == 3 and a.step(u, ["y"]) == 4 and a.step(u, ["b"]) == a.rejecting
    # The signal is latched: it fired once, many steps of no events later it still decides the branch.
    u = a.step(0, [], signal=True)
    for _ in range(20):
        u = a.step(u, ["d1"])
    assert a.step(u, ["r"]) == 3
    # After the second ball the branch is fixed: a later signal changes nothing.
    u = a.step(a.step(0, ["r"]), ["b"])
    assert u == 4 and a.step(u, [], signal=True) == 4 and a.step(4, ["g"], signal=True) == a.accepting
    # A repeated signal is harmless.
    assert a.step(1, [], signal=True) == 1 and a.step(3, [], signal=True) == 3


def test_signal_is_processed_before_touches_in_the_same_evaluation():
    a = switch_task()
    assert a.step(2, ["y"], signal=True) == 4  # signal first, so yellow is now the required ball
    assert a.step(2, ["b"], signal=True) == a.rejecting
    assert a.step(0, ["r"], signal=True) == 3  # signal latched before the red onset
    assert a.step(0, ["r"], signal=False) == 2


def test_distances_progress_and_shortest_words():
    a = make_task("sequence4")
    assert [a.distance_to_accept(u) for u in a.states] == [4, 3, 2, 1, 0, None]
    assert [a.progress(u) for u in a.states] == [0.0, 0.25, 0.5, 0.75, 1.0, 0.0]
    s = switch_task()
    assert [s.distance_to_accept(u) for u in s.states] == [3, 3, 2, 2, 1, 0, None]
    assert s.shortest_word(0) == "rbg" and s.shortest_word(1) == "ryg"
    assert s.progress(s.rejecting) == 0.0 and s.progress(s.accepting) == 1.0
    with pytest.raises(ValueError):
        s.shortest_word(s.rejecting)


def test_task_names_and_validation():
    assert task_names() == ("sequence1", "sequence2", "sequence3", "sequence4", "switch")
    assert make_task("Sequence3").shortest_word() == "rgb"
    for bad in ("sequential", "or", "if", "composite", "sequence5", ""):
        with pytest.raises(ValueError):
            make_task(bad)
    with pytest.raises(ValueError):
        sequence_task("rx")
    with pytest.raises(ValueError):
        sequence_task("")
    with pytest.raises(ValueError):  # accepting == rejecting
        TaskAutomaton("t", 3, 0, 1, 1, {(0, "r"): 1})
    with pytest.raises(ValueError):  # unknown event
        TaskAutomaton("t", 3, 0, 1, 2, {(0, "x"): 1})
    with pytest.raises(ValueError):  # transition out of an absorbing state
        TaskAutomaton("t", 3, 0, 1, 2, {(0, "r"): 1, (1, "g"): 0})
    with pytest.raises(ValueError):  # acceptance unreachable
        TaskAutomaton("t", 3, 0, 1, 2, {(0, SIGNAL): 0})
