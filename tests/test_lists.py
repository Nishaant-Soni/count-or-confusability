import math
import random
from pathlib import Path

import pytest

from src.lists import TOP_EXCLUDE, build_list, load_list_inputs, order_shortlist, seed_of

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
NS = [5, 20, 50, 100, 150]
CS = [0, 1, 4]


@pytest.fixture(scope="module", params=[False, True], ids=["bge", "minilm"])
def inputs(request):
    return load_list_inputs(PROCESSED, alt=request.param)


@pytest.fixture(scope="module")
def items(inputs):
    names, _, _, _ = inputs
    rng = random.Random(0)
    return [(f"q{rng.randrange(20614):05d}", gold) for gold in rng.sample(names, 25)]


def parts(lst, gold, c, neighbors):
    near = set(neighbors[gold][:c])
    fillers = [t for t in lst if t != gold and t not in near]
    return near, fillers


def test_seed_is_stable():
    assert seed_of("q00001", 4, 150, "order") == seed_of("q00001", 4, 150, "order")
    assert seed_of("q00001", 4, 150, "order") == 456020139  # fixed value: catches any change to seeding
    assert seed_of("q00001", 4) != seed_of("q00001", 1)


def test_basic_shape(inputs, items):
    names, neighbors, sim, idx = inputs
    for qid, gold in items:
        for N in NS:
            for c in CS:
                lst, gold_pos, _ = build_list(qid, gold, N, c, neighbors, names, sim, idx)
                assert len(lst) == N
                assert len(set(lst)) == N, "duplicate tool in list"
                assert lst.count(gold) == 1 and lst[gold_pos] == gold
                assert set(neighbors[gold][:c]) <= set(lst), "near neighbors missing"


def test_no_top20_as_filler(inputs, items):
    names, neighbors, sim, idx = inputs
    for qid, gold in items:
        top = set(neighbors[gold][:TOP_EXCLUDE])
        for N in NS:
            for c in CS:
                lst, _, _ = build_list(qid, gold, N, c, neighbors, names, sim, idx)
                _, fillers = parts(lst, gold, c, neighbors)
                assert not top & set(fillers)


def test_nested_across_N(inputs, items):
    names, neighbors, sim, idx = inputs
    for qid, gold in items:
        for c in CS:
            prev = set()
            for N in NS:
                lst, _, _ = build_list(qid, gold, N, c, neighbors, names, sim, idx)
                _, fillers = parts(lst, gold, c, neighbors)
                assert prev <= set(fillers)
                prev = set(fillers)


def test_nested_across_c(inputs, items):
    names, neighbors, sim, idx = inputs
    for qid, gold in items:
        for N in NS:
            f0 = parts(build_list(qid, gold, N, 0, neighbors, names, sim, idx)[0], gold, 0, neighbors)[1]
            f4 = parts(build_list(qid, gold, N, 4, neighbors, names, sim, idx)[0], gold, 4, neighbors)[1]
            assert set(f4) <= set(f0)


def test_gold_position_same_across_c(inputs, items):
    names, neighbors, sim, idx = inputs
    for qid, gold in items:
        for N in NS:
            positions = {build_list(qid, gold, N, c, neighbors, names, sim, idx)[1] for c in CS}
            assert len(positions) == 1


def test_n5_c4_has_no_fillers(inputs, items):
    names, neighbors, sim, idx = inputs
    for qid, gold in items:
        lst, _, mfs = build_list(qid, gold, 5, 4, neighbors, names, sim, idx)
        assert set(lst) == {gold, *neighbors[gold][:4]}
        assert math.isnan(mfs)


def test_max_filler_sim(inputs, items):
    names, neighbors, sim, idx = inputs
    for qid, gold in items:
        lst, _, mfs = build_list(qid, gold, 50, 1, neighbors, names, sim, idx)
        _, fillers = parts(lst, gold, 1, neighbors)
        assert mfs == pytest.approx(max(float(sim[idx[gold], idx[f]]) for f in fillers))


def test_deterministic_and_seed_sensitive(inputs, items):
    names, neighbors, sim, idx = inputs
    qid, gold = items[0]
    a = build_list(qid, gold, 150, 4, neighbors, names, sim, idx)
    assert a == build_list(qid, gold, 150, 4, neighbors, names, sim, idx)
    b = build_list(qid, gold, 150, 4, neighbors, names, sim, idx, filler_seed=1)
    assert set(a[0]) != set(b[0]), "a second filler seed should draw different fillers"


def test_too_many_fillers_raises(inputs):
    names, neighbors, sim, idx = inputs
    with pytest.raises(ValueError):
        build_list("q00000", names[0], 199, 0, neighbors, names, sim, idx)


def test_shortlist_depends_only_on_set():
    tools = ["b", "e", "a", "d", "c"]
    assert order_shortlist("q1", 4, 50, tools) == order_shortlist("q1", 4, 50, list(reversed(tools)))
    assert sorted(order_shortlist("q1", 4, 50, tools)) == sorted(tools)
