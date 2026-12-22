from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from fgx.utilizing import GenericRegistry, GenericSingleton


class _Counter(GenericSingleton):
    def __init__(self) -> None:
        self.count = 0


class _ChildCounter(_Counter):
    pass


class _Names(GenericRegistry[str], GenericSingleton):
    def __init__(self) -> None:
        super().__init__(str)


class _Built(GenericSingleton):
    builds = 0

    def __init__(self) -> None:
        type(self).builds += 1


@pytest.fixture(autouse=True)
def _reset_instances() -> Iterator[None]:
    yield
    for singleton in (_Counter, _ChildCounter, _Names, _Built):
        singleton.reset_instance()
    _Built.builds = 0


# ---------------------------------------------------------------------------
# calling the class
# ---------------------------------------------------------------------------


def test_calling_the_class_returns_the_same_instance() -> None:
    assert _Counter() is _Counter()
    assert isinstance(_Counter(), _Counter)


def test_state_is_shared_between_calls() -> None:
    _Counter().count += 2
    _Counter().count += 1

    assert _Counter().count == 3


def test_init_runs_only_once() -> None:
    _Built()
    _Built()

    assert _Built.builds == 1


def test_any_base_class_becomes_a_singleton() -> None:
    _Names().register("a", "alpha", aliases=["aa"])

    assert _Names().get("aa") == "alpha"
    assert isinstance(_Names(), GenericRegistry)


def test_each_subclass_has_its_own_instance_edge_case() -> None:
    _Counter().count = 5

    assert _ChildCounter() is not _Counter()
    assert _ChildCounter().count == 0


def test_concurrent_first_calls_build_one_instance_edge_case() -> None:
    results: list[_Built] = []
    threads = [threading.Thread(target=lambda: results.append(_Built())) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert _Built.builds == 1
    assert all(result is results[0] for result in results)


def test_calling_with_arguments_raises() -> None:
    with pytest.raises(TypeError, match="takes no arguments"):
        _Counter(1)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="takes no arguments"):
        _Counter(count=1)  # type: ignore[call-arg]


def test_calling_the_base_class_raises() -> None:
    with pytest.raises(TypeError, match="base class"):
        GenericSingleton()


# ---------------------------------------------------------------------------
# get_instance
# ---------------------------------------------------------------------------


def test_get_instance_is_the_called_instance() -> None:
    assert _Counter.get_instance() is _Counter()


def test_get_instance_builds_on_first_call() -> None:
    assert _Built.builds == 0

    _Built.get_instance()

    assert _Built.builds == 1


def test_get_instance_from_an_instance_is_the_same_object_edge_case() -> None:
    counter = _Counter()

    assert counter.get_instance() is counter


def test_get_instance_on_the_base_class_raises() -> None:
    with pytest.raises(TypeError, match="base class"):
        GenericSingleton.get_instance()


# ---------------------------------------------------------------------------
# reset_instance
# ---------------------------------------------------------------------------


def test_reset_instance_builds_a_fresh_instance() -> None:
    old = _Counter()
    old.count = 4

    _Counter.reset_instance()

    assert _Counter() is not old
    assert _Counter().count == 0


def test_reset_instance_keeps_the_old_object_for_its_holders() -> None:
    old = _Counter()
    old.count = 7

    _Counter.reset_instance()

    assert old.count == 7


def test_reset_instance_only_resets_its_class_edge_case() -> None:
    parent = _Counter()
    child = _ChildCounter()

    _ChildCounter.reset_instance()

    assert _Counter() is parent
    assert _ChildCounter() is not child


def test_reset_instance_without_an_instance_does_nothing_edge_case() -> None:
    _Counter.reset_instance()
    _Counter.reset_instance()

    assert _Counter().count == 0
