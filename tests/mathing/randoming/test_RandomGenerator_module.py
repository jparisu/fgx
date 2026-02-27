import pytest

from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_random_generator_init_rand_and_alias() -> None:
    rng = RandomGenerator(seed=123)
    assert 0.0 <= rng.rand() < 1.0

    rng2 = RandomGenerator(seed=123)
    rng3 = RandomGenerator(seed=123)
    assert rng2.random() == rng3.rand()


def test_randint_choices_choice() -> None:
    rng = RandomGenerator(seed=7)

    value = rng.randint(0, 5)
    assert 0 <= value < 5

    seq = ["a", "b", "c"]
    chosen = rng.choices(seq=seq, weights=[1, 2, 3], k=2, replace=True)
    assert len(chosen) == 2

    chosen_no_replace = rng.choices(seq=seq, weights=[1, 2, 3], k=2, replace=False)
    assert len(chosen_no_replace) == 2
    assert len(set(chosen_no_replace)) == 2

    single = rng.choice(seq=seq, weights=[1, 2, 3])
    assert single in seq


def test_seed_controls_sequence_and_reset() -> None:
    rng = RandomGenerator(seed=42)
    a = rng.rand()
    rng.set_seed(42)
    b = rng.rand()
    assert a == b

    rng.rand()
    rng.reset_seed()
    c = rng.rand()
    assert c == a


def test_shuffle_integers_and_distributions() -> None:
    rng = RandomGenerator(seed=10)

    items = [1, 2, 3, 4]
    rng.shuffle(items)
    assert sorted(items) == [1, 2, 3, 4]

    ints = rng.integers(low=2, high=6, n=5)
    assert len(ints) == 5
    assert all(2 <= v < 6 for v in ints)

    gauss = rng.gauss(mean=0.0, std=1.0, n=3)
    uniform = rng.uniform(low=-1.0, high=1.0, n=3)
    expo = rng.exponential(scale=2.0, n=3)

    assert len(gauss) == len(uniform) == len(expo) == 3


def test_from_pdf_success_and_error() -> None:
    rng = RandomGenerator(seed=5)
    samples = rng.from_pdf([0.2, 0.8], n=20)
    assert len(samples) == 20
    assert set(samples).issubset({0, 1})

    with pytest.raises(ValueError, match="all zeros"):
        rng.from_pdf([0.0, 0.0], n=1)
