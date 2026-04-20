from __future__ import annotations

import pytest

from fgx.mathing.randoming import RandomGenerator


# ---------------------------------------------------------------------------
# Construction and seed management
# ---------------------------------------------------------------------------


def test_default_seed_produces_same_sequence_across_instances() -> None:
    rng1 = RandomGenerator()
    rng2 = RandomGenerator()
    assert rng1.rand() == rng2.rand()


def test_explicit_seed_produces_same_sequence() -> None:
    rng1 = RandomGenerator(seed=7)
    rng2 = RandomGenerator(seed=7)
    assert rng1.rand(5) == rng2.rand(5)


def test_different_seeds_produce_different_sequences() -> None:
    rng1 = RandomGenerator(seed=1)
    rng2 = RandomGenerator(seed=2)
    assert rng1.rand(10) != rng2.rand(10)


def test_none_seed_generates_seed_from_real_random() -> None:
    rng1 = RandomGenerator(seed=None)
    rng2 = RandomGenerator(seed=None)
    # Two independently-seeded generators should rarely produce identical sequences
    assert rng1.rand(10) != rng2.rand(10)


def test_set_seed_resets_sequence_reproducibly() -> None:
    rng = RandomGenerator(seed=1)
    first_run = rng.rand(5)
    rng.set_seed(1)
    second_run = rng.rand(5)
    assert first_run == second_run


def test_set_seed_with_none_changes_sequence() -> None:
    rng = RandomGenerator(seed=42)
    baseline = rng.rand(5)
    rng.set_seed(None)
    after_none = rng.rand(5)
    assert baseline != after_none


def test_reset_restores_state_to_last_set_seed() -> None:
    rng = RandomGenerator(seed=99)
    first = rng.rand(5)
    rng.rand(10)  # advance state
    rng.reset()
    assert rng.rand(5) == first


def test_reset_after_set_seed_uses_new_seed() -> None:
    rng = RandomGenerator(seed=1)
    rng.set_seed(2)
    first = rng.rand(5)
    rng.rand(10)
    rng.reset()
    assert rng.rand(5) == first


# ---------------------------------------------------------------------------
# real_random static method
# ---------------------------------------------------------------------------


def test_real_random_returns_float_in_unit_interval() -> None:
    value = RandomGenerator.real_random()
    assert isinstance(value, float)
    assert 0.0 <= value < 1.0


def test_real_random_produces_different_values_on_successive_calls() -> None:
    values = {RandomGenerator.real_random() for _ in range(20)}
    assert len(values) > 1


# ---------------------------------------------------------------------------
# rand
# ---------------------------------------------------------------------------


def test_rand_default_returns_list_of_one_float() -> None:
    rng = RandomGenerator()
    result = rng.rand()
    assert isinstance(result, list)
    assert len(result) == 1
    assert 0.0 <= result[0] < 1.0


def test_rand_n_returns_list_of_n_floats_in_unit_interval() -> None:
    rng = RandomGenerator()
    result = rng.rand(10)
    assert len(result) == 10
    assert all(0.0 <= v < 1.0 for v in result)


def test_rand_n_zero_returns_empty_list() -> None:
    rng = RandomGenerator()
    assert rng.rand(0) == []


def test_rand_negative_n_raises() -> None:
    rng = RandomGenerator()
    with pytest.raises((ValueError, Exception)):
        rng.rand(-1)


# ---------------------------------------------------------------------------
# randint
# ---------------------------------------------------------------------------


def test_randint_returns_value_in_range() -> None:
    rng = RandomGenerator(seed=0)
    for _ in range(50):
        v = rng.randint(3, 10)
        assert 3 <= v < 10


def test_randint_single_value_range_returns_lower_bound() -> None:
    rng = RandomGenerator()
    assert rng.randint(5, 6) == 5


def test_randint_equal_bounds_raises() -> None:
    rng = RandomGenerator()
    with pytest.raises((ValueError, Exception)):
        rng.randint(5, 5)


def test_randint_inverted_bounds_raises() -> None:
    rng = RandomGenerator()
    with pytest.raises((ValueError, Exception)):
        rng.randint(10, 5)


# ---------------------------------------------------------------------------
# shuffle
# ---------------------------------------------------------------------------


def test_shuffle_returns_permutation_of_input() -> None:
    rng = RandomGenerator(seed=0)
    items = list(range(10))
    result = rng.shuffle(items)
    assert sorted(result) == items


def test_shuffle_does_not_mutate_input() -> None:
    rng = RandomGenerator()
    original = [1, 2, 3, 4, 5]
    copy = list(original)
    rng.shuffle(original)
    assert original == copy


def test_shuffle_empty_list_returns_empty_list() -> None:
    rng = RandomGenerator()
    assert rng.shuffle([]) == []


def test_shuffle_single_element_list_returns_same() -> None:
    rng = RandomGenerator()
    assert rng.shuffle([42]) == [42]


# ---------------------------------------------------------------------------
# choose
# ---------------------------------------------------------------------------


def test_choose_returns_element_from_options() -> None:
    rng = RandomGenerator(seed=0)
    options = ["a", "b", "c"]
    for _ in range(20):
        assert rng.choose(options) in options


def test_choose_with_weights_biases_selection() -> None:
    rng = RandomGenerator(seed=0)
    options = [0, 1]
    weights = [0.0, 1.0]
    results = [rng.choose(options, weights=weights) for _ in range(20)]
    assert all(r == 1 for r in results)


def test_choose_empty_options_raises() -> None:
    rng = RandomGenerator()
    with pytest.raises((ValueError, IndexError, Exception)):
        rng.choose([])


def test_choose_single_option_always_returns_it() -> None:
    rng = RandomGenerator()
    assert rng.choose(["only"]) == "only"


# ---------------------------------------------------------------------------
# choice
# ---------------------------------------------------------------------------


def test_choice_with_replacement_returns_correct_length() -> None:
    rng = RandomGenerator(seed=0)
    result = rng.choice(list(range(5)), values=10, replace=True)
    assert len(result) == 10


def test_choice_with_replacement_allows_duplicates() -> None:
    rng = RandomGenerator(seed=0)
    options = [1, 2]
    results = rng.choice(options, values=20, replace=True)
    assert len(results) == 20


def test_choice_without_replacement_returns_unique_elements() -> None:
    rng = RandomGenerator(seed=0)
    options = list(range(10))
    result = rng.choice(options, values=5, replace=False)
    assert len(result) == 5
    assert len(set(result)) == 5


def test_choice_without_replacement_exceeding_length_raises() -> None:
    rng = RandomGenerator()
    with pytest.raises((ValueError, Exception)):
        rng.choice([1, 2, 3], values=10, replace=False)


# ---------------------------------------------------------------------------
# gaussian
# ---------------------------------------------------------------------------


def test_gaussian_returns_list_of_n_floats() -> None:
    rng = RandomGenerator(seed=0)
    result = rng.gaussian(0.0, 1.0, n=50)
    assert len(result) == 50
    assert all(isinstance(v, float) for v in result)


def test_gaussian_mean_approximates_expected_value() -> None:
    rng = RandomGenerator(seed=0)
    result = rng.gaussian(10.0, 1.0, n=10_000)
    mean = sum(result) / len(result)
    assert abs(mean - 10.0) < 0.1


def test_gaussian_default_n_returns_single_element_list() -> None:
    rng = RandomGenerator()
    assert len(rng.gaussian(0.0, 1.0)) == 1


def test_gaussian_zero_stddev_raises() -> None:
    rng = RandomGenerator()
    with pytest.raises((ValueError, Exception)):
        rng.gaussian(0.0, 0.0, n=1)


# ---------------------------------------------------------------------------
# uniform
# ---------------------------------------------------------------------------


def test_uniform_values_within_bounds() -> None:
    rng = RandomGenerator(seed=0)
    result = rng.uniform(2.0, 5.0, n=100)
    assert all(2.0 <= v <= 5.0 for v in result)


def test_uniform_default_n_returns_single_element_list() -> None:
    rng = RandomGenerator()
    assert len(rng.uniform(0.0, 1.0)) == 1


def test_uniform_equal_bounds_returns_constant() -> None:
    rng = RandomGenerator()
    result = rng.uniform(3.0, 3.0, n=5)
    assert all(v == pytest.approx(3.0) for v in result)


def test_uniform_inverted_bounds_raises() -> None:
    rng = RandomGenerator()
    with pytest.raises((ValueError, Exception)):
        rng.uniform(5.0, 2.0)


# ---------------------------------------------------------------------------
# exponential
# ---------------------------------------------------------------------------


def test_exponential_returns_positive_values() -> None:
    rng = RandomGenerator(seed=0)
    result = rng.exponential(1.0, n=100)
    assert all(v >= 0.0 for v in result)


def test_exponential_mean_approximates_inverse_rate() -> None:
    rng = RandomGenerator(seed=0)
    rate = 2.0
    result = rng.exponential(rate, n=10_000)
    mean = sum(result) / len(result)
    assert abs(mean - 1.0 / rate) < 0.05


def test_exponential_default_n_returns_single_element_list() -> None:
    rng = RandomGenerator()
    assert len(rng.exponential(1.0)) == 1


def test_exponential_non_positive_rate_raises() -> None:
    rng = RandomGenerator()
    with pytest.raises((ValueError, Exception)):
        rng.exponential(0.0)
    with pytest.raises((ValueError, Exception)):
        rng.exponential(-1.0)


# ---------------------------------------------------------------------------
# Aliases
# ---------------------------------------------------------------------------


def test_random_alias_matches_rand() -> None:
    rng1 = RandomGenerator(seed=5)
    rng2 = RandomGenerator(seed=5)
    assert rng1.random(5) == rng2.rand(5)


def test_normal_alias_matches_gaussian() -> None:
    rng1 = RandomGenerator(seed=5)
    rng2 = RandomGenerator(seed=5)
    assert rng1.normal(0.0, 1.0, 5) == rng2.gaussian(0.0, 1.0, 5)


def test_sample_alias_returns_single_element_without_replacement() -> None:
    rng = RandomGenerator(seed=0)
    options = list(range(10))
    result = rng.sample(options)
    assert result in options


def test_samples_alias_returns_multiple_without_replacement() -> None:
    rng = RandomGenerator(seed=0)
    options = list(range(10))
    result = rng.samples(options, values=5)
    assert len(result) == 5
    assert len(set(result)) == 5
