from __future__ import annotations

from math import erf, exp, pi, sqrt

import numpy as np
import pytest

from fgx.mathing.randoming import RandomGenerator

# ---------------------------------------------------------------------------
# Construction, seed management, numpy backend
# ---------------------------------------------------------------------------


def test_default_seed_is_42_and_reproducible_across_instances() -> None:
    rng1 = RandomGenerator()
    rng2 = RandomGenerator()

    assert rng1.seed == 42
    assert np.array_equal(rng1.rand(5), rng2.rand(5))


def test_explicit_seed_produces_same_sequence() -> None:
    rng1 = RandomGenerator(seed=7)
    rng2 = RandomGenerator(seed=7)

    assert np.array_equal(rng1.rand(5), rng2.rand(5))


def test_generator_is_backed_by_numpy_pcg64() -> None:
    rng = RandomGenerator(seed=3)
    reference = np.random.Generator(np.random.PCG64(3))

    assert isinstance(rng.numpy, np.random.Generator)
    assert isinstance(rng.numpy.bit_generator, np.random.PCG64)
    assert np.array_equal(rng.rand(4), reference.random(4))


def test_different_seeds_produce_different_sequences() -> None:
    rng1 = RandomGenerator(seed=1)
    rng2 = RandomGenerator(seed=2)

    assert not np.array_equal(rng1.rand(10), rng2.rand(10))


def test_none_seed_draws_a_readable_seed_that_reproduces_the_sequence() -> None:
    rng = RandomGenerator(seed=None)
    replay = RandomGenerator(seed=rng.seed)

    assert isinstance(rng.seed, int)
    assert rng.seed >= 0
    assert np.array_equal(rng.rand(10), replay.rand(10))


def test_none_seed_generators_differ() -> None:
    rng1 = RandomGenerator(seed=None)
    rng2 = RandomGenerator(seed=None)

    assert not np.array_equal(rng1.rand(10), rng2.rand(10))


def test_zero_seed_is_accepted() -> None:
    rng = RandomGenerator(seed=0)

    assert rng.seed == 0
    assert rng.rand(1).shape == (1,)


def test_numpy_integer_seed_is_accepted() -> None:
    rng = RandomGenerator(seed=np.int64(9))

    assert rng.seed == 9
    assert np.array_equal(rng.rand(3), RandomGenerator(9).rand(3))


def test_negative_seed_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator(seed=-1)


@pytest.mark.parametrize("seed", [1.5, "42", True])
def test_non_integer_seed_raises(seed: object) -> None:
    with pytest.raises(TypeError):
        RandomGenerator(seed=seed)  # type: ignore[arg-type]


def test_set_seed_resets_sequence_reproducibly() -> None:
    rng = RandomGenerator(seed=1)
    first_run = rng.rand(5)
    rng.set_seed(1)

    assert np.array_equal(rng.rand(5), first_run)


def test_set_seed_updates_seed_property() -> None:
    rng = RandomGenerator(seed=1)
    rng.set_seed(123)

    assert rng.seed == 123
    assert np.array_equal(rng.rand(3), RandomGenerator(123).rand(3))


def test_set_seed_with_none_changes_sequence() -> None:
    rng = RandomGenerator(seed=42)
    baseline = rng.rand(5)
    rng.set_seed(None)

    assert not np.array_equal(rng.rand(5), baseline)


def test_set_seed_rejects_negative_seed() -> None:
    rng = RandomGenerator()

    with pytest.raises(ValueError):
        rng.set_seed(-5)


def test_reset_restores_state_to_last_set_seed() -> None:
    rng = RandomGenerator(seed=99)
    first = rng.rand(5)
    rng.rand(10)
    rng.reset()

    assert np.array_equal(rng.rand(5), first)


def test_reset_after_set_seed_uses_new_seed() -> None:
    rng = RandomGenerator(seed=1)
    rng.set_seed(2)
    first = rng.rand(5)
    rng.rand(10)
    rng.reset()

    assert np.array_equal(rng.rand(5), first)


def test_reset_also_restores_draws_made_through_numpy_property() -> None:
    rng = RandomGenerator(seed=4)
    first = rng.numpy.normal(size=3)
    rng.reset()

    assert np.array_equal(rng.numpy.normal(size=3), first)


def test_reset_on_fresh_generator_keeps_initial_state() -> None:
    rng = RandomGenerator(seed=8)
    rng.reset()

    assert np.array_equal(rng.rand(3), RandomGenerator(8).rand(3))


def test_numpy_property_draws_advance_the_instance_state() -> None:
    rng = RandomGenerator(seed=5)
    untouched = RandomGenerator(seed=5)
    rng.numpy.random(2)

    assert not np.array_equal(rng.rand(2), untouched.rand(2))


def test_repr_shows_seed() -> None:
    assert repr(RandomGenerator(seed=17)) == "RandomGenerator(seed=17)"


# ---------------------------------------------------------------------------
# derive_seed
# ---------------------------------------------------------------------------


def test_derive_seed_is_reproducible() -> None:
    assert RandomGenerator(11).derive_seed() == RandomGenerator(11).derive_seed()


def test_derive_seed_returns_int_in_sklearn_range() -> None:
    rng = RandomGenerator(0)
    seeds = [rng.derive_seed() for _ in range(200)]

    assert all(isinstance(seed, int) for seed in seeds)
    assert all(0 <= seed < 2**31 - 1 for seed in seeds)


def test_derive_seed_advances_the_generator() -> None:
    rng = RandomGenerator(12)

    assert rng.derive_seed() != rng.derive_seed()


def test_derive_seed_is_independent_from_real_random() -> None:
    rng1 = RandomGenerator(13)
    rng2 = RandomGenerator(13)
    RandomGenerator.real_random()

    assert rng1.derive_seed() == rng2.derive_seed()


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


def test_real_random_does_not_affect_instance_state() -> None:
    rng = RandomGenerator(2)
    RandomGenerator.real_random()

    assert np.array_equal(rng.rand(3), RandomGenerator(2).rand(3))


# ---------------------------------------------------------------------------
# rand / random
# ---------------------------------------------------------------------------


def test_rand_default_returns_array_of_one_float() -> None:
    result = RandomGenerator().rand()

    assert isinstance(result, np.ndarray)
    assert result.shape == (1,)
    assert result.dtype == float
    assert 0.0 <= result[0] < 1.0


def test_rand_n_returns_array_of_n_floats_in_unit_interval() -> None:
    result = RandomGenerator().rand(10)

    assert result.shape == (10,)
    assert np.all((result >= 0.0) & (result < 1.0))


def test_rand_n_zero_returns_empty_array() -> None:
    result = RandomGenerator().rand(0)

    assert result.shape == (0,)


def test_rand_negative_n_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().rand(-1)


def test_rand_non_integer_n_raises() -> None:
    with pytest.raises(TypeError):
        RandomGenerator().rand(2.5)  # type: ignore[arg-type]


def test_random_alias_matches_rand() -> None:
    assert np.array_equal(RandomGenerator(seed=5).random(5), RandomGenerator(seed=5).rand(5))


def test_random_alias_default_returns_one_value() -> None:
    assert RandomGenerator().random().shape == (1,)


def test_random_alias_zero_values_returns_empty_array() -> None:
    assert RandomGenerator().random(0).size == 0


def test_random_alias_negative_n_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().random(-3)


# ---------------------------------------------------------------------------
# randint / integers
# ---------------------------------------------------------------------------


def test_randint_returns_python_int_in_range() -> None:
    rng = RandomGenerator(seed=0)
    values = [rng.randint(3, 10) for _ in range(50)]

    assert all(isinstance(value, int) for value in values)
    assert all(3 <= value < 10 for value in values)


def test_randint_is_reproducible() -> None:
    assert RandomGenerator(1).randint(0, 1000) == RandomGenerator(1).randint(0, 1000)


def test_randint_single_value_range_returns_lower_bound() -> None:
    assert RandomGenerator().randint(5, 6) == 5


@pytest.mark.parametrize(("a", "b"), [(5, 5), (10, 5)])
def test_randint_invalid_bounds_raise(a: int, b: int) -> None:
    with pytest.raises(ValueError):
        RandomGenerator().randint(a, b)


def test_integers_with_size_returns_int_array_in_range() -> None:
    values = RandomGenerator(0).integers(-2, 3, size=100)

    assert isinstance(values, np.ndarray)
    assert values.shape == (100,)
    assert np.issubdtype(values.dtype, np.integer)
    assert values.min() >= -2
    assert values.max() < 3


def test_integers_without_size_returns_python_int() -> None:
    value = RandomGenerator(0).integers(0, 10)

    assert isinstance(value, int)
    assert 0 <= value < 10


def test_integers_with_zero_size_returns_empty_array() -> None:
    values = RandomGenerator(0).integers(0, 10, size=0)

    assert isinstance(values, np.ndarray)
    assert values.shape == (0,)


def test_integers_invalid_bounds_raise() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().integers(4, 4)


def test_integers_negative_size_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().integers(0, 4, size=-1)


# ---------------------------------------------------------------------------
# shuffle / permutation
# ---------------------------------------------------------------------------


def test_shuffle_returns_permutation_of_input() -> None:
    items = list(range(10))
    result = RandomGenerator(seed=0).shuffle(items)

    assert isinstance(result, np.ndarray)
    assert sorted(result.tolist()) == items


def test_shuffle_does_not_mutate_input() -> None:
    original = [1, 2, 3, 4, 5]
    array = np.array(original)
    RandomGenerator().shuffle(original)
    RandomGenerator().shuffle(array)

    assert original == [1, 2, 3, 4, 5]
    assert array.tolist() == [1, 2, 3, 4, 5]


def test_shuffle_keeps_tuples_and_mixed_items_intact() -> None:
    items = [(1, 2), "a", 3]
    result = RandomGenerator(seed=1).shuffle(items)

    assert result.shape == (3,)
    assert sorted(map(repr, result.tolist())) == sorted(map(repr, items))


def test_shuffle_empty_list_returns_empty_array() -> None:
    assert RandomGenerator().shuffle([]).size == 0


def test_shuffle_single_element_returns_same() -> None:
    assert RandomGenerator().shuffle([42]).tolist() == [42]


def test_shuffle_rejects_non_iterable() -> None:
    with pytest.raises(TypeError):
        RandomGenerator().shuffle(5)  # type: ignore[arg-type]


def test_permutation_of_int_returns_permuted_range() -> None:
    result = RandomGenerator(0).permutation(6)

    assert sorted(result.tolist()) == list(range(6))


def test_permutation_of_matrix_permutes_rows() -> None:
    matrix = np.arange(12).reshape(4, 3)
    result = RandomGenerator(0).permutation(matrix)

    assert result.shape == (4, 3)
    assert sorted(map(tuple, result.tolist())) == sorted(map(tuple, matrix.tolist()))
    assert np.array_equal(matrix, np.arange(12).reshape(4, 3))


def test_permutation_is_reproducible() -> None:
    assert np.array_equal(RandomGenerator(3).permutation(20), RandomGenerator(3).permutation(20))


def test_permutation_of_zero_returns_empty_array() -> None:
    assert RandomGenerator().permutation(0).size == 0


def test_permutation_negative_int_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().permutation(-2)


# ---------------------------------------------------------------------------
# choose / sample
# ---------------------------------------------------------------------------


def test_choose_returns_element_from_options() -> None:
    rng = RandomGenerator(seed=0)
    options = ["a", "b", "c"]

    assert all(rng.choose(options) in options for _ in range(20))


def test_choose_returns_the_original_object() -> None:
    marker = (1, "x")

    assert RandomGenerator().choose([marker]) is marker


def test_choose_with_weights_biases_selection() -> None:
    rng = RandomGenerator(seed=0)
    results = [rng.choose([0, 1], weights=[0.0, 1.0]) for _ in range(20)]

    assert all(result == 1 for result in results)


def test_choose_single_option_always_returns_it() -> None:
    assert RandomGenerator().choose(["only"]) == "only"


def test_choose_empty_options_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().choose([])


@pytest.mark.parametrize("weights", [[1.0], [-1.0, 2.0], [0.0, 0.0], [np.nan, 1.0]])
def test_choose_invalid_weights_raise(weights: list[float]) -> None:
    with pytest.raises(ValueError):
        RandomGenerator().choose(["a", "b"], weights=weights)


def test_sample_alias_returns_single_element() -> None:
    options = list(range(10))

    assert RandomGenerator(seed=0).sample(options) in options


def test_sample_alias_respects_weights() -> None:
    assert RandomGenerator(seed=0).sample(["x", "y"], weights=[1.0, 0.0]) == "x"


def test_sample_alias_single_option_returns_it() -> None:
    assert RandomGenerator().sample([7]) == 7


def test_sample_alias_empty_options_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().sample([])


# ---------------------------------------------------------------------------
# choice / samples
# ---------------------------------------------------------------------------


def test_choice_with_replacement_returns_array_of_requested_length() -> None:
    result = RandomGenerator(seed=0).choice(list(range(5)), values=10, replace=True)

    assert isinstance(result, np.ndarray)
    assert result.shape == (10,)
    assert set(result.tolist()) <= set(range(5))


def test_choice_without_replacement_returns_unique_elements() -> None:
    result = RandomGenerator(seed=0).choice(list(range(10)), values=5, replace=False)

    assert len(set(result.tolist())) == 5


def test_choice_weighted_without_replacement_skips_zero_weights() -> None:
    result = RandomGenerator(seed=0).choice(["a", "b", "c"], 2, weights=[1, 0, 1], replace=False)

    assert sorted(result.tolist()) == ["a", "c"]


def test_choice_zero_values_returns_empty_array() -> None:
    assert RandomGenerator().choice([1, 2, 3], values=0).size == 0


def test_choice_without_replacement_exceeding_length_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().choice([1, 2, 3], values=10, replace=False)


def test_choice_without_replacement_exceeding_positive_weights_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().choice([1, 2, 3], values=3, weights=[1, 0, 1], replace=False)


def test_choice_from_empty_options_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().choice([], values=2)


def test_samples_alias_returns_unique_elements() -> None:
    result = RandomGenerator(seed=0).samples(list(range(10)), values=5)

    assert result.shape == (5,)
    assert len(set(result.tolist())) == 5


def test_samples_alias_all_options_is_a_permutation() -> None:
    result = RandomGenerator(seed=0).samples(list(range(20)), values=20)

    assert sorted(result.tolist()) == list(range(20))


def test_samples_alias_zero_values_returns_empty_array() -> None:
    assert RandomGenerator().samples([1, 2], values=0).size == 0


def test_samples_alias_too_many_values_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().samples([1, 2], values=3)


# ---------------------------------------------------------------------------
# gaussian / normal
# ---------------------------------------------------------------------------


def test_gaussian_returns_float_array_of_n_values() -> None:
    result = RandomGenerator(seed=0).gaussian(0.0, 1.0, n=50)

    assert isinstance(result, np.ndarray)
    assert result.shape == (50,)
    assert result.dtype == float


def test_gaussian_moments_approximate_parameters() -> None:
    result = RandomGenerator(seed=0).gaussian(10.0, 2.0, n=20_000)

    assert abs(result.mean() - 10.0) < 0.05
    assert abs(result.std() - 2.0) < 0.05


def test_gaussian_zero_values_returns_empty_array() -> None:
    assert RandomGenerator().gaussian(0.0, 1.0, n=0).size == 0


@pytest.mark.parametrize("stddev", [0.0, -1.0, np.nan])
def test_gaussian_non_positive_stddev_raises(stddev: float) -> None:
    with pytest.raises(ValueError):
        RandomGenerator().gaussian(0.0, stddev, n=1)


def test_normal_alias_matches_gaussian() -> None:
    assert np.array_equal(
        RandomGenerator(seed=5).normal(0.0, 1.0, 5), RandomGenerator(seed=5).gaussian(0.0, 1.0, 5)
    )


def test_normal_alias_default_returns_one_value() -> None:
    assert RandomGenerator().normal(1.0, 1.0).shape == (1,)


def test_normal_alias_zero_values_returns_empty_array() -> None:
    assert RandomGenerator().normal(1.0, 1.0, 0).size == 0


def test_normal_alias_negative_n_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().normal(0.0, 1.0, -1)


# ---------------------------------------------------------------------------
# uniform
# ---------------------------------------------------------------------------


def test_uniform_values_within_bounds() -> None:
    result = RandomGenerator(seed=0).uniform(2.0, 5.0, n=100)

    assert result.shape == (100,)
    assert np.all((result >= 2.0) & (result < 5.0))


def test_uniform_mean_approximates_midpoint() -> None:
    result = RandomGenerator(seed=0).uniform(-1.0, 3.0, n=20_000)

    assert abs(result.mean() - 1.0) < 0.05


def test_uniform_equal_bounds_returns_constant() -> None:
    result = RandomGenerator().uniform(3.0, 3.0, n=5)

    assert np.all(result == 3.0)


def test_uniform_inverted_bounds_raises() -> None:
    with pytest.raises(ValueError):
        RandomGenerator().uniform(5.0, 2.0)


# ---------------------------------------------------------------------------
# exponential
# ---------------------------------------------------------------------------


def test_exponential_returns_non_negative_values() -> None:
    result = RandomGenerator(seed=0).exponential(1.0, n=100)

    assert result.shape == (100,)
    assert np.all(result >= 0.0)


def test_exponential_mean_approximates_inverse_rate() -> None:
    result = RandomGenerator(seed=0).exponential(2.0, n=20_000)

    assert abs(result.mean() - 0.5) < 0.02


def test_exponential_zero_values_returns_empty_array() -> None:
    assert RandomGenerator().exponential(1.0, n=0).size == 0


@pytest.mark.parametrize("rate", [0.0, -1.0])
def test_exponential_non_positive_rate_raises(rate: float) -> None:
    with pytest.raises(ValueError):
        RandomGenerator().exponential(rate)


# ---------------------------------------------------------------------------
# truncated_normal
# ---------------------------------------------------------------------------


def _truncated_normal_mean(mean: float, std: float, low: float, high: float) -> float:
    """Return the analytic mean of a Gaussian truncated to ``[low, high]``."""
    alpha = (low - mean) / std
    beta = (high - mean) / std

    def phi(z: float) -> float:
        return exp(-0.5 * z * z) / sqrt(2.0 * pi)

    def cdf(z: float) -> float:
        return 0.5 * (1.0 + erf(z / sqrt(2.0)))

    return mean + std * (phi(alpha) - phi(beta)) / (cdf(beta) - cdf(alpha))


def test_truncated_normal_values_stay_within_bounds() -> None:
    result = RandomGenerator(seed=0).truncated_normal(0.0, 2.0, -1.0, 1.5, n=5_000)

    assert result.shape == (5_000,)
    assert np.all((result >= -1.0) & (result <= 1.5))


def test_truncated_normal_redraws_instead_of_clipping() -> None:
    result = RandomGenerator(seed=0).truncated_normal(0.0, 5.0, -1.0, 1.0, n=5_000)

    # Clipping would pile ~84% of the mass exactly on the bounds.
    assert np.count_nonzero(np.isin(result, [-1.0, 1.0])) == 0
    assert abs(result.mean() - _truncated_normal_mean(0.0, 5.0, -1.0, 1.0)) < 0.03


def test_truncated_normal_is_reproducible() -> None:
    first = RandomGenerator(4).truncated_normal(1.0, 1.0, 0.0, 2.0, n=100)
    second = RandomGenerator(4).truncated_normal(1.0, 1.0, 0.0, 2.0, n=100)

    assert np.array_equal(first, second)


def test_truncated_normal_supports_one_sided_and_zero_draws() -> None:
    rng = RandomGenerator(seed=1)

    assert rng.truncated_normal(0.0, 1.0, 0.0, np.inf, n=0).size == 0
    assert np.all(rng.truncated_normal(0.0, 1.0, 0.0, np.inf, n=200) >= 0.0)


@pytest.mark.parametrize(
    ("mean", "std", "low", "high"),
    [
        (0.0, 0.0, -1.0, 1.0),
        (0.0, 1.0, 1.0, 1.0),
        (0.0, 1.0, 2.0, -2.0),
        (np.nan, 1.0, -1.0, 1.0),
        (0.0, 1.0, 50.0, 60.0),
    ],
)
def test_truncated_normal_invalid_arguments_raise(
    mean: float, std: float, low: float, high: float
) -> None:
    with pytest.raises(ValueError):
        RandomGenerator().truncated_normal(mean, std, low, high, n=3)


def test_permutation_of_boolean_raises() -> None:
    with pytest.raises(TypeError):
        RandomGenerator().permutation(True)
