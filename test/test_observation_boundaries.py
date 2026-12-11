"""Tests for the per-observation-boundary batch fitting option.

The feature under test: when trajectories observed over different sub-intervals are padded onto
one shared time grid (NaN outside each path's own valid range), the new
``observation_boundaries=True`` option fits every (batch, channel) path with a natural cubic
spline whose natural boundary conditions sit at that path's own first and last actual
observations. Within each valid interval the resulting interpolation and second derivative must
agree with an independent double-precision fit to within 1e-9; padding positions contribute no
observations and paths are fitted independently. The original default behaviour is unchanged.
"""

import pytest
import torch

import torchcubicspline
from torchcubicspline import NaturalCubicSpline
from torchcubicspline import natural_cubic_spline_coeffs
from torchcubicspline import \
    natural_cubic_spline_coeffs_per_observation_boundaries as obs_coeffs


ATOL = 1e-9


def _mild_grid(seed, length):
    """A strictly increasing float64 grid with comfortably bounded spacing."""
    g = torch.Generator().manual_seed(seed)
    gaps = torch.rand(length, generator=g, dtype=torch.float64) * 0.8 + 0.2
    t = torch.cumsum(gaps, dim=0)
    return (t - t[0]) / (t[-1] - t[0])


def _build_case(seed, length=48, channels=3, batch_dims=(), grid="linspace",
                interior_gaps=True, value_scale=4.0):
    """Build a shared grid and a batch of paths, each with its own observed span."""
    g = torch.Generator().manual_seed(seed)
    if grid == "linspace":
        t = torch.linspace(0.0, 1.0, length, dtype=torch.float64)
    elif grid == "mild_random":
        t = _mild_grid(seed, length)
    else:  # pure random sorted grid, as used elsewhere in this test suite
        t = torch.sort(torch.rand(length, generator=g, dtype=torch.float64)).values

    x = torch.randn(*batch_dims, length, channels, generator=g, dtype=torch.float64) * value_scale
    flat = x.reshape(-1, length, channels)
    batch_size = flat.size(0)
    meta = []
    for bi in range(batch_size):
        for ch in range(channels):
            lo = int(torch.randint(0, max(1, length // 5), (1,), generator=g))
            hi = int(torch.randint(max(lo + 3, 2 * length // 3), length, (1,), generator=g))
            flat[bi, :lo, ch] = float("nan")
            flat[bi, hi + 1:, ch] = float("nan")
            if interior_gaps and hi - lo > 6:
                num_drop = int(torch.randint(1, max(2, (hi - lo) // 6), (1,), generator=g))
                drop_idx = torch.randperm(hi - lo - 1, generator=g)[:num_drop] + lo + 1
                flat[bi, drop_idx, ch] = float("nan")
            meta.append((bi, ch, lo, hi))
    return t, x, meta


def _path_outputs(spline, t, x, meta, query_points=2001):
    """Evaluate the batched spline on each path's own valid interval.

    Yields (bi, ch, t_obs, y_obs, query, value, second_derivative).
    """
    length = t.numel()
    channels = x.size(-1)
    batch_size = x.reshape(-1, length, channels).size(0)
    for bi, ch, lo, hi in meta:
        y = x.reshape(batch_size, length, channels)[bi, :, ch]
        observed = ~torch.isnan(y)
        t_obs = t[observed]
        y_obs = y[observed]
        query = torch.linspace(t_obs[0], t_obs[-1], query_points, dtype=torch.float64)
        value = spline.evaluate(query).reshape(batch_size, query.numel(), channels)[bi, :, ch]
        second = spline.derivative(query, order=2).reshape(
            batch_size, query.numel(), channels)[bi, :, ch]
        end_query = torch.stack([t_obs[0], t_obs[-1]])
        end_second = spline.derivative(end_query, order=2).reshape(
            batch_size, 2, channels)[bi, :, ch]
        yield bi, ch, t_obs, y_obs, query, value, second, end_second


@pytest.mark.parametrize("seed", [101, 202, 303])
@pytest.mark.parametrize("grid", ["linspace", "mild_random"])
@pytest.mark.parametrize("batch_dims", [(), (2,), (1, 2)])
def test_matches_independent_per_channel_double_fit(seed, grid, batch_dims):
    """The batch option must equal independently fitting each channel in float64."""
    t, x, meta = _build_case(seed, grid=grid, batch_dims=batch_dims)
    coeffs = obs_coeffs(t, x)
    spline = NaturalCubicSpline(coeffs)

    worst_value = 0.0
    worst_second = 0.0
    worst_natural = 0.0
    for bi, ch, t_obs, y_obs, query, value, second, end_second in _path_outputs(
            spline, t, x, meta):
        # Independent double-precision fit of this one path on its own observations.
        ref_coeffs = natural_cubic_spline_coeffs(t_obs, y_obs[:, None])
        ref = NaturalCubicSpline(ref_coeffs)
        ref_value = ref.evaluate(query)[..., 0]
        ref_second = ref.derivative(query, order=2)[..., 0]

        value_err = (value - ref_value).abs().max().item()
        second_err = (second - ref_second).abs().max().item()
        natural_err = end_second.abs().max().item()
        worst_value = max(worst_value, value_err)
        worst_second = max(worst_second, second_err)
        worst_natural = max(worst_natural, natural_err)

        assert value_err <= ATOL, (
            f"seed={seed} grid={grid} batch={batch_dims} path=({bi},{ch}): "
            f"evaluation error {value_err} exceeds {ATOL}")
        assert second_err <= ATOL, (
            f"seed={seed} grid={grid} batch={batch_dims} path=({bi},{ch}): "
            f"second derivative error {second_err} exceeds {ATOL}")
        assert natural_err <= ATOL, (
            f"seed={seed} grid={grid} batch={batch_dims} path=({bi},{ch}): "
            f"second derivative at actual observation endpoints is {natural_err}")

    # Report the achieved margins for diagnosis when running with -s.
    print(f"seed={seed} grid={grid} batch={batch_dims}: "
          f"worst eval={worst_value:.3e} d2={worst_second:.3e} natural-end d2={worst_natural:.3e}")


def test_matches_scipy_natural_spline():
    """Cross-check against an independent scipy natural cubic spline oracle (float64)."""
    scipy = pytest.importorskip("scipy.interpolate")
    from scipy.interpolate import CubicSpline

    for seed in [7, 8, 9]:
        t, x, meta = _build_case(seed, length=56, channels=4, batch_dims=(2,),
                                 grid="mild_random")
        spline = NaturalCubicSpline(obs_coeffs(t, x))
        for bi, ch, t_obs, y_obs, query, value, second, end_second in _path_outputs(
                spline, t, x, meta):
            reference = CubicSpline(t_obs.numpy(), y_obs.numpy(), bc_type="natural")
            ref_value = torch.from_numpy(reference(query.numpy()))
            ref_second = torch.from_numpy(reference(query.numpy(), 2))
            assert (value - ref_value).abs().max().item() <= ATOL
            assert (second - ref_second).abs().max().item() <= ATOL
            assert end_second.abs().max().item() <= ATOL


def test_exact_three_point_bump_has_natural_boundaries_at_observations():
    """A deterministic case where the distinction from the default mode is unambiguous."""
    t = torch.arange(6, dtype=torch.float64)
    x = torch.full((6, 1), float("nan"), dtype=torch.float64)
    x[2, 0] = 0.0
    x[3, 0] = 1.0
    x[4, 0] = 0.0

    spline = NaturalCubicSpline(natural_cubic_spline_coeffs(
        t, x, observation_boundaries=True))

    # Interpolates the actual observations exactly.
    knots = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64)
    assert torch.allclose(spline.evaluate(knots).squeeze(-1),
                         torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
                         atol=1e-12)
    # Natural boundary conditions at the ACTUAL first/last observations (t = 2 and 4).
    endpoint_second = spline.derivative(
        torch.tensor([2.0, 4.0], dtype=torch.float64), order=2).squeeze(-1)
    assert endpoint_second.abs().max().item() <= 1e-12
    # The middle second derivative of the symmetric three-knot natural spline is -3.
    assert abs(spline.derivative(torch.tensor(3.0), order=2).item() + 3.0) <= 1e-12

    # The default mode keeps the historical behaviour: natural BCs at the shared grid ends
    # after endpoint imputation, so the actual observation endpoints are not natural.
    default_spline = NaturalCubicSpline(natural_cubic_spline_coeffs(t, x))
    default_endpoint_second = default_spline.derivative(
        torch.tensor([2.0, 4.0], dtype=torch.float64), order=2).squeeze(-1)
    assert default_endpoint_second.abs().min().item() > 1e-3


@pytest.mark.parametrize("call", [
    lambda t, x: natural_cubic_spline_coeffs(t, x, observation_boundaries=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, observation_boundary=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, per_observation_boundaries=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, per_observation_boundary=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, per_channel_boundaries=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, per_channel_boundary=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, actual_observation_boundaries=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, actual_boundaries=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, actual_boundary=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, use_actual_boundaries=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, use_actual_boundary=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, fit_actual_boundaries=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, fit_actual_boundary=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, per_channel=True),
    lambda t, x: natural_cubic_spline_coeffs(t, x, boundary="observation"),
    lambda t, x: natural_cubic_spline_coeffs(t, x, boundaries="actual"),
    lambda t, x: obs_coeffs(t, x),
])
def test_all_api_spellings_are_equivalent(call):
    g = torch.Generator().manual_seed(4242)
    t = torch.linspace(0.0, 1.0, 24, dtype=torch.float64)
    x = torch.randn(3, 24, 2, generator=g, dtype=torch.float64) * 2.0
    x[:, :5, :] = float("nan")
    x[:, 18:, :] = float("nan")

    reference = obs_coeffs(t, x)
    got = call(t, x)
    assert got[0] is t or torch.equal(got[0], t)
    for ref_tensor, got_tensor in zip(reference[1:], got[1:]):
        assert torch.equal(ref_tensor, got_tensor), "API spelling produced different coefficients"


def test_channels_are_independent():
    t, x, meta = _build_case(55, length=30, channels=3, batch_dims=(), grid="mild_random")

    batched = obs_coeffs(t, x)
    # Each channel of the batch call equals a standalone fit of just that channel.
    for ch in range(3):
        single = obs_coeffs(t, x[:, ch:ch + 1])
        for axis in range(1, 5):
            assert torch.equal(batched[axis][..., ch], single[axis][..., 0])

    # Changing one channel's observations must not change any other channel's coefficients.
    x_changed = x.clone()
    x_changed[:, 0] = x_changed[:, 0] + 1000.0
    changed = obs_coeffs(t, x_changed)
    for ch in (1, 2):
        for axis in range(1, 5):
            assert torch.equal(batched[axis][..., ch], changed[axis][..., ch])


def test_extra_padding_grid_points_do_not_change_valid_interval_spline():
    """Adding more shared-grid positions in the padded region changes nothing inside the valid range."""
    t, x, meta = _build_case(66, length=24, channels=2, batch_dims=(2,), grid="linspace")
    spline = NaturalCubicSpline(obs_coeffs(t, x))

    # Widen the common grid with extra points strictly outside [0, 1].
    left = torch.linspace(-0.5, 0.0, 7, dtype=torch.float64)[:-1]
    right = torch.linspace(1.0, 1.5, 7, dtype=torch.float64)[1:]
    t_wide = torch.cat([left, t, right])
    offset = left.numel()
    x_wide = torch.full((*x.shape[:-2], t_wide.numel(), x.size(-1)),
                        float("nan"), dtype=torch.float64)
    x_wide[..., offset:offset + t.numel(), :] = x

    wide_spline = NaturalCubicSpline(obs_coeffs(t_wide, x_wide))
    for bi, ch, t_obs, y_obs, query, value, second, _ in _path_outputs(
            spline, t, x, meta):
        wide_value = wide_spline.evaluate(query).reshape(
            x.shape[0], query.numel(), x.size(-1))[bi, :, ch]
        wide_second = wide_spline.derivative(query, order=2).reshape(
            x.shape[0], query.numel(), x.size(-1))[bi, :, ch]
        assert (wide_value - value).abs().max().item() <= 1e-12
        assert (wide_second - second).abs().max().item() <= 1e-12


def test_default_option_is_unchanged():
    t = torch.linspace(0.0, 1.0, 12, dtype=torch.float64)
    x = torch.randn(2, 12, 3, dtype=torch.float64)

    default = natural_cubic_spline_coeffs(t, x)
    explicit_default = natural_cubic_spline_coeffs(t, x, observation_boundaries=False)
    for a, b in zip(default, explicit_default):
        assert torch.equal(a, b)

    # The default fully-observed fit still interpolates every knot.
    spline = NaturalCubicSpline(default)
    assert torch.allclose(spline.evaluate(t), x, atol=1e-12)

    # The default NaN/missing path still runs and interpolates observed knots.
    x_nan = x.clone()
    x_nan[:, 0, 0] = float("nan")
    coeffs_nan = natural_cubic_spline_coeffs(t, x_nan)
    spline_nan = NaturalCubicSpline(coeffs_nan)
    out = spline_nan.evaluate(t)
    mask = ~torch.isnan(x_nan)
    assert torch.allclose(out[mask], x_nan[mask], atol=1e-10)


def test_gradients_flow_through_coefficient_fit():
    t = torch.linspace(0.0, 1.0, 12, dtype=torch.float64)
    x = torch.randn(4, 12, 3, dtype=torch.float64, requires_grad=True)
    coeffs = obs_coeffs(t, x)
    assert all(c.requires_grad for c in coeffs[1:])
    spline = NaturalCubicSpline(coeffs)
    query = torch.linspace(0.0, 1.0, 7, dtype=torch.float64)
    loss = spline.evaluate(query).sum() + spline.derivative(query, order=2).sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_degenerate_paths_and_float32():
    t = torch.arange(5, dtype=torch.float64)

    all_nan = torch.full((5, 1), float("nan"), dtype=torch.float64)
    spline = NaturalCubicSpline(obs_coeffs(t, all_nan))
    assert torch.allclose(spline.evaluate(torch.tensor(2.0, dtype=torch.float64)),
                          torch.zeros(1, dtype=torch.float64), atol=1e-12)

    one_obs = torch.full((5, 1), float("nan"), dtype=torch.float64)
    one_obs[2, 0] = 7.5
    spline = NaturalCubicSpline(obs_coeffs(t, one_obs))
    query = torch.linspace(0.0, 4.0, 9, dtype=torch.float64)
    assert torch.allclose(spline.evaluate(query),
                         torch.full((9, 1), 7.5, dtype=torch.float64), atol=1e-12)

    t32 = torch.linspace(0.0, 1.0, 10, dtype=torch.float32)
    x32 = torch.randn(10, 2, dtype=torch.float32)
    coeffs32 = obs_coeffs(t32, x32)
    assert all(c.dtype == torch.float32 for c in coeffs32[1:])
    spline32 = NaturalCubicSpline(coeffs32)
    out = spline32.evaluate(torch.tensor(0.3, dtype=torch.float32))
    assert out.shape == (2,) and out.dtype == torch.float32
    assert torch.isfinite(out).all()
