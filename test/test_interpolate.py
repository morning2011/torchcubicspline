import torch
import torchcubicspline


# Represents a random natural cubic spline with a single knot in the middle
class _Cubic:
    def __init__(self, batch_dims, num_channels, start, end):
        self.a = torch.randn(*batch_dims, num_channels, dtype=torch.float64) * 10
        self.b = torch.randn(*batch_dims, num_channels, dtype=torch.float64) * 10
        self.c = torch.randn(*batch_dims, num_channels, dtype=torch.float64) * 10
        self.d1 = -self.c / (3 * start)
        self.d2 = -self.c / (3 * end)

    def _normalise_dims(self, t):
        a = self.a
        b = self.b
        c = self.c
        d1 = self.d1
        d2 = self.d2
        for _ in t.shape:
            a = a.unsqueeze(-2)
            b = b.unsqueeze(-2)
            c = c.unsqueeze(-2)
            d1 = d1.unsqueeze(-2)
            d2 = d2.unsqueeze(-2)
        t = t.unsqueeze(-1)
        d = torch.where(t > 0, d2, d1)
        return a, b, c, d, t

    def evaluate(self, t):
        a, b, c, d, t = self._normalise_dims(t)
        t_sq = t ** 2
        t_cu = t_sq * t
        return a + b * t + c * t_sq + d * t_cu

    def derivative(self, t, order=1):
        a, b, c, d, t = self._normalise_dims(t)
        t_sq = t ** 2
        if order == 1:
            return b + 2 * c * t + 3 * d * t_sq
        elif order == 2:
            return 2 * c + 6 * d * t


def test_interp():
    for _ in range(10):
        for drop in (False, True):
            num_points = torch.randint(low=5, high=100, size=(1,)).item()
            times1 = torch.rand(num_points // 2, dtype=torch.float64) - 1
            times2 = torch.rand(num_points // 2, dtype=torch.float64)
            times = torch.cat([times1, times2, torch.tensor([0.], dtype=torch.float64)]).sort().values
            num_channels = torch.randint(low=1, high=3, size=(1,)).item()
            num_batch_dims = torch.randint(low=0, high=3, size=(1,)).item()
            batch_dims = []
            for _ in range(num_batch_dims):
                batch_dims.append(torch.randint(low=1, high=3, size=(1,)).item())
            cubic = _Cubic(batch_dims, num_channels, start=times[0], end=times[-1])
            values = cubic.evaluate(times)
            if drop:
                for values_slice in values.unbind(dim=-1):
                    num_drop = int(num_points * torch.randint(low=1, high=4, size=(1,)).item() / 10)
                    num_drop = min(num_drop, num_points - 4)
                    to_drop = torch.randperm(num_points - 2)[:num_drop] + 1  # don't drop first or last
                    values_slice[..., to_drop] = float('nan')
            coeffs = torchcubicspline.natural_cubic_spline_coeffs(times, values)
            spline = torchcubicspline.NaturalCubicSpline(coeffs)
            _test_equal(batch_dims, num_channels, cubic, spline)

# TODO: test edge cases


def _test_equal(batch_dims, num_channels, obj1, obj2):
    for dimension in (0, 1, 2):
        sizes = []
        for _ in range(dimension):
            sizes.append(torch.randint(low=1, high=4, size=(1,)).item())
        expected_size = tuple(batch_dims) + tuple(sizes) + (num_channels,)
        eval_times = torch.rand(sizes, dtype=torch.float64) * 3 - 1.5
        obj1_evaluate = obj1.evaluate(eval_times)
        obj2_evaluate = obj2.evaluate(eval_times)
        obj1_derivative = obj1.derivative(eval_times, order=1)
        obj2_derivative = obj2.derivative(eval_times, order=1)
        obj1_second_derivative = obj1.derivative(eval_times, order=2)
        obj2_second_derivative = obj2.derivative(eval_times, order=2)
        assert obj1_evaluate.shape == expected_size
        assert obj2_evaluate.shape == expected_size
        assert obj1_derivative.shape == expected_size
        assert obj2_derivative.shape == expected_size
        assert obj1_second_derivative.shape == expected_size
        assert obj2_second_derivative.shape == expected_size
        assert obj1_evaluate.allclose(obj2_evaluate)
        assert obj1_derivative.allclose(obj2_derivative)
        assert obj1_second_derivative.allclose(obj2_second_derivative, atol=1e-4, rtol=1e-3)


def test_example1():
    import torch
    from torchcubicspline import (natural_cubic_spline_coeffs,
                                  NaturalCubicSpline)

    length, channels = 7, 3
    t = torch.linspace(0, 1, length)
    x = torch.rand(length, channels)
    coeffs = natural_cubic_spline_coeffs(t, x)
    spline = NaturalCubicSpline(coeffs)
    point = torch.tensor(0.4)
    out = spline.evaluate(point)
    assert out.shape == (3,)


def test_example2():
    import torch
    from torchcubicspline import (natural_cubic_spline_coeffs,
                                  NaturalCubicSpline)

    t = torch.linspace(0, 1, 7)
    # (2, 1) are batch dimensions. 7 is the time dimension
    # (of the same length as t). 3 is the channel dimension.
    x = torch.rand(2, 1, 7, 3)
    coeffs = natural_cubic_spline_coeffs(t, x)
    # coeffs is a tuple of tensors

    # ...at this point you can save the coeffs, put them
    # through PyTorch's Datasets and DataLoaders, etc...

    spline = NaturalCubicSpline(coeffs)

    point = torch.tensor(0.4)
    # will be a tensor of shape (2, 1, 3), corresponding to
    # batch, batch, and channel dimensions
    out = spline.derivative(point)
    assert out.shape == (2, 1, 3)

    point = torch.tensor([[0.4, 0.5]])
    # will be a tensor of shape (2, 1, 1, 2, 3), corresponding to
    # batch, batch, time, time and channel dimensions
    out = spline.derivative(point)
    assert out.shape == (2, 1, 1, 2, 3)


def test_specification():
    for _ in range(10):
        for num_batch_dims in (0, 1, 2, 3):
            batch_dims = []
            for _ in range(num_batch_dims):
                batch_dims.append(torch.randint(low=1, high=3, size=(1,)).item())
            length = torch.randint(low=5, high=10, size=(1,)).item()
            channels = torch.randint(low=1, high=5, size=(1,)).item()
            t = torch.linspace(0, 1, length, dtype=torch.float64)
            x = torch.rand(*batch_dims, length, channels, dtype=torch.float64)
            coeffs = torchcubicspline.natural_cubic_spline_coeffs(t, x)
            spline = torchcubicspline.NaturalCubicSpline(coeffs)
            for i, point in enumerate(t):
                out = spline.evaluate(point)
                xi = x[..., i, :]
                assert out.allclose(xi)


def _make_spline(batch_dims, num_channels, length=12, drop=False):
    t = torch.linspace(-1, 1, length, dtype=torch.float64)
    x = torch.randn(*batch_dims, length, num_channels, dtype=torch.float64)
    if drop:
        for values_slice in x.unbind(dim=-1):
            num_drop = max(1, length // 4)
            to_drop = torch.randperm(length - 2)[:num_drop] + 1
            values_slice[..., to_drop] = float('nan')
    coeffs = torchcubicspline.natural_cubic_spline_coeffs(t, x)
    return t, torchcubicspline.NaturalCubicSpline(coeffs)


def test_integrate_matches_analytic_linear():
    # A linear path a0 + b0 u is its own natural cubic spline interpolant (its second derivative vanishes
    # everywhere), so the whole coefficient-construction + integration pipeline reproduces its analytic integral
    # to machine precision, well within the required one-part-in-a-billion accuracy.
    for _ in range(10):
        num_points = torch.randint(low=5, high=50, size=(1,)).item()
        # non-uniform knot grid, shared by every trajectory in the batch
        times = torch.sort(torch.rand(num_points, dtype=torch.float64) * 2 - 1).values
        num_channels = torch.randint(low=1, high=4, size=(1,)).item()
        num_batch_dims = torch.randint(low=0, high=3, size=(1,)).item()
        batch_dims = [torch.randint(low=1, high=3, size=(1,)).item() for _ in range(num_batch_dims)]
        a0 = torch.randn(*batch_dims, num_channels, dtype=torch.float64)
        b0 = torch.randn(*batch_dims, num_channels, dtype=torch.float64)

        # values laid out as (*batch_dims, length, channels)
        values = a0.unsqueeze(-2) + b0.unsqueeze(-2) * times.reshape((1,) * len(batch_dims) + (-1, 1))
        coeffs = torchcubicspline.natural_cubic_spline_coeffs(times, values)
        spline = torchcubicspline.NaturalCubicSpline(coeffs)

        def analytic_integral(start, end):
            start = start.reshape(tuple(batch_dims) + (1,))
            end = end.reshape(tuple(batch_dims) + (1,))
            return a0 * (end - start) + b0 * (end ** 2 - start ** 2) / 2

        # one interval per trajectory, contained in the knot range
        lo = times[0] + 0.05
        hi = times[-1] - 0.05
        starts = lo + torch.rand(tuple(batch_dims), dtype=torch.float64) * (hi - lo) * 0.5
        ends = starts + torch.rand(tuple(batch_dims), dtype=torch.float64) * (hi - lo) * 0.5
        expected = analytic_integral(starts, ends)
        actual = spline.integrate(starts, ends)
        assert actual.shape == tuple(batch_dims) + (num_channels,)
        assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-11)

        # a shared scalar interval applies the same endpoints to every trajectory
        s0 = (lo + hi) / 2 - 0.3
        e0 = (lo + hi) / 2 + 0.3
        actual_scalar = spline.integrate(s0.item(), e0.item())
        expected_scalar = analytic_integral(torch.full(tuple(batch_dims), s0, dtype=torch.float64),
                                            torch.full(tuple(batch_dims), e0, dtype=torch.float64))
        assert actual_scalar.shape == tuple(batch_dims) + (num_channels,)
        assert torch.allclose(actual_scalar, expected_scalar, atol=1e-12, rtol=1e-11)


def test_integrate_exact_for_given_coefficients():
    # Isolates the integration logic from coefficient construction: build a spline directly from known piecewise
    # cubic coefficients and check its integrals against the analytic antiderivative to machine precision.
    pieces = 6
    channels = 3
    batch = (2, 4)
    t = torch.linspace(-1.2, 2.3, pieces + 1, dtype=torch.float64)
    a = torch.randn(*batch, pieces, channels, dtype=torch.float64)
    b = torch.randn(*batch, pieces, channels, dtype=torch.float64)
    c = torch.randn(*batch, pieces, channels, dtype=torch.float64)
    d = torch.randn(*batch, pieces, channels, dtype=torch.float64)
    spline = torchcubicspline.NaturalCubicSpline((t, a, b, c, d))

    # whole intervals, one interval per trajectory
    starts = (torch.rand(batch, dtype=torch.float64) * 3.0 - 1.0)
    ends = starts + torch.rand(batch, dtype=torch.float64)

    def analytic(point):
        idx = (torch.bucketize(point, t) - 1).clamp(0, pieces - 1)
        h = point - t[idx]
        whole = torch.zeros(batch + (channels,), dtype=torch.float64)
        for j in range(pieces):
            length = t[j + 1] - t[j]
            contribution = (a[..., j, :] * length
                            + b[..., j, :] * length ** 2 / 2
                            + c[..., j, :] * length ** 3 / 3
                            + d[..., j, :] * length ** 4 / 4)
            whole = whole + torch.where((idx > j).unsqueeze(-1), contribution,
                                        torch.zeros_like(contribution))
        aj = torch.gather(a, -2, idx.unsqueeze(-1).unsqueeze(-1).expand(batch + (1, channels))).squeeze(-2)
        bj = torch.gather(b, -2, idx.unsqueeze(-1).unsqueeze(-1).expand(batch + (1, channels))).squeeze(-2)
        cj = torch.gather(c, -2, idx.unsqueeze(-1).unsqueeze(-1).expand(batch + (1, channels))).squeeze(-2)
        dj = torch.gather(d, -2, idx.unsqueeze(-1).unsqueeze(-1).expand(batch + (1, channels))).squeeze(-2)
        h = h.unsqueeze(-1)
        partial = (aj * h + bj * h ** 2 / 2 + cj * h ** 3 / 3 + dj * h ** 4 / 4)
        return whole + partial

    expected = analytic(ends) - analytic(starts)
    actual = spline.integrate(starts, ends)
    assert torch.allclose(actual, expected, atol=1e-14, rtol=1e-12)

    # intervals with endpoints exactly on knots exercise the whole-piece cumulative sum
    knot_starts = t[torch.randint(0, pieces, batch)]
    knot_ends = t[torch.randint(1, pieces + 1, batch)]
    forward = torch.where(knot_ends >= knot_starts, knot_ends, knot_starts)
    backward = torch.where(knot_ends >= knot_starts, knot_starts, knot_ends)
    actual_knots = spline.integrate(knot_starts, knot_ends)
    expected_knots = analytic(forward) - analytic(backward)
    expected_knots = torch.where((knot_ends >= knot_starts).unsqueeze(-1), expected_knots, -expected_knots)
    assert torch.allclose(actual_knots, expected_knots, atol=1e-14, rtol=1e-12)


def _quadrature_reference(spline, start, end, idx, channel):
    # Independent high-accuracy reference: integrate piecewise by splitting on the spline knots so scipy never
    # has to adapt across the derivative discontinuities at the knots.
    from scipy.integrate import quad
    knots = spline._t

    def integrand(x):
        return spline.evaluate(torch.tensor(x, dtype=torch.float64))[idx + (channel,)].item()

    breakpoints = knots[(knots > min(start, end)) & (knots < max(start, end))]
    borders = [start] + breakpoints.tolist() + [end]
    total = 0.0
    for left, right in zip(borders[:-1], borders[1:]):
        piece, _ = quad(integrand, left, right, epsabs=1e-13, epsrel=1e-13, limit=100)
        total += piece
    return total


def test_integrate_matches_quadrature():
    # On general random splines, compare against independent high-accuracy numerical integration with scipy.
    for _ in range(5):
        for drop in (False, True):
            batch_dims = (2, 3)
            num_channels = 2
            _, spline = _make_spline(batch_dims, num_channels, drop=drop)
            starts = torch.rand(batch_dims, dtype=torch.float64) * 1.4 - 0.7
            ends = starts + torch.rand(batch_dims, dtype=torch.float64)
            actual = spline.integrate(starts, ends)
            flat_index = [tuple(idx) for idx in torch.cartesian_prod(
                *[torch.arange(size) for size in batch_dims]).tolist()]
            for idx in flat_index:
                for channel in range(num_channels):
                    expected = _quadrature_reference(
                        spline, starts[idx].item(), ends[idx].item(), idx, channel)
                    assert abs(actual[idx + (channel,)].item() - expected) <= 1e-9


def test_integrate_additivity_and_sign():
    for _ in range(10):
        batch_dims = (4,)
        _, spline = _make_spline(batch_dims, 3)
        a = torch.rand(batch_dims, dtype=torch.float64) * 1.6 - 0.8
        b = a + torch.rand(batch_dims, dtype=torch.float64)
        c = b + torch.rand(batch_dims, dtype=torch.float64)

        # split adjacent exposure periods add up to the whole exposure, including when the split is on a knot
        split_on_knot = b.clone()
        split_on_knot[0] = 0.0
        whole = spline.integrate(a, c)
        parts = spline.integrate(a, split_on_knot) + spline.integrate(split_on_knot, c)
        assert torch.allclose(whole, parts, atol=1e-12, rtol=1e-10)

        # a multi-way partition still adds up
        m = (a + b) / 2
        multi_part = (spline.integrate(a, m) + spline.integrate(m, b)
                      + spline.integrate(b, c))
        assert torch.allclose(whole, multi_part, atol=1e-12, rtol=1e-10)

        # reversed interval has the opposite sign; identical endpoints give zero
        forward = spline.integrate(a, b)
        backward = spline.integrate(b, a)
        assert torch.allclose(forward, -backward, atol=1e-12, rtol=1e-10)
        assert torch.allclose(spline.integrate(a, a),
                              torch.zeros_like(forward), atol=1e-12)


def test_integrate_per_sample_no_cross_contamination():
    # Every trajectory gets its own interval; perturbing one trajectory's data must not move any other result.
    batch_dims = (3, 2)
    channels = 2
    _, spline = _make_spline(batch_dims, channels)
    starts = torch.rand(batch_dims, dtype=torch.float64) * 1.6 - 0.8
    ends = starts + torch.rand(batch_dims, dtype=torch.float64)
    result = spline.integrate(starts, ends)
    assert result.shape == batch_dims + (channels,)

    target = (1, 0)
    target_channel = 0
    # Shift every piece of one (trajectory, channel) by a constant: its whole integral must change, and nothing
    # belonging to any other trajectory or channel may move.
    perturbed_a = spline._a.clone()
    perturbed_a[target + (slice(None), target_channel)] += 1.5
    perturbed_spline = torchcubicspline.NaturalCubicSpline(
        (spline._t, perturbed_a, spline._b, spline._c, spline._d))
    perturbed_result = perturbed_spline.integrate(starts, ends)

    for idx in [tuple(x) for x in torch.cartesian_prod(
            *[torch.arange(size) for size in batch_dims]).tolist()]:
        for channel in range(channels):
            if idx == target and channel == target_channel:
                assert not torch.allclose(result[idx + (channel,)], perturbed_result[idx + (channel,)])
            else:
                assert torch.equal(result[idx + (channel,)], perturbed_result[idx + (channel,)])

    # distinct intervals really are used per trajectory: changing one endpoint moves only its own entry
    moved_ends = ends.clone()
    moved_ends[target] += 0.25
    moved_result = spline.integrate(starts, moved_ends)
    for idx in [tuple(x) for x in torch.cartesian_prod(
            *[torch.arange(size) for size in batch_dims]).tolist()]:
        if idx == target:
            assert not torch.allclose(result[idx], moved_result[idx])
        else:
            assert torch.equal(result[idx], moved_result[idx])


def test_integrate_differentiable():
    # Gradients exist and are correct with respect to the curve data (via the coefficients) and both endpoints.
    t = torch.linspace(-1, 1, 8, dtype=torch.float64)
    x = torch.randn(2, 8, 2, dtype=torch.float64, requires_grad=True)
    start = torch.tensor([-0.6, -0.2], dtype=torch.float64, requires_grad=True)
    end = torch.tensor([0.35, 0.8], dtype=torch.float64, requires_grad=True)

    def compute(x, start, end):
        coeffs = torchcubicspline.natural_cubic_spline_coeffs(t, x)
        spline = torchcubicspline.NaturalCubicSpline(coeffs)
        return spline.integrate(start, end)

    assert torch.autograd.gradcheck(compute, (x, start, end), eps=1e-7, atol=1e-6)

    # gradients actually flow back to every input
    out = compute(x, start, end)
    grad_x, grad_start, grad_end = torch.autograd.grad(out.sum(), (x, start, end))
    assert torch.isfinite(grad_x).all() and (grad_x != 0).any()
    assert torch.isfinite(grad_start).all() and (grad_start != 0).all()
    assert torch.isfinite(grad_end).all() and (grad_end != 0).all()

    # endpoint gradient of integral of f from a to b is (f(b), -f(a)) by the fundamental theorem of calculus
    spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, x.detach().requires_grad_(True)))
    s = start.detach().clone().requires_grad_(True)
    e = end.detach().clone().requires_grad_(True)
    integral = spline.integrate(s, e)
    grad_s, grad_e = torch.autograd.grad(integral.sum(), (s, e))
    # FTC: d/db integral_a^b f = f(b). Each endpoint belongs to its own trajectory, so pair trajectory i with
    # endpoint i (the batch-shaped point indexing used by `evaluate` itself cross-products the dimensions instead).
    f_at_e = torch.stack([spline.evaluate(e[i])[i].sum() for i in range(e.shape[0])])
    f_at_s = torch.stack([spline.evaluate(s[i])[i].sum() for i in range(s.shape[0])])
    assert torch.allclose(grad_e, f_at_e, atol=1e-10)
    assert torch.allclose(grad_s, -f_at_s, atol=1e-10)


def test_integrate_shapes_and_missing_values():
    # scalar spline batch dimensions
    t, spline = _make_spline((), 3)
    out = spline.integrate(torch.tensor(-0.4, dtype=torch.float64),
                           torch.tensor(0.9, dtype=torch.float64))
    assert out.shape == (3,)

    # A spline built with NaN-missing observations is the same curve, on its retained observations, as a spline
    # built directly from those observations, so its integrals must agree.
    times = torch.linspace(-1, 1, 9, dtype=torch.float64)
    values = torch.randn(9, 2, dtype=torch.float64)
    dropped = values.clone()
    dropped[[1, 3, 6], 0] = float('nan')
    dropped[[2, 5], 1] = float('nan')
    spline_dropped = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(times, dropped))
    starts = torch.tensor([-0.7, 0.1], dtype=torch.float64)
    ends = torch.tensor([-0.1, 0.8], dtype=torch.float64)
    for channel in range(2):
        keep = ~torch.isnan(dropped[:, channel])
        reference = torchcubicspline.NaturalCubicSpline(
            torchcubicspline.natural_cubic_spline_coeffs(
                times[keep], values[keep, channel:channel + 1]))
        assert torch.allclose(spline_dropped.integrate(starts, ends)[:, channel:channel + 1],
                              reference.integrate(starts, ends), atol=1e-9)


def test_integrate_outside_knot_range():
    # intervals extending beyond the knots use extension of the end pieces, matching `evaluate`
    _, spline = _make_spline((2,), 2)
    starts = torch.tensor([-1.4, -0.9], dtype=torch.float64)
    ends = torch.tensor([0.9, 1.3], dtype=torch.float64)
    actual = spline.integrate(starts, ends)
    for i in range(2):
        for channel in range(2):
            expected = _quadrature_reference(spline, starts[i].item(), ends[i].item(), (i,), channel)
            assert abs(actual[i, channel].item() - expected) <= 1e-9

