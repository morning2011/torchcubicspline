import pytest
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


def test_reference_default_unchanged():
    # Without a reference, fully-missing channels keep the legacy constant-zero curve.
    t = torch.linspace(0, 1, 7, dtype=torch.float64)
    x = torch.rand(4, 7, 3, dtype=torch.float64)
    x[0, :, 1] = float('nan')
    x[2, :, :] = float('nan')
    coeffs = torchcubicspline.natural_cubic_spline_coeffs(t, x)
    spline = torchcubicspline.NaturalCubicSpline(coeffs)
    points = torch.rand(11, dtype=torch.float64)
    assert spline.evaluate(points)[0, :, 1].abs().max().item() == 0.0
    assert spline.derivative(points)[0, :, 1].abs().max().item() == 0.0
    assert spline.derivative(points, order=2)[2].abs().max().item() == 0.0
    # Explicitly passing reference=None is identical to omitting it.
    assert all(torch.equal(a, b) for a, b in zip(coeffs,
                                                  torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=None)))


def test_reference_replaces_fully_missing_channels():
    for _ in range(10):
        for num_batch_dims in (0, 1, 2):
            batch_dims = []
            for _ in range(num_batch_dims):
                batch_dims.append(torch.randint(low=1, high=4, size=(1,)).item())
            length = torch.randint(low=5, high=12, size=(1,)).item()
            channels = torch.randint(low=1, high=4, size=(1,)).item()
            t = torch.linspace(0, 1, length, dtype=torch.float64)
            x = torch.rand(*batch_dims, length, channels, dtype=torch.float64)
            # Knock out whole channels on a random subset of the batch elements.
            fully_missing = torch.rand(*batch_dims, channels) < 0.4
            if not fully_missing.any():
                fully_missing.reshape(-1)[0] = True
            x[fully_missing.unsqueeze(-2).expand_as(x)] = float('nan')
            # Also partially drop observations in some remaining channels.
            for channel_slice in x.unbind(dim=-1):
                if torch.isfinite(channel_slice).any():
                    num_drop = torch.randint(low=1, high=max(2, length // 3), size=(1,)).item()
                    to_drop = torch.randperm(length - 2)[:num_drop] + 1
                    channel_slice[..., to_drop] = float('nan')
            reference = torch.randn(length, channels, dtype=torch.float64)
            reference_spline = torchcubicspline.NaturalCubicSpline(
                torchcubicspline.natural_cubic_spline_coeffs(t, reference))

            spline = torchcubicspline.NaturalCubicSpline(
                torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=reference))
            points = torch.rand(13, dtype=torch.float64) * 1.4 - 0.2
            evaluate = spline.evaluate(points)
            derivative = spline.derivative(points)
            second_derivative = spline.derivative(points, order=2)
            ref_evaluate = reference_spline.evaluate(points)
            ref_derivative = reference_spline.derivative(points)
            ref_second_derivative = reference_spline.derivative(points, order=2)
            # Every fully-missing channel exactly follows the reference: values and both derivatives.
            for batch_index in fully_missing.nonzero():
                batch_index = tuple(batch_index.tolist())
                channel = batch_index[-1]
                loc = batch_index[:-1]
                assert torch.allclose(evaluate[loc][:, channel], ref_evaluate[:, channel], atol=1e-9, rtol=0)
                assert torch.allclose(derivative[loc][:, channel], ref_derivative[:, channel], atol=1e-9, rtol=0)
                assert torch.allclose(second_derivative[loc][:, channel],
                                      ref_second_derivative[:, channel], atol=1e-9, rtol=0)
            # Observed channels are exactly what they would have been without a reference.
            legacy = torchcubicspline.NaturalCubicSpline(
                torchcubicspline.natural_cubic_spline_coeffs(t, x))
            observed = ~fully_missing
            legacy_evaluate = legacy.evaluate(points)
            mask = observed.unsqueeze(-2).expand_as(legacy_evaluate)
            assert torch.where(mask, (evaluate - legacy_evaluate).abs(),
                               torch.zeros_like(evaluate)).max().item() <= 1e-9


def test_reference_gradients():
    torch.manual_seed(0)
    length, channels = 6, 3
    t = torch.linspace(0, 1, length, dtype=torch.float64)
    x = torch.rand(5, length, channels, dtype=torch.float64)
    # Every trajectory has at least one fully-missing channel, so every (sub-)batch's loss depends on reference.
    x[0, :, 2] = float('nan')
    x[1, :, 0] = float('nan')
    x[2, :, 1] = float('nan')
    x[3, :, 0] = float('nan')
    x[3, :, 2] = float('nan')
    x[4, :, 1] = float('nan')
    points = torch.rand(4, dtype=torch.float64)

    def loss_on(spline):
        return spline.evaluate(points).pow(2).sum() + spline.derivative(points).pow(2).sum()

    # Gradient through the whole batch at once.
    # The reference is fully observed (its own all-NaN channels would be zero curves with no gradient path).
    reference = torch.randn(length, channels, dtype=torch.float64).abs() + 1.0
    reference.requires_grad_(True)
    spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=reference))
    loss_on(spline).backward()
    full_grad = reference.grad.detach().clone()

    # The reference only receives contributions from fully-missing channels;
    # compare against a reference-only spline evaluated on precisely those channels.
    # Channel 0 is used twice (trajectories 1 and 3), channel 1 twice (2 and 4), channel 2 twice (0 and 3).
    reference_check = reference.detach().clone().requires_grad_(True)
    check_spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, reference_check))
    check_evaluate = check_spline.evaluate(points)
    check_derivative = check_spline.derivative(points)
    check_loss = (2 * check_evaluate.pow(2).sum()
                  + 2 * check_derivative.pow(2).sum())
    check_loss.backward()
    assert torch.allclose(full_grad, reference_check.grad, atol=1e-9, rtol=0)

    # Accumulating the gradient over sub-batches and a permutation gives the same result.
    split_grad = torch.zeros_like(full_grad)
    for index in ((0, 1), (2, 3), (4,)):
        part = reference.detach().clone().requires_grad_(True)
        part_spline = torchcubicspline.NaturalCubicSpline(
            torchcubicspline.natural_cubic_spline_coeffs(t, x[list(index)], reference=part))
        loss_on(part_spline).backward()
        split_grad += part.grad
    assert torch.allclose(full_grad, split_grad, atol=1e-9, rtol=0)

    permutation = torch.randperm(5)
    perm_reference = reference.detach().clone().requires_grad_(True)
    perm_spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, x[permutation], reference=perm_reference))
    loss_on(perm_spline).backward()
    assert torch.allclose(full_grad, perm_reference.grad, atol=1e-9, rtol=0)

    # The missing entries of x must not pick up any gradient; the observed entries still do.
    x_learn = x.clone().requires_grad_(True)
    reference_learn = reference.detach().clone().requires_grad_(True)
    learn_spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, x_learn, reference=reference_learn))
    learn_spline.evaluate(points).sum().backward()
    assert x_learn.grad[torch.isnan(x)].abs().max().item() == 0.0
    assert x_learn.grad[torch.isfinite(x)].abs().sum() > 0.0
    assert reference_learn.grad.abs().sum() > 0.0


def test_all_nan_trajectory_is_learnable_with_reference():
    # Previously this raised "element 0 of tensors does not require grad" on backward.
    t = torch.linspace(0, 1, 5, dtype=torch.float64)
    x = torch.full((5, 2), float('nan'), dtype=torch.float64)
    reference = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
    spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=reference))
    loss = spline.evaluate(torch.tensor(0.3, dtype=torch.float64)).pow(2).sum()
    assert loss.requires_grad
    loss.backward()
    assert reference.grad is not None
    assert torch.isfinite(reference.grad).all()
    optimiser = torch.optim.SGD([reference], lr=0.1)
    before = reference.detach().clone()
    optimiser.step()
    assert not torch.equal(before, reference.detach())


def test_reference_shapes_and_validation():
    t = torch.linspace(0, 1, 7, dtype=torch.float64)
    x = torch.rand(4, 7, 3, dtype=torch.float64)
    x[0, :, 1] = float('nan')

    # A full per-trajectory reference is supported, not just a shared (length, channels) one.
    reference = torch.randn(4, 7, 3, dtype=torch.float64)
    spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=reference))
    reference_spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, reference[0]))
    point = torch.tensor(0.4, dtype=torch.float64)
    assert torch.allclose(spline.evaluate(point)[0, 1],
                          reference_spline.evaluate(point)[1], atol=1e-9, rtol=0)

    # References may themselves contain NaNs, as long as their spline is definable.
    nan_reference = reference.clone()
    nan_reference[2, 1] = float('nan')
    nan_spline = torchcubicspline.NaturalCubicSpline(
        torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=nan_reference))
    assert torch.isfinite(nan_spline.evaluate(point)).all()

    # A reference on a different time grid or with an incompatible shape is rejected.
    other_t = torch.linspace(0, 1, 6, dtype=torch.float64)
    with pytest.raises(ValueError):
        torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=torch.rand(6, 3, dtype=torch.float64))
    with pytest.raises(ValueError):
        torchcubicspline.natural_cubic_spline_coeffs(other_t, x,
                                                     reference=torch.rand(7, 3, dtype=torch.float64))
    with pytest.raises(ValueError):
        torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=torch.rand(7, 4, dtype=torch.float64))
    with pytest.raises(ValueError):
        torchcubicspline.natural_cubic_spline_coeffs(t, x, reference=torch.rand(5, 7, 3, dtype=torch.float64))
    with pytest.raises(ValueError):
        torchcubicspline.natural_cubic_spline_coeffs(t, x,
                                                     reference=torch.ones(7, 3, dtype=torch.int64))
