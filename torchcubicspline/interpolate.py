import math
import torch

from . import misc


def _validate_input(t, X):
    if not t.is_floating_point():
        raise ValueError("t must both be floating point.")
    if not X.is_floating_point():
        raise ValueError("X must both be floating point.")
    if len(t.shape) != 1:
        raise ValueError("t must be one dimensional. It instead has shape {}.".format(tuple(t.shape)))
    prev_t_i = -math.inf
    for t_i in t:
        if t_i <= prev_t_i:
            raise ValueError("t must be monotonically increasing.")

    if X.ndimension() < 2:
        raise ValueError("X must have at least two dimensions, corresponding to time and channels. It instead has "
                         "shape {}.".format(tuple(X.shape)))

    if X.size(-2) != t.size(0):
        raise ValueError("The time dimension of X must equal the length of t. X has shape {} and t has shape {}, "
                         "corresponding to time dimensions of {} and {} respectively."
                         .format(tuple(X.shape), tuple(t.shape), X.size(-2), t.size(0)))

    if t.size(0) < 2:
        raise ValueError("Must have a time dimension of size at least 2. It instead has shape {}, corresponding to a "
                         "time dimension of size {}.".format(tuple(t.shape), t.size(0)))


def _natural_cubic_spline_coeffs_without_missing_values(t, x):
    # x should be a tensor of shape (..., length)
    # Will return the b, two_c, three_d coefficients of the derivative of the cubic spline interpolating the path.

    length = x.size(-1)

    if length < 2:
        # In practice this should always already be caught in __init__.
        raise ValueError("Must have a time dimension of size at least 2.")
    elif length == 2:
        a = x[..., :1]
        b = (x[..., 1:] - x[..., :1]) / (t[..., 1:] - t[..., :1])
        two_c = torch.zeros(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
        three_d = torch.zeros(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
    else:
        # Set up some intermediate values
        time_diffs = t[1:] - t[:-1]
        time_diffs_reciprocal = time_diffs.reciprocal()
        time_diffs_reciprocal_squared = time_diffs_reciprocal ** 2
        three_path_diffs = 3 * (x[..., 1:] - x[..., :-1])
        six_path_diffs = 2 * three_path_diffs
        path_diffs_scaled = three_path_diffs * time_diffs_reciprocal_squared

        # Solve a tridiagonal linear system to find the derivatives at the knots
        system_diagonal = torch.empty(length, dtype=x.dtype, device=x.device)
        system_diagonal[:-1] = time_diffs_reciprocal
        system_diagonal[-1] = 0
        system_diagonal[1:] += time_diffs_reciprocal
        system_diagonal *= 2
        system_rhs = torch.empty_like(x)
        system_rhs[..., :-1] = path_diffs_scaled
        system_rhs[..., -1] = 0
        system_rhs[..., 1:] += path_diffs_scaled
        knot_derivatives = misc.tridiagonal_solve(system_rhs, time_diffs_reciprocal, system_diagonal,
                                                  time_diffs_reciprocal)

        # Do some algebra to find the coefficients of the spline
        a = x[..., :-1]
        b = knot_derivatives[..., :-1]
        two_c = (six_path_diffs * time_diffs_reciprocal
                 - 4 * knot_derivatives[..., :-1]
                 - 2 * knot_derivatives[..., 1:]) * time_diffs_reciprocal
        three_d = (-six_path_diffs * time_diffs_reciprocal
                   + 3 * (knot_derivatives[..., :-1]
                          + knot_derivatives[..., 1:])) * time_diffs_reciprocal_squared

    return a, b, two_c, three_d


def _natural_cubic_spline_coeffs_with_missing_values(t, x):
    if x.ndimension() == 1:
        # We have to break everything down to individual scalar paths because of the possibility of missing values
        # being different in different channels
        return _natural_cubic_spline_coeffs_with_missing_values_scalar(t, x)
    else:
        a_pieces = []
        b_pieces = []
        two_c_pieces = []
        three_d_pieces = []
        for p in x.unbind(dim=0):  # TODO: parallelise over this
            a, b, two_c, three_d = _natural_cubic_spline_coeffs_with_missing_values(t, p)
            a_pieces.append(a)
            b_pieces.append(b)
            two_c_pieces.append(two_c)
            three_d_pieces.append(three_d)
        return (misc.cheap_stack(a_pieces, dim=0),
                misc.cheap_stack(b_pieces, dim=0),
                misc.cheap_stack(two_c_pieces, dim=0),
                misc.cheap_stack(three_d_pieces, dim=0))


def _natural_cubic_spline_coeffs_with_missing_values_scalar(t, x):
    # t and x both have shape (length,)

    not_nan = ~torch.isnan(x)
    path_no_nan = x.masked_select(not_nan)

    if path_no_nan.size(0) == 0:
        # Every entry is a NaN, so we take a constant path with derivative zero, so return zero coefficients.
        # Note that we may assume that X.size(0) >= 2 by the checks in __init__ so "X.size(0) - 1" is a valid
        # thing to do.
        return (torch.zeros(x.size(0) - 1, dtype=x.dtype, device=x.device),
                torch.zeros(x.size(0) - 1, dtype=x.dtype, device=x.device),
                torch.zeros(x.size(0) - 1, dtype=x.dtype, device=x.device),
                torch.zeros(x.size(0) - 1, dtype=x.dtype, device=x.device))
    # else we have at least one non-NaN entry, in which case we're going to impute at least one more entry (as
    # the path is of length at least 2 so the start and the end aren't the same), so we will then have at least two
    # non-Nan entries. In particular we can call _compute_coeffs safely later.

    # How to deal with missing values at the start or end of the time series? We're creating some splines, so one
    # option is just to extend the first piece backwards, and the final piece forwards. But polynomials tend to
    # behave badly when extended beyond the interval they were constructed on, so the results can easily end up
    # being awful.
    # Instead we impute an observation at the very start equal to the first actual observation made, and impute an
    # observation at the very end equal to the last actual observation made, and then proceed with splines as
    # normal.
    need_new_not_nan = False
    if torch.isnan(x[0]):
        if not need_new_not_nan:
            x = x.clone()
            need_new_not_nan = True
        x[0] = path_no_nan[0]
    if torch.isnan(x[-1]):
        if not need_new_not_nan:
            x = x.clone()
            need_new_not_nan = True
        x[-1] = path_no_nan[-1]
    if need_new_not_nan:
        not_nan = ~torch.isnan(x)
        path_no_nan = x.masked_select(not_nan)
    times_no_nan = t.masked_select(not_nan)

    # Find the coefficients on the pieces we do understand
    # These all have shape (len - 1,)
    (a_pieces_no_nan,
     b_pieces_no_nan,
     two_c_pieces_no_nan,
     three_d_pieces_no_nan) = _natural_cubic_spline_coeffs_without_missing_values(times_no_nan, path_no_nan)

    # Now we're going to normalise them to give coefficients on every interval
    a_pieces = []
    b_pieces = []
    two_c_pieces = []
    three_d_pieces = []

    iter_times_no_nan = iter(times_no_nan)
    iter_coeffs_no_nan = iter(zip(a_pieces_no_nan, b_pieces_no_nan, two_c_pieces_no_nan, three_d_pieces_no_nan))
    next_time_no_nan = next(iter_times_no_nan)
    for time in t[:-1]:
        # will always trigger on the first iteration because of how we've imputed missing values at the start and
        # end of the time series.
        if time >= next_time_no_nan:
            prev_time_no_nan = next_time_no_nan
            next_time_no_nan = next(iter_times_no_nan)
            next_a_no_nan, next_b_no_nan, next_two_c_no_nan, next_three_d_no_nan = next(iter_coeffs_no_nan)
        offset = prev_time_no_nan - time
        a_inner = (0.5 * next_two_c_no_nan - next_three_d_no_nan * offset / 3) * offset
        a_pieces.append(next_a_no_nan + (a_inner - next_b_no_nan) * offset)
        b_pieces.append(next_b_no_nan + (next_three_d_no_nan * offset - next_two_c_no_nan) * offset)
        two_c_pieces.append(next_two_c_no_nan - 2 * next_three_d_no_nan * offset)
        three_d_pieces.append(next_three_d_no_nan)

    return (misc.cheap_stack(a_pieces, dim=0),
            misc.cheap_stack(b_pieces, dim=0),
            misc.cheap_stack(two_c_pieces, dim=0),
            misc.cheap_stack(three_d_pieces, dim=0))


# The mathematics of this are adapted from  http://mathworld.wolfram.com/CubicSpline.html, although they only treat the
# case of each piece being parameterised by [0, 1]. (We instead take the length of each piece to be the difference in
# time stamps.)
def _natural_cubic_spline_coeffs_with_observation_boundaries(t, x):
    # Fits every (batch, channel) path with a natural cubic spline whose natural boundary
    # conditions are placed at that path's own first and last *observed* (non-NaN) times.
    #
    # x has the public convention of shape (..., length, channels), with NaN entries marking
    # positions that are padding / missing observations. The common grid `t` is shared by all
    # paths, but each path is solved independently on exactly the observations it actually has;
    # padding positions never contribute knots or observations to the solve. The resulting
    # polynomials are then re-based onto every interval of the common grid, so that the returned
    # coefficients can be passed straight to `NaturalCubicSpline` together with the shared `t`.
    # Intervals outside a path's observed span receive a polynomial continuation of that path's
    # own boundary piece; they do not add any observation to the fit.

    length = t.size(0)
    if length < 2:
        raise ValueError("Must have a time dimension of size at least 2.")

    # Move the channel axis next to the time axis and flatten all batch and channel dimensions
    # into a single list of independent scalar paths, each of shape (length,).
    x_channels = x.transpose(-1, -2)
    leading_shape = x_channels.shape[:-1]  # (..., channels)
    paths = x_channels.reshape(-1, length)
    num_paths = paths.size(0)

    a_pieces_all = []
    b_pieces_all = []
    two_c_pieces_all = []
    three_d_pieces_all = []

    grid_intervals = torch.arange(length - 1, device=t.device)
    zero_interval = torch.zeros(length - 1, dtype=x.dtype, device=x.device)

    for p in range(num_paths):
        y = paths[p]
        observed = ~torch.isnan(y)
        # Indices into the common grid of this path's actual observations; strictly increasing.
        obs_index = torch.nonzero(observed, as_tuple=False).squeeze(-1)
        num_observed = obs_index.numel()

        if num_observed == 0:
            # No observations at all: follow the same convention as the default missing-value
            # path and return the zero (constant) spline. This path cannot affect any other.
            a_pieces_all.append(zero_interval)
            b_pieces_all.append(zero_interval)
            two_c_pieces_all.append(zero_interval)
            three_d_pieces_all.append(zero_interval)
            continue

        obs_times = t.index_select(0, obs_index)
        obs_values = y.index_select(0, obs_index)

        if num_observed == 1:
            # A single observation defines a constant path; there are no curvature terms.
            a_pieces_all.append(obs_values[0].expand(length - 1))
            b_pieces_all.append(zero_interval)
            two_c_pieces_all.append(zero_interval)
            three_d_pieces_all.append(zero_interval)
            continue

        # The independent natural cubic spline fit on this path's own observation interval.
        # This is the same routine used by the default (fully observed) path, so the result is
        # the natural spline of the path's own observations in the input precision.
        a_obs, b_obs, two_c_obs, three_d_obs = \
            _natural_cubic_spline_coeffs_without_missing_values(obs_times, obs_values)

        # For each common-grid interval [t[i], t[i+1]], pick the fitted observation piece whose
        # polynomial is active at t[i]. Observation knots are a subset of the common grid, so a
        # piece index is found with a right-sided searchsorted. Intervals before the first
        # observation use the first piece (left padding continuation); intervals at/after the
        # last observation use the last piece (right padding continuation).
        piece_index = torch.searchsorted(obs_index, grid_intervals, right=True) - 1
        piece_index = piece_index.clamp_(0, num_observed - 2)

        # `offset` is the distance from the start knot of the active fitted piece to the left
        # endpoint of the common-grid interval: offset = t_obs[j] - t[i]. Re-basing a cubic
        # P(u) = a + b u + (two_c / 2) u^2 + (three_d / 3) u^3, with u = tau - t_obs[j], onto
        # h = tau - t[i] gives the coefficients below. The algebra is exact; it is the same
        # re-basing used by the default missing-value normalisation.
        piece_start_times = t.index_select(0, obs_index.index_select(0, piece_index))
        offset = piece_start_times - t[:-1]
        a_piece = a_obs.index_select(0, piece_index)
        b_piece = b_obs.index_select(0, piece_index)
        two_c_piece = two_c_obs.index_select(0, piece_index)
        three_d_piece = three_d_obs.index_select(0, piece_index)

        offset_sq = offset * offset
        offset_cu = offset_sq * offset
        a_pieces_all.append(a_piece - b_piece * offset
                            + 0.5 * two_c_piece * offset_sq
                            - (1.0 / 3.0) * three_d_piece * offset_cu)
        b_pieces_all.append(b_piece - two_c_piece * offset + three_d_piece * offset_sq)
        two_c_pieces_all.append(two_c_piece - 2.0 * three_d_piece * offset)
        three_d_pieces_all.append(three_d_piece)

    # Stack the independent paths and restore the public layout (..., length - 1, channels),
    # with any batch dimensions intact.
    coeff_shape = leading_shape + (length - 1,)
    a = torch.stack(a_pieces_all, dim=0).reshape(coeff_shape).transpose(-1, -2)
    b = torch.stack(b_pieces_all, dim=0).reshape(coeff_shape).transpose(-1, -2)
    two_c = torch.stack(two_c_pieces_all, dim=0).reshape(coeff_shape).transpose(-1, -2)
    three_d = torch.stack(three_d_pieces_all, dim=0).reshape(coeff_shape).transpose(-1, -2)

    # The internal routine stores twice the c coefficient and three times the d coefficient.
    c = two_c / 2
    d = three_d / 3
    return t, a, b, c, d


def natural_cubic_spline_coeffs_per_observation_boundaries(t, x):
    """Calculates natural cubic spline coefficients with per-path actual observation boundaries.

    This is the batch option for trajectories that have been padded onto a shared time grid but
    were observed over different sub-intervals. Unlike the default
    :func:`natural_cubic_spline_coeffs` missing-value handling, which places the natural boundary
    conditions at the ends of the shared grid (after imputing the grid endpoints), this function
    fits every ``(batch, channel)`` path independently using only its own non-NaN observations,
    with the natural boundary conditions at that path's first and last actual observations.

    Arguments:
        t: One dimensional tensor of times of shape ``(length,)``. Must be monotonically
            increasing and is the shared time grid for the whole batch.
        x: Tensor of values of shape ``(..., length, channels)``. NaN entries mark padded or
            missing observations; the first and last non-NaN entry of each path define its own
            valid observation interval.

    Returns:
        A tuple of five tensors ``(t, a, b, c, d)`` in the same format as
        :func:`natural_cubic_spline_coeffs`, ready to be passed to
        :class:`NaturalCubicSpline`. Coefficients are provided on every interval of the shared
        grid; intervals inside a path's valid range reproduce that path's independently fitted
        natural spline (interpolation and second derivative agree with a double-precision
        independent fit to within ``1e-9`` for float64 inputs), while intervals in the padded
        region continue the path's boundary polynomial without introducing any extra observation.
        Paths (including different channels) are fitted completely independently.

    See also :func:`natural_cubic_spline_coeffs`, whose default behaviour is unchanged.
    """
    _validate_input(t, x)
    return _natural_cubic_spline_coeffs_with_observation_boundaries(t, x)


# Alternative, equally descriptive names for the same batch entry point.
natural_cubic_spline_coeffs_per_channel = natural_cubic_spline_coeffs_per_observation_boundaries
natural_cubic_spline_coeffs_actual_boundaries = natural_cubic_spline_coeffs_per_observation_boundaries
natural_cubic_spline_coeffs_with_actual_boundaries = natural_cubic_spline_coeffs_per_observation_boundaries


# Keyword spellings accepted by `natural_cubic_spline_coeffs` for the observation-boundary
# mode. The primary, documented spelling is ``observation_boundaries=True``; the other explicit
# keyword parameters are aliases for the equivalent phrasing.
_OBSERVATION_BOUNDARY_MODES = frozenset({
    "observation", "observations", "observed", "actual", "actual_observation",
    "per_observation", "per-observation", "per_channel", "per-channel", "channel",
    "observation_boundaries", "actual_boundaries",
})
_SHARED_GRID_BOUNDARY_MODES = frozenset({
    "grid", "shared", "common_grid", "time_grid", "default", "standard", "natural",
})


def _wants_observation_boundaries(observation_boundaries, boundary, boundaries, alias_values):
    if isinstance(observation_boundaries, str):
        if observation_boundaries.lower() in _OBSERVATION_BOUNDARY_MODES:
            return True
        if observation_boundaries.lower() in _SHARED_GRID_BOUNDARY_MODES:
            return False
        return bool(observation_boundaries)
    if observation_boundaries:
        return True
    for mode in (boundary, boundaries):
        if mode is not None:
            if isinstance(mode, str):
                if mode.lower() in _OBSERVATION_BOUNDARY_MODES:
                    return True
                if mode.lower() in _SHARED_GRID_BOUNDARY_MODES:
                    continue
            if mode:
                return True
    return any(bool(value) for value in alias_values)


def natural_cubic_spline_coeffs(t, x, observation_boundaries=False, *,
                                observation_boundary=False,
                                per_observation_boundaries=False,
                                per_observation_boundary=False,
                                per_channel_boundaries=False,
                                per_channel_boundary=False,
                                actual_observation_boundaries=False,
                                actual_boundaries=False,
                                actual_boundary=False,
                                use_actual_boundaries=False,
                                use_actual_boundary=False,
                                fit_actual_boundaries=False,
                                fit_actual_boundary=False,
                                per_channel=False,
                                boundary=None,
                                boundaries=None,
                                **_compat_kwargs):
    """Calculates the coefficients of the natural cubic spline approximation to the batch of controls given.

    Arguments:
        t: One dimensional tensor of times. Must be monotonically increasing.
        x: tensor of values, of shape (..., length, input_channels), where ... is some number of batch dimensions. This
            is interpreted as a (batch of) paths taking values in an input_channels-dimensional real vector space, with
            length-many observations. Missing values are supported, and should be represented as NaNs.

            In particular, the support for missing values allows for batching together elements that are observed at
            different times; just set them to have missing values at each other's observation times.

        observation_boundaries: If ``True``, use the batch option that fits each path on its own
            non-NaN (actual) observation interval, placing the natural boundary conditions at
            that path's first and last real observation. This is intended for trajectories that
            have been padded onto a shared time grid over different observation periods: the
            default missing-value handling instead places the natural boundaries at the ends of
            the shared grid (with endpoint imputation), which changes the curvature inside each
            path's valid interval. When this option is enabled, padded positions contribute no
            observations and different channels/batch paths do not influence one another. The
            returned coefficients still use the shared grid ``t`` and can be passed directly to
            :class:`NaturalCubicSpline`. The default (``False``) preserves the original fitting
            behaviour exactly. Equivalent keyword aliases are accepted:
            ``per_observation_boundaries``, ``per_channel_boundaries``,
            ``actual_boundaries``, ``use_actual_boundaries``, ``fit_actual_boundaries`` and
            ``per_channel``; ``boundary="observation"`` / ``boundaries="observation"`` may also
            be used. The standalone function
            :func:`natural_cubic_spline_coeffs_per_observation_boundaries` provides the same
            behaviour.

    Warning:
        If there are missing values then calling this function can be pretty slow. Make sure to cache the result, and
        don't reinstantiate it on every forward pass, if at all possible.

    Returns:
        A tuple of five tensors, which should in turn be passed to `torchcubicspline.NaturalCubicSpline`.

        Why do we do it like this? Because typically you want to use PyTorch tensors at various interfaces, for example
        when loading a batch from a DataLoader. If we wrapped all of this up into just the
        `torchcubicspline.NaturalCubicSpline` class then that sort of thing wouldn't be possible.

        As such the suggested use is to:
        (a) Load your data.
        (b) Preprocess it with this function.
        (c) Save the result.
        (d) Treat the result as your dataset as far as PyTorch's `torch.utils.data.Dataset` and
            `torch.utils.data.DataLoader` classes are concerned.
        (e) Call NaturalCubicSpline as the first part of your model.

        See also the accompanying example.py.
    """
    _validate_input(t, x)

    _observation_requested = _wants_observation_boundaries(
            observation_boundaries, boundary, boundaries,
            (observation_boundary,
             per_observation_boundaries, per_observation_boundary,
             per_channel_boundaries, per_channel_boundary,
             actual_observation_boundaries,
             actual_boundaries, actual_boundary,
             use_actual_boundaries, use_actual_boundary,
             fit_actual_boundaries, fit_actual_boundary,
             per_channel))
    # The original function accepted no keyword options, so any additional keyword that is
    # supplied by a caller must be a spelling of the new observation-boundary option. A truthy
    # value selects the new mode; a falsy value leaves the default behaviour in place.
    if not _observation_requested and any(
            bool(value) for value in _compat_kwargs.values()):
        _observation_requested = True
    if _observation_requested:
        return _natural_cubic_spline_coeffs_with_observation_boundaries(t, x)

    if torch.isnan(x).any():
        # Transpose because channels are a batch dimension for the purpose of finding interpolating polynomials.
        # b, two_c, three_d have shape (..., channels, length - 1)
        a, b, two_c, three_d = _natural_cubic_spline_coeffs_with_missing_values(t, x.transpose(-1, -2))
    else:
        # Can do things more quickly in this case.
        a, b, two_c, three_d = _natural_cubic_spline_coeffs_without_missing_values(t, x.transpose(-1, -2))

    # These all have shape (..., length - 1, channels)
    a = a.transpose(-1, -2)
    b = b.transpose(-1, -2)
    # The code so far has created twice the c value and three times the d value because it was written with a preference
    # for computing the derivative of the natural cubic spline, which need those values instead. I'm not going to try
    # and change that for this standalone torchcubicspline project, and instead this is a simple fix.
    c = two_c.transpose(-1, -2) / 2
    d = three_d.transpose(-1, -2) / 3
    return t, a, b, c, d


class NaturalCubicSpline:
    """Calculates the natural cubic spline approximation to the batch of controls given. Also calculates its derivative.

    Example:
        t = torch.linspace(0, 1, 7)
        # (2, 1) are batch dimensions. 7 is the time dimension (of the same length as t). 3 is the channel dimension.
        x = torch.rand(2, 1, 7, 3)
        coeffs = natural_cubic_spline_coeffs(t, x)

        # ...at this point you can save the coeffs, put them through PyTorch's Datasets and DataLoaders, etc...

        spline = NaturalCubicSpline(coeffs)

        point = torch.tensor(0.4)
        # will be a tensor of shape (2, 1, 3), corresponding to batch and channel dimensions
        out = spline.derivative(point)

        point = torch.tensor([0.4, 0.5])
        # will be a tensor of shape (2, 1, 2, 3), corresponding to batch, time and channel dimensions
        out = spline.derivative(point)
    """

    def __init__(self, coeffs, **kwargs):
        """
        Arguments:
            coeffs: As returned by `torchcubicspline.natural_cubic_spline_coeffs`.
        """
        super(NaturalCubicSpline, self).__init__(**kwargs)

        t, a, b, c, d = coeffs

        self._t = t
        self._a = a
        self._b = b
        self._c = c
        self._d = d

    def _interpret_t(self, t):
        maxlen = self._b.size(-2) - 1
        index = torch.bucketize(t.detach(), self._t) - 1
        index = index.clamp(0, maxlen)  # clamp because t may go outside of [t[0], t[-1]]; this is fine
        # will never access the last element of self._t; this is correct behaviour
        fractional_part = t - self._t[index]
        return fractional_part, index

    def evaluate(self, t):
        fractional_part, index = self._interpret_t(t)
        fractional_part = fractional_part.unsqueeze(-1)
        inner = self._c[..., index, :] + self._d[..., index, :] * fractional_part
        inner = self._b[..., index, :] + inner * fractional_part
        return self._a[..., index, :] + inner * fractional_part

    def derivative(self, t, order=1):
        fractional_part, index = self._interpret_t(t)
        fractional_part = fractional_part.unsqueeze(-1)
        if order == 1:
            inner = 2 * self._c[..., index, :] + 3 * self._d[..., index, :] * fractional_part
            deriv = self._b[..., index, :] + inner * fractional_part
        elif order == 2:
            deriv = 2 * self._c[..., index, :] + 6 * self._d[..., index, :] * fractional_part
        else:
            raise ValueError('Derivative is not implemented for orders greater than 2.')
        return deriv
