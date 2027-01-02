"""
Uncertainty propagation for time-averaged statistics.

The reference values here are not asserted from the formulas themselves -- they
are measured, by generating many noise realisations over a fixed true signal and
observing how much the estimators actually scatter. That is what the propagated
uncertainty is supposed to predict.
"""

import numpy as np
import pytest

from postprocess.velocity import _Accumulator, integral_timescale


def _measure_scatter(n_samples, sigma_noise, n_trials=600, seed=0):
    """Empirical scatter of the estimators, over noise only."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(15.0, 1.0, n_samples)
    means, variances = [], []
    for _ in range(n_trials):
        u = truth + rng.normal(0.0, sigma_noise, n_samples)
        means.append(u.mean())
        variances.append(u.var())
    return truth, np.std(means), np.std(variances), np.mean(variances)


def _propagate(truth, sigma_noise, seed=1):
    """Run one realisation through the production accumulator."""
    rng = np.random.default_rng(seed)
    n = len(truth)
    err = rng.normal(0.0, sigma_noise, n)
    u = (truth + err).reshape(n, 1)
    v = np.zeros_like(u)
    var = np.full_like(u, sigma_noise ** 2)
    acc = _Accumulator((1,))
    acc.add(u, v, var, var, err.reshape(n, 1), np.zeros_like(u), np.ones_like(u))
    return acc.reduce()


def test_reynolds_stress_uncertainty_matches_measured_scatter():
    """sigma(<u'u'>) must predict how much <u'u'> actually moves under noise."""
    for n in (200, 2000):
        truth, _, scatter_uu, _ = _measure_scatter(n, 0.30)
        out = _propagate(truth, 0.30)
        assert out['uu_uncert'][0] == pytest.approx(scatter_uu, rel=0.25)


def test_reynolds_stress_uncertainty_shrinks_as_one_over_sqrt_n():
    small = _propagate(_measure_scatter(200, 0.30)[0], 0.30)['uu_uncert'][0]
    large = _propagate(_measure_scatter(2000, 0.30)[0], 0.30)['uu_uncert'][0]
    assert small / large == pytest.approx(np.sqrt(10.0), rel=0.35)


def test_noise_inflates_the_measured_variance_by_sigma_squared():
    """E[<u'u'>_measured] = <u'u'>_true + sigma^2, so the correction removes it."""
    truth, _, _, mean_measured = _measure_scatter(4000, 0.40)
    assert mean_measured == pytest.approx(truth.var() + 0.40 ** 2, abs=0.03)

    out = _propagate(truth, 0.40)
    raw_error = abs(out['uu'][0] - truth.var())
    corrected_error = abs(out['uu_noise_corrected'][0] - truth.var())
    assert corrected_error < raw_error


def test_bias_survives_averaging_and_random_error_does_not():
    n = 4000
    rng = np.random.default_rng(3)
    truth = rng.normal(15.0, 1.0, n).reshape(n, 1)
    ones = np.ones_like(truth)

    biased = _Accumulator((1,))
    biased.add(truth, np.zeros_like(truth), np.zeros_like(truth), np.zeros_like(truth),
               np.full_like(truth, 0.5), np.zeros_like(truth), ones)
    out_biased = biased.reduce()

    noisy = _Accumulator((1,))
    noise = rng.normal(0.0, 0.5, (n, 1))
    noisy.add(truth, np.zeros_like(truth), np.zeros_like(truth), np.zeros_like(truth),
              noise, np.zeros_like(truth), ones)
    out_noisy = noisy.reduce()

    assert out_biased['mean_u_bias'][0] == pytest.approx(0.5, abs=0.01)
    assert out_biased['mean_u_uncert'][0] == pytest.approx(0.5, abs=0.02)
    assert abs(out_noisy['mean_u_bias'][0]) < 0.05
    assert out_noisy['mean_u_uncert'][0] < 0.1


def test_mean_uncertainty_decreases_with_more_samples():
    """Random error averages down; the previous implementation kept it constant."""
    short = _propagate(_measure_scatter(200, 0.3)[0], 0.3)['mean_u_uncert'][0]
    long = _propagate(_measure_scatter(5000, 0.3)[0], 0.3)['mean_u_uncert'][0]
    assert long < short / 3.0


def test_invalid_samples_are_excluded():
    n = 100
    u = np.concatenate([np.full((n, 1), 10.0), np.full((n, 1), 1e6)])
    z = np.zeros_like(u)
    w = np.concatenate([np.ones((n, 1)), np.zeros((n, 1))])
    out = _Accumulator((1,))
    out.add(u, z, z, z, z, z, w)
    res = out.reduce()
    assert res['mean_u'][0] == pytest.approx(10.0)
    assert res['n_samples'][0] == n


def test_all_invalid_yields_nan_not_zero():
    z = np.zeros((10, 1))
    acc = _Accumulator((1,))
    acc.add(z, z, z, z, z, z, np.zeros_like(z))
    assert np.isnan(acc.reduce()['mean_u'][0])


def test_integral_timescale_detects_correlation():
    rng = np.random.default_rng(5)
    white = rng.normal(size=(4000, 1))
    tau_white = integral_timescale(white)[0]

    alpha = np.exp(-1.0 / 20.0)
    correlated = np.empty((4000, 1))
    correlated[0] = white[0]
    for i in range(1, 4000):
        correlated[i] = alpha * correlated[i - 1] + np.sqrt(1 - alpha ** 2) * white[i]
    tau_corr = integral_timescale(correlated)[0]

    assert tau_white < 3.0
    assert tau_corr > 5.0 * tau_white


def test_noise_correction_is_withheld_without_signed_residuals():
    """
    An unsigned residual magnitude is dominated by bias, which contributes
    nothing to variance. Subtracting it as if it were noise drives the Reynolds
    stress negative, so the correction must not be attempted at all.
    """
    n = 500
    rng = np.random.default_rng(7)
    u = rng.normal(15.0, 1.0, (n, 1))
    zeros = np.zeros_like(u)
    magnitude = np.full_like(u, 2.5)      # |residual|, mostly systematic

    acc = _Accumulator((1,))
    acc.add(u, zeros, magnitude ** 2, magnitude ** 2, zeros, zeros, np.ones_like(u))
    out = acc.reduce()

    assert out['has_signed_residual'] is False
    assert np.isnan(out['uu_noise_corrected'][0])
    assert np.isnan(out['mean_u_bias'][0])
    assert np.isfinite(out['uu'][0]) and out['uu'][0] > 0


def test_noise_correction_applies_when_the_sign_is_present():
    n = 4000
    rng = np.random.default_rng(8)
    truth = rng.normal(15.0, 1.0, (n, 1))
    noise = rng.normal(0.0, 0.4, (n, 1))
    u = truth + noise
    zeros = np.zeros_like(u)

    acc = _Accumulator((1,))
    acc.add(u, zeros, noise ** 2, zeros, noise, zeros, np.ones_like(u))
    out = acc.reduce()

    assert out['has_signed_residual'] is True
    assert abs(out['uu_noise_corrected'][0] - truth.var()) < abs(out['uu'][0] - truth.var())


def test_mean_uncertainty_stays_finite_without_signed_residuals():
    """
    An unknown bias must drop out of the sum, not poison it. Reporting the bias
    field as NaN is right; letting that NaN reach sigma is not.
    """
    n = 500
    rng = np.random.default_rng(11)
    u = rng.normal(15.0, 1.0, (n, 1))
    zeros = np.zeros_like(u)
    magnitude = np.full_like(u, 0.4)

    acc = _Accumulator((1,))
    acc.add(u, zeros, magnitude ** 2, magnitude ** 2, zeros, zeros, np.ones_like(u))
    out = acc.reduce()

    assert np.isnan(out['mean_u_bias'][0])
    assert np.isfinite(out['mean_u_uncert'][0])
    assert out['mean_u_uncert'][0] > 0


def test_unsigned_residual_is_treated_as_bias_not_scatter():
    """
    Without the sign, bias and scatter are indistinguishable and the two limits
    differ by sqrt(N_eff). The conservative limit is the right default:
    averaging can never increase an uncertainty, so treating the residual as
    systematic is an upper bound, whereas treating it as random understates it
    by sqrt(N_eff) whenever the error is in fact systematic.
    """
    n = 2000
    rng = np.random.default_rng(13)
    u = rng.normal(15.0, 1.0, (n, 1))
    zeros = np.zeros_like(u)
    magnitude = np.full_like(u, 0.5)          # |residual|, sign unknown

    acc = _Accumulator((1,))
    acc.add(u, zeros, magnitude ** 2, magnitude ** 2, zeros, zeros, np.ones_like(u))
    out = acc.reduce()

    assert out['has_signed_residual'] is False
    assert out['mean_u_uncert'][0] == pytest.approx(0.5, abs=0.01)
    assert out['mean_u_uncert'][0] == pytest.approx(out['precision_u'][0], abs=1e-9)


def test_signed_residual_still_averages_its_random_part_down():
    """With the sign available, a genuinely random error does average down."""
    n = 4000
    rng = np.random.default_rng(14)
    truth = rng.normal(15.0, 1.0, (n, 1))
    noise = rng.normal(0.0, 0.5, (n, 1))
    zeros = np.zeros_like(truth)

    acc = _Accumulator((1,))
    acc.add(truth + noise, zeros, noise ** 2, zeros, noise, zeros, np.ones_like(truth))
    out = acc.reduce()

    assert out['has_signed_residual'] is True
    assert out['mean_u_uncert'][0] < 0.2 * out['precision_u'][0]


def test_spatial_derivatives_physical_signs():
    """In image-row order (axis 0 down, v upward), incompressible u=-ax, v=+ay has div=0."""
    from postprocess.velocity import compute_spatial_derivatives
    nx, ny = 24, 16
    dx, dy = 0.05, 0.05
    x = np.arange(nx) * dx
    y = (ny - 1 - np.arange(ny)) * dy   # descending, matching image rows
    X, Y = np.meshgrid(x, y)

    a = 10.0
    d = compute_spatial_derivatives(-a * X, +a * Y, dx, dy, y_increases_down=True)
    np.testing.assert_allclose(d['divergence'][1:-1, 1:-1], 0.0, atol=1e-10)
    np.testing.assert_allclose(d['vorticity'][1:-1, 1:-1], 0.0, atol=1e-10)

    # Solid-body CCW rotation u = -omega*y, v = +omega*x -> vorticity = 2*omega, shear = 0,
    # Q = omega^2, swirling_strength = |omega|
    omega = 3.0
    r = compute_spatial_derivatives(-omega * Y, +omega * X, dx, dy, y_increases_down=True)
    np.testing.assert_allclose(r['vorticity'][1:-1, 1:-1], 2.0 * omega, atol=1e-10)
    np.testing.assert_allclose(r['shear_strain_rate'][1:-1, 1:-1], 0.0, atol=1e-10)
    np.testing.assert_allclose(r['q_criterion'][1:-1, 1:-1], omega ** 2, atol=1e-10)
    np.testing.assert_allclose(r['swirling_strength'][1:-1, 1:-1], abs(omega), atol=1e-10)

    # Pure planar shear u = s*y, v = 0 -> Q = 0, lambda_ci = 0
    s_rate = 5.0
    sh = compute_spatial_derivatives(s_rate * Y, np.zeros_like(X), dx, dy, y_increases_down=True)
    np.testing.assert_allclose(sh['q_criterion'][1:-1, 1:-1], 0.0, atol=1e-10)
    np.testing.assert_allclose(sh['swirling_strength'][1:-1, 1:-1], 0.0, atol=1e-10)

    # Pure isotropic compression u = -a*x, v = -a*y -> div = -2a, Q = -a^2 < 0, lambda_ci = 0
    comp = compute_spatial_derivatives(-a * X, -a * Y, dx, dy, y_increases_down=True)
    np.testing.assert_allclose(comp['divergence'][1:-1, 1:-1], -2.0 * a, atol=1e-10)
    np.testing.assert_allclose(comp['q_criterion'][1:-1, 1:-1], -(a ** 2), atol=1e-10)
    np.testing.assert_allclose(comp['swirling_strength'][1:-1, 1:-1], 0.0, atol=1e-10)

    # Also verify y_increases_down=False (ascending y grid) gives identical invariants
    yu = np.arange(ny) * dy
    Xu, Yu = np.meshgrid(x, yu)
    ru = compute_spatial_derivatives(-omega * Yu, +omega * Xu, dx, dy, y_increases_down=False)
    np.testing.assert_allclose(ru['q_criterion'][1:-1, 1:-1], omega ** 2, atol=1e-10)
    np.testing.assert_allclose(ru['swirling_strength'][1:-1, 1:-1], abs(omega), atol=1e-10)
    cu = compute_spatial_derivatives(-a * Xu, -a * Yu, dx, dy, y_increases_down=False)
    np.testing.assert_allclose(cu['divergence'][1:-1, 1:-1], -2.0 * a, atol=1e-10)
    np.testing.assert_allclose(cu['q_criterion'][1:-1, 1:-1], -(a ** 2), atol=1e-10)
    np.testing.assert_allclose(cu['swirling_strength'][1:-1, 1:-1], 0.0, atol=1e-10)


def test_nan_times_zero_weight_does_not_poison_accumulator():
    n = 50
    u = np.concatenate([np.full((n, 1), 10.0), np.full((1, 1), np.nan)])
    z = np.zeros_like(u)
    w = np.concatenate([np.ones((n, 1)), np.zeros((1, 1))])
    acc = _Accumulator((1,))
    acc.add(u, z, z, z, z, z, w)
    res = acc.reduce()
    assert res['mean_u'][0] == pytest.approx(10.0)
    assert res['n_samples'][0] == n


def test_tau_none_defaults_to_white_noise_n_eff_equals_n():
    n = 200
    u = np.full((n, 1), 10.0)
    z = np.zeros_like(u)
    acc = _Accumulator((1,))
    acc.add(u, z, z, z, z, z, np.ones_like(u))
    res = acc.reduce(tau_u=None, tau_v=None)
    assert res['n_effective'][0] == pytest.approx(float(n))


def test_linear_sigma_column_interpolation_preserves_bias_bound(tmp_path):
    """At mid-grid (frac=0.5), linear sigma interpolation must keep precision >= |bias|."""
    import h5py
    from postprocess.velocity import extract_line_profiles
    h5_path = str(tmp_path / 'fake.h5')
    n_t, ny, nx = 20, 8, 8
    with h5py.File(h5_path, 'w') as f:
        ds = f.create_dataset('velocity', data=np.full((n_t, ny, nx, 2), 5.0, dtype=np.float32))
        ds.attrs['mm_per_px'] = 1.0
        ds.attrs['fps_capture'] = 1.0
        ds.attrs['window_width'] = 1
        ds.attrs['window_height'] = 1
        ds.attrs['roi'] = [0, ny, 0, nx]
        ds.attrs['throat_loc_px'] = [ny, 0]
        ds.attrs['code_version'] = '0.2.0'
        f.create_dataset('uncertainty', data=np.full((n_t, ny, nx, 2), 2.0, dtype=np.float32))
        f.create_dataset('residual', data=np.full((n_t, ny, nx, 2), 2.0, dtype=np.float32))
        f.create_dataset('valid_fraction', data=np.ones((n_t, ny, nx), dtype=np.float32))

    # Midway between column 2 and column 3
    res, out_path = extract_line_profiles(h5_path, [2.5], estimate_timescale=False, valid_only=False)
    with h5py.File(out_path, 'r') as f:
        grp = f['x_location_2_5']
        unc = grp['mean_velocity_uncertainty'][:]
        bias = grp['mean_velocity_bias'][:]
        assert np.all(unc >= np.abs(bias) - 1e-6)
        assert unc[0, 0] == pytest.approx(2.0 * 1e-3, rel=1e-5)
