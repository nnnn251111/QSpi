import jax
import jax.numpy as jnp
import numpy as np

from openpi.models.rtc import guided_velocity, prefix_weights


def test_guidance_includes_denoiser_jacobian_and_openpi_time_sign():
    x = jnp.ones((1, 4, 2))
    prefix = jnp.full_like(x, 2.)
    weights = jnp.ones_like(x)
    sample = jax.jit(lambda x: guided_velocity(lambda z: .25*z, x, .5, prefix, weights, 10.))
    velocity = sample(x)
    # clean = 0.875*x; d(clean)/dx = 0.875; the negative time step moves toward prefix.
    np.testing.assert_allclose(velocity, .25 - 2 * .875 * (2 - .875))
    assert np.all(x - .1 * velocity > x)


def test_zero_weights_and_endpoint_are_finite():
    x = jnp.ones((1, 4, 2))
    for t in (0., .5, 1.):
        y = guided_velocity(lambda z: z*.2, x, t, x*3, jnp.zeros_like(x), 10.)
        np.testing.assert_allclose(y, .2*x)
        assert np.isfinite(y).all()


def test_exp_prefix_has_committed_prefix_soft_tail_and_zero_outside_horizon():
    weights = np.asarray(prefix_weights(2, 6, 10))
    np.testing.assert_allclose(weights[:2], 1, atol=1e-7)
    np.testing.assert_array_equal(weights[6:], 0)
    assert np.all(np.diff(weights) <= 0)
    assert np.all((weights[2:6] > 0) & (weights[2:6] < 1))
