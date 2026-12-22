"""Inference-time RTC, following PI's realtime_action (arXiv:2506.07339).

OpenPI integrates from noise t=1 to data t=0, reversing the reference's sign.
No checkpoint parameters or training objectives are changed.
"""
import jax
import jax.numpy as jnp


def prefix_weights(delay, horizon, total):
    start = jnp.minimum(delay, horizon)
    w = jnp.clip((start - 1 - jnp.arange(total)) / (horizon - start + 1) + 1, 0, 1)
    return jnp.where(jnp.arange(total) < horizon, w * jnp.expm1(w) / (jnp.e - 1), 0)


def guided_velocity(velocity_fn, x, time, prefix, weights, max_guidance):
    def denoise(z):
        velocity = velocity_fn(z)
        return z - time * velocity, velocity

    clean, pullback, velocity = jax.vjp(denoise, x, has_aux=True)
    correction = pullback((prefix - clean) * weights)[0]
    tau = 1 - time
    guidance = jnp.minimum((tau**2 + time**2) / jnp.maximum(time * tau, 1e-8), max_guidance)
    return velocity - guidance * correction
