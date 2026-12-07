"""Tests for arachne.inference.batched_nss (batched nested slice sampling with slot refill)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

blackjax = pytest.importorskip("blackjax", reason="blackjax not installed")
from blackjax.ns.utils import finalise as bj_finalise  # noqa: E402
from blackjax.ns.utils import log_weights as bj_log_weights  # noqa: E402

from arachne.inference.batched_nss import (  # noqa: E402
    _log_weights_numpy,
    nss_log_weights,
    run_batched_nss,
)

HALF_WIDTH = 5.0
DIM = 2
LOG_PRIOR = -DIM * math.log(2 * HALF_WIDTH)


def log_prior(x):
    """Uniform prior on the box."""
    inside = jnp.all(jnp.abs(x) <= HALF_WIDTH)
    return jnp.where(inside, LOG_PRIOR, -jnp.inf)


def log_like(x, d):
    """Normalised isotropic Gaussian, so Z = prior density x (mass in the box) ~ prior density."""
    mu, sigma = d["mu"], d["sigma"]
    return jnp.sum(-0.5 * ((x - mu) / sigma) ** 2 - jnp.log(sigma) - 0.5 * math.log(2 * math.pi))


def sample_prior(key, n):
    """Draw n points from the uniform prior."""
    return jax.random.uniform(key, (n, DIM), minval=-HALF_WIDTH, maxval=HALF_WIDTH)


def _problems():
    mu = np.array([[0.0, 0.0], [1.0, -1.0], [-1.5, 0.5], [0.5, 2.0], [-0.5, -2.0]], np.float32)
    sigma = np.array([1.0, 0.5, 0.3, 0.8, 0.4], np.float32)
    return {"mu": mu, "sigma": sigma}


def test_log_weights_match_blackjax():
    """The jit-safe weights equal blackjax.ns.utils.log_weights for the same key."""
    d = {"mu": jnp.array([0.5, -0.5]), "sigma": jnp.array(0.7)}
    algo = blackjax.nss(
        logprior_fn=log_prior,
        loglikelihood_fn=lambda x: log_like(x, d),
        num_delete=10,
        num_inner_steps=8,
    )
    state = algo.init(sample_prior(jax.random.PRNGKey(0), 80))
    step = jax.jit(algo.step)
    key = jax.random.PRNGKey(1)
    dead = []
    for _ in range(40):
        key, sub = jax.random.split(key)
        state, info = step(sub, state)
        dead.append(info)
    run = bj_finalise(state, dead, update_info=False)
    k = jax.random.PRNGKey(7)
    expected = bj_log_weights(k, run)
    p = run.particles
    got = jax.jit(nss_log_weights)(k, p.loglikelihood, p.loglikelihood_birth)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-5, atol=1e-5)
    # the host (NumPy) finaliser uses the same weights for the same uniforms
    _, sub = jax.random.split(k)
    u = np.asarray(jax.random.uniform(sub, (p.loglikelihood.shape[0], 100)), np.float64)
    host = _log_weights_numpy(np.asarray(p.loglikelihood), np.asarray(p.loglikelihood_birth), u)
    np.testing.assert_allclose(host, np.asarray(expected), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("batch_size", [2, 8])
def test_batched_recovers_evidence_and_posterior(batch_size):
    """Every problem comes back once with the analytic logZ and posterior mean.

    batch_size=2 < 5 problems exercises slot refill; 8 > 5 caps the batch at 5.
    """
    data = _problems()
    results = list(
        run_batched_nss(
            log_like,
            log_prior,
            data,
            sample_prior,
            jax.random.PRNGKey(3),
            num_live=100,
            num_inner_steps=10,
            num_delete=10,
            termination=-3.0,
            batch_size=batch_size,
            n_samples_out=500,
            scan_steps=4,
            warmup=False,
        )
    )
    assert sorted(r.index for r in results) == list(range(5))
    for r in results:
        mu = data["mu"][r.index]
        sigma = float(data["sigma"][r.index])
        assert r.n_steps > 0 and r.n_dead == 10 * r.n_steps
        assert np.isfinite(r.logz) and r.logz_err > 0 and r.ess > 50
        assert abs(r.logz - LOG_PRIOR) < 0.5, (r.index, r.logz)
        assert r.samples.shape == (500, DIM)
        np.testing.assert_allclose(r.samples.mean(axis=0), mu, atol=0.3 * sigma + 0.05)
        np.testing.assert_allclose(r.samples.std(axis=0), sigma, rtol=0.3)
    # narrower posteriors need more compression, hence more steps
    steps = {r.index: r.n_steps for r in results}
    assert steps[2] > steps[0]
