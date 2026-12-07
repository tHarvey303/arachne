"""Nested slice sampling for many independent problems at once, on one GPU.

``blackjax.nss`` advances one problem by deleting ``num_delete`` live points and
replacing them with short constrained slice chains.  For a cheap likelihood
(e.g. an emulator on integrated photometry) one such step is far too little
work to fill a GPU, so running problems one after another leaves the device
mostly idle.  This module runs ``B`` problems side by side:

- the NSS ``step`` is ``jax.vmap``-ed over a leading *slot* axis, with the
  per-problem data (fluxes, errors, ...) passed as a batched pytree;
- ``scan_steps`` steps run inside one ``lax.scan`` between host checks, so
  the host syncs once per ``scan_steps`` steps rather than every step;
- each slot stops on its own termination criterion
  (``logZ_live - logZ <= termination``, as in ``scripts/fit_catalogue.py``).
  A finished slot is frozen (its state is carried unchanged and its dead
  points are flagged invalid) until the host sees it;
- **slot refill**: the host finalises a finished problem and starts the next
  one in that slot, so the batch does not wait for its slowest member.

Each problem is finalised from its own valid dead points plus its final live
points, with the same weights as ``blackjax.ns.utils.log_weights`` /
``sample``.  Those blackjax functions use boolean indexing and cannot be
jitted, so :func:`nss_log_weights` re-implements them with static shapes; it
retraces once per distinct dead-point count.

Benchmark (2026-12-07, A100, Parrot v2 emulator, 12 parameters, 500 live
points, lockstep without refill): 1,000 COSMOS2020 galaxies in 1,388 s against
12,722 s one at a time, with posteriors that agree to seed noise.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "NSSItemResult",
    "finalise_nss_run",
    "nss_log_weights",
    "run_batched_nss",
]


@dataclass
class NSSItemResult:
    """Result for one problem of :func:`run_batched_nss`.

    Attributes:
        index: Position of the problem in the input data (results arrive in
            completion order, not input order).
        samples: ``n_samples_out`` equally weighted posterior draws (same
            pytree structure as one live point; an array ``(S, P)`` for array
            positions).
        logz: Log-evidence point estimate (mean over the shrinkage draws).
        logz_err: Standard deviation of logZ over the shrinkage draws.  This
            covers volume-shrinkage noise only; run-to-run scatter is larger.
        ess: Kish effective sample size of the mean weights.
        n_steps: NSS steps taken (each deletes ``num_delete`` points).
        n_dead: Number of dead points (``n_steps * num_delete``).
        wall_time: Seconds between the problem starting in its slot and the
            host seeing it finished.  Slots share the device, so this is a
            latency, not a per-problem cost; throughput is
            ``total wall / number of problems``.
    """

    index: int
    samples: Any
    logz: float
    logz_err: float
    ess: float
    n_steps: int
    n_dead: int
    wall_time: float


# ---------------------------------------------------------------------------
# Jit-safe evidence weights and finalisation
# ---------------------------------------------------------------------------


def _log1mexp(x: jax.Array) -> jax.Array:
    """``log(1 - exp(x))`` for ``x <= 0`` (as ``blackjax.ns.utils.log1mexp``)."""
    return jnp.where(x > -0.6931472, jnp.log(-jnp.expm1(x)), jnp.log1p(-jnp.exp(x)))


def _num_live(loglikelihood_birth: jax.Array, loglikelihood: jax.Array) -> jax.Array:
    """Effective live-point count at each death (Fowlie, Handley & Su 2021).

    Same as ``blackjax.ns.utils.compute_num_live`` but with a static-size
    ``nonzero`` instead of a boolean mask, so it can be jitted.  Returns the
    counts in order of increasing death log-likelihood.
    """
    n = loglikelihood.shape[0]
    log_l = jnp.concatenate([loglikelihood_birth, loglikelihood])
    sign = jnp.concatenate([jnp.ones(n, log_l.dtype), -jnp.ones(n, log_l.dtype)])
    order = jnp.lexsort((sign, log_l, ~jnp.isnan(log_l)))
    sorted_sign = sign[order]
    count = jnp.maximum(jnp.cumsum(sorted_sign), 0)
    (deaths,) = jnp.nonzero(sorted_sign == -1, size=n)
    return count[deaths] + 1


def nss_log_weights(
    rng_key: jax.Array,
    loglikelihood: jax.Array,
    loglikelihood_birth: jax.Array,
    n_draws: int = 100,
) -> jax.Array:
    """Log importance weights of all dead (+ final live) points, ``(n, n_draws)``.

    Jit-safe equivalent of ``blackjax.ns.utils.log_weights`` (same random draws
    for the same key): stochastic prior-volume shrinkage with the effective
    live-point count, trapezoidal volume elements, input order preserved.
    """
    n = loglikelihood.shape[0]
    sort = jnp.argsort(loglikelihood)
    unsort = jnp.empty_like(sort).at[sort].set(jnp.arange(n))
    log_l = loglikelihood[sort]
    num_live = _num_live(loglikelihood_birth[sort], log_l)
    _, subkey = jax.random.split(rng_key)
    u = jax.random.uniform(subkey, shape=(n, n_draws))
    log_x = jnp.cumsum(jnp.log1p(-u) / num_live[:, None], axis=0)
    log_x_prev = jnp.concatenate([jnp.zeros((1, n_draws)), log_x[:-1]], axis=0)
    log_x_next = jnp.concatenate([log_x[1:], jnp.full((1, n_draws), -jnp.inf)], axis=0)
    log_dx = _log1mexp(log_x_next - log_x_prev) + log_x_prev - jnp.log(2.0)
    return (log_dx + log_l[:, None])[unsort]


@jax.jit
def _finalise(rng_key, position, loglikelihood, loglikelihood_birth, n_out_template):
    n_out = n_out_template.shape[0]
    w_key, s_key = jax.random.split(rng_key)
    logw = nss_log_weights(w_key, loglikelihood, loglikelihood_birth)
    finite_min = jnp.nan_to_num(logw).min()
    logz_draws = jax.scipy.special.logsumexp(jnp.nan_to_num(logw, nan=finite_min), axis=0)
    lw_mean = jnp.nan_to_num(logw).mean(axis=-1)
    lw_mean = lw_mean - lw_mean.max()
    ess = jnp.exp(
        2.0 * jax.scipy.special.logsumexp(lw_mean) - jax.scipy.special.logsumexp(2.0 * lw_mean)
    )
    idx = jax.random.choice(
        s_key, loglikelihood.shape[0], p=jnp.exp(lw_mean), shape=(n_out,), replace=True
    )
    samples = jax.tree.map(lambda leaf: leaf[idx], position)
    return logz_draws.mean(), logz_draws.std(), ess, samples


def finalise_nss_run(
    rng_key: jax.Array,
    position: Any,
    loglikelihood: jax.Array,
    loglikelihood_birth: jax.Array,
    n_samples_out: int,
) -> tuple[float, float, float, Any]:
    """LogZ, its shrinkage std, ESS and resampled posterior draws of one NS run.

    The inputs are all dead points of the run followed by its final live points
    (the ``particles`` of ``blackjax.ns.utils.finalise``).  Matches the
    quantities ``scripts/fit_catalogue.py`` reports for a sequential run.
    """
    logz, logz_err, ess, samples = _finalise(
        rng_key,
        position,
        jnp.asarray(loglikelihood),
        jnp.asarray(loglikelihood_birth),
        jnp.zeros((n_samples_out,), jnp.int8),
    )
    return float(logz), float(logz_err), float(ess), jax.tree.map(np.asarray, samples)


# ---------------------------------------------------------------------------
# Batched driver
# ---------------------------------------------------------------------------


def _select(mask: jax.Array, new: Any, old: Any) -> Any:
    def pick(a, b):
        return jnp.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b)

    return jax.tree.map(pick, new, old)


def _gap(state) -> jax.Array:
    return state.integrator.logZ_live - state.integrator.logZ


def run_batched_nss(
    loglikelihood_fn: Callable[[Any, Any], jax.Array],
    logprior_fn: Callable[[Any], jax.Array],
    data: Any,
    sample_prior: Callable[[jax.Array, int], Any],
    rng_key: jax.Array,
    *,
    num_live: int = 500,
    num_inner_steps: int = 24,
    num_delete: int = 50,
    termination: float = -3.0,
    batch_size: int = 128,
    n_samples_out: int = 1000,
    scan_steps: int = 8,
    warmup: bool = True,
    log: Callable[[str], None] | None = None,
) -> Iterator[NSSItemResult]:
    """Run ``blackjax.nss`` on every problem in ``data``, ``batch_size`` at a time.

    Args:
        loglikelihood_fn: ``(x, data_i) -> scalar`` for one live point ``x``
            and one problem's data ``data_i``.
        logprior_fn: ``x -> scalar`` log prior density (shared by all problems).
        data: Pytree whose leaves have a leading problem axis ``N``.
        sample_prior: ``(key, n) -> n`` prior draws (leading axis ``n``).  It is
            called on the host, so it may use NumPy.
        rng_key: PRNG key.
        num_live: Live points per problem.
        num_inner_steps: Slice steps per replaced point.
        num_delete: Points deleted and replaced per NSS step.
        termination: A problem stops once ``logZ_live - logZ <= termination``.
        batch_size: Problems in flight at once (``B``).  On an A100 with the
            Parrot v2 emulator the device saturates around ``B ~ 64``; larger
            batches mainly amortise host overhead.
        n_samples_out: Posterior draws returned per problem.
        scan_steps: NSS steps per device call between host checks.  A finished
            problem idles for at most ``scan_steps - 1`` steps before refill.
        warmup: Compile (or load from the XLA cache) before starting the
            clock, so ``wall_time`` excludes compilation.
        log: Optional callable for progress messages.

    Yields:
        :class:`NSSItemResult` per problem, in completion order.
    """
    import blackjax

    n_items = int(jax.tree.leaves(data)[0].shape[0])
    if n_items == 0:
        return
    n_slots = max(1, min(int(batch_size), n_items))
    data = jax.tree.map(jnp.asarray, data)

    def algo(d):
        return blackjax.nss(
            logprior_fn=logprior_fn,
            loglikelihood_fn=lambda x: loglikelihood_fn(x, d),
            num_delete=num_delete,
            num_inner_steps=num_inner_steps,
        )

    @jax.jit
    def init(live, slot_data):
        return jax.vmap(lambda lv, d: algo(d).init(lv))(live, slot_data)

    @jax.jit
    def reinit(state, live, slot_data, mask):
        return _select(mask, init(live, slot_data), state)

    @jax.jit
    def advance(keys, state, slot_data):
        step = jax.vmap(lambda k, s, d: algo(d).step(k, s))

        def body(st, k):
            active = _gap(st) > termination
            new, info = step(k, st, slot_data)
            return _select(active, new, st), (info.particles, active)

        return jax.lax.scan(body, state, keys)

    def draw_live(key, n):
        draws = sample_prior(key, n * num_live)
        return jax.tree.map(lambda x: jnp.asarray(x).reshape((n, num_live) + x.shape[1:]), draws)

    def step_keys(key):
        return jax.random.split(key, scan_steps * n_slots).reshape(scan_steps, n_slots, -1)

    slot_item = np.arange(n_slots)
    slot_data = jax.tree.map(lambda x: x[jnp.asarray(slot_item)], data)

    if warmup:
        t0 = time.perf_counter()
        rng_key, k_live, k_step = jax.random.split(rng_key, 3)
        st = init(draw_live(k_live, n_slots), slot_data)
        st = reinit(st, draw_live(k_live, n_slots), slot_data, jnp.zeros(n_slots, bool))
        jax.block_until_ready(advance(step_keys(k_step), st, slot_data))
        if log:
            log(f"NSS batch of {n_slots}: compiled / loaded in {time.perf_counter() - t0:.1f}s")

    rng_key, k_live = jax.random.split(rng_key)
    state = init(draw_live(k_live, n_slots), slot_data)
    next_item = n_slots
    start = np.full(n_slots, time.perf_counter())
    n_steps = np.zeros(n_slots, dtype=int)
    dead: list[list[Any]] = [[] for _ in range(n_slots)]

    while (slot_item >= 0).any():
        rng_key, k_step = jax.random.split(rng_key)
        state, (particles, active) = advance(step_keys(k_step), state, slot_data)
        particles = jax.tree.map(np.asarray, particles)  # leaves (K, B, num_delete, ...)
        active = np.asarray(active)
        gap = np.asarray(_gap(state))
        for s in np.flatnonzero(slot_item >= 0):
            steps = np.flatnonzero(active[:, s])
            if steps.size:
                dead[s].append(
                    jax.tree.map(lambda x: x[steps, s].reshape((-1,) + x.shape[3:]), particles)
                )
                n_steps[s] += steps.size

        finished = np.flatnonzero((slot_item >= 0) & ~(gap > termination))
        if finished.size == 0:
            continue
        live = jax.tree.map(lambda x: np.asarray(x[jnp.asarray(finished)]), state.particles)
        now = time.perf_counter()
        refill = []
        for j, s in enumerate(finished):
            run = jax.tree.map(
                lambda *xs: np.concatenate(xs, axis=0),
                *dead[s],
                jax.tree.map(lambda x: x[j], live),
            )
            rng_key, k_fin = jax.random.split(rng_key)
            logz, logz_err, ess, samples = finalise_nss_run(
                k_fin, run.position, run.loglikelihood, run.loglikelihood_birth, n_samples_out
            )
            yield NSSItemResult(
                index=int(slot_item[s]),
                samples=samples,
                logz=logz,
                logz_err=logz_err,
                ess=ess,
                n_steps=int(n_steps[s]),
                n_dead=int(n_steps[s]) * num_delete,
                wall_time=now - float(start[s]),
            )
            dead[s], n_steps[s] = [], 0
            if next_item < n_items:
                slot_item[s] = next_item
                next_item += 1
                refill.append(s)
            else:
                slot_item[s] = -1

        if refill:
            mask = np.zeros(n_slots, bool)
            mask[refill] = True
            rng_key, k_live = jax.random.split(rng_key)
            slot_data = jax.tree.map(lambda x: x[jnp.asarray(np.maximum(slot_item, 0))], data)
            state = reinit(state, draw_live(k_live, n_slots), slot_data, jnp.asarray(mask))
            start[refill] = time.perf_counter()
