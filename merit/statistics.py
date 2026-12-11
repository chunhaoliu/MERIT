"""Frozen displacement summaries and day-cluster paired comparisons."""
import numpy as np

def kf_cv_forecast(history, process_std, measurement_std, horizon=30):
    """Constant-velocity Kalman filter (dt = 1 s) on the replayed history, then CV extrapolation."""
    f = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    h = np.eye(2, 4)
    g = np.array([[.5, 0], [0, .5], [1, 0], [0, 1]])
    q, r = g @ g.T * process_std ** 2, np.eye(2) * measurement_std ** 2
    p = np.diag([measurement_std ** 2] * 2 + [100. ** 2] * 2)
    state = np.concatenate([history[:, 0], np.zeros_like(history[:, 0])], axis=1)
    for t in range(1, history.shape[1]):  # covariance is shared: same sample times for all windows
        state, p = state @ f.T, f @ p @ f.T + q
        gain = p @ h.T @ np.linalg.inv(h @ p @ h.T + r)
        state = state + (history[:, t] - state @ h.T) @ gain.T
        p = (np.eye(4) - gain @ h) @ p
    steps = np.arange(1, horizon + 1)[None, :, None]
    return state[:, None, :2] + state[:, None, 2:] * steps


def kf_ts_forecast(history, age, process_std, measurement_std, horizon=30):
    """Update at changed positions' source times, then forecast from the end of the history."""
    identity = np.eye(4)
    h = np.eye(2, 4)
    r = np.eye(2) * measurement_std ** 2
    state = np.concatenate([history[:, 0], np.zeros((len(history), 2))], axis=1)
    p = np.tile(np.diag([measurement_std ** 2] * 2 + [100. ** 2] * 2), (len(history), 1, 1))
    age = np.asarray(age, dtype=float)
    previous = -age[:, 0]
    for t in range(1, history.shape[1]):
        changed = np.any(history[:, t] != history[:, t - 1], axis=1)
        tau = t - age[changed, t]
        dt = np.maximum(tau - previous[changed], 1e-3)
        f = np.tile(identity, (len(dt), 1, 1))
        f[:, 0, 2] = f[:, 1, 3] = dt
        g = np.zeros((len(dt), 4, 2))
        g[:, 0, 0] = g[:, 1, 1] = dt * dt / 2
        g[:, 2, 0] = g[:, 3, 1] = dt
        s = f @ state[changed, :, None]
        cov = f @ p[changed] @ f.swapaxes(1, 2) + g @ g.swapaxes(1, 2) * process_std ** 2
        gain = cov @ h.T @ np.linalg.inv(h @ cov @ h.T + r)
        state[changed] = (s + gain @ (history[changed, t, :, None] - h @ s))[:, :, 0]
        p[changed] = (identity - gain @ h) @ cov
        previous[changed] = tau
    lead = history.shape[1] - 1 - previous
    steps = lead[:, None] + np.arange(1, horizon + 1)
    return state[:, None, :2] + state[:, None, 2:] * steps[:, :, None]


def imm_forecast(history, age, cv_std, ct_std, turn_std, measurement_std, sojourn=30., horizon=30, turn_prior=.1):
    """Interacting multiple model of constant velocity and coordinated turn, updated at report source times.

    State [x, y, vx, vy, w]; the turn model is an extended Kalman filter. Process SDs in m/s^2 (cv, ct) and rad/s^2
    (turn). Switching probabilities follow the mean sojourn time and the update interval. The forecast is the
    probability-weighted mean of the two model extrapolations.
    """
    n, eye = len(history), np.eye(5)
    h, r = np.eye(2, 5), np.eye(2) * measurement_std ** 2
    state = np.zeros((2, n, 5))
    state[:, :, :2] = history[:, 0]
    p = np.tile(np.diag([measurement_std ** 2] * 2 + [100. ** 2] * 2 + [turn_prior ** 2]), (2, n, 1, 1))
    prob = np.full((2, n), .5)
    age = np.asarray(age, dtype=float)
    previous = -age[:, 0]

    def move(x, dt, turn):
        """Transition of the state and its Jacobian."""
        f = np.tile(eye, (len(x), 1, 1))
        vx, vy, w = x[:, 2], x[:, 3], x[:, 4] if turn else np.zeros(len(x))
        a = w * dt
        small = np.abs(a) < 1e-4
        safe = np.where(small, 1., w)
        s = np.where(small, dt, np.sin(a) / safe)
        c = np.where(small, a * dt / 2, (1 - np.cos(a)) / safe)
        cos, sin = np.cos(a), np.sin(a)
        f[:, 0, 2], f[:, 0, 3], f[:, 1, 2], f[:, 1, 3] = s, -c, c, s
        f[:, 2, 2], f[:, 2, 3], f[:, 3, 2], f[:, 3, 3] = cos, -sin, sin, cos
        y = np.einsum("nij,nj->ni", f, x)
        if turn:
            ds = np.where(small, -a * dt * dt / 3, (dt * cos - s) / safe)
            dc = np.where(small, dt * dt / 2, (dt * sin - c) / safe)
            f[:, 0, 4], f[:, 1, 4] = ds * vx - dc * vy, dc * vx + ds * vy
            f[:, 2, 4], f[:, 3, 4] = dt * (-sin * vx - cos * vy), dt * (cos * vx - sin * vy)
        return y, f

    for t in range(1, history.shape[1]):
        k = np.flatnonzero(np.any(history[:, t] != history[:, t - 1], axis=1))
        if not len(k):
            continue
        tau = t - age[k, t]
        dt = np.maximum(tau - previous[k], 1e-3)
        switch = .5 * (1 - np.exp(-2 * dt / sojourn))
        x, cov, mu = state[:, k], p[:, k], prob[:, k]
        # The straight model carries no turn rate, so it borrows the turn model's for mixing.
        x[0, :, 4], cov[0, :, 4, :], cov[0, :, :, 4] = x[1, :, 4], 0, 0
        cov[0, :, 4, 4] = cov[1, :, 4, 4]
        joint = np.stack([[(1 - switch) * mu[0], switch * mu[0]], [switch * mu[1], (1 - switch) * mu[1]]])
        prior = joint.sum(0)
        weight = joint / prior
        log = np.empty((2, len(k)))
        for j, std in enumerate((cv_std, ct_std)):
            mean = (weight[:, j, :, None] * x).sum(0)
            d = x - mean
            mixed = (weight[:, j, :, None, None] * (cov + d[..., None] * d[..., None, :])).sum(0)
            g = np.zeros((len(k), 5, 3))
            g[:, 0, 0] = g[:, 1, 1] = dt * dt / 2 * std
            g[:, 2, 0] = g[:, 3, 1] = dt * std
            g[:, 4, 2] = dt * turn_std
            mean, f = move(mean, dt, j == 1)
            mixed = f @ mixed @ f.swapaxes(1, 2) + g @ g.swapaxes(1, 2)
            innovation = history[k, t] - mean[:, :2]
            inverse = np.linalg.inv(mixed[:, :2, :2] + r)
            gain = mixed[:, :, :2] @ inverse
            log[j] = .5 * (np.linalg.slogdet(inverse)[1] - np.einsum("ni,nij,nj->n", innovation, inverse, innovation))
            state[j, k] = mean + np.einsum("nij,nj->ni", gain, innovation)
            a = eye - gain @ h
            p[j, k] = a @ mixed @ a.swapaxes(1, 2) + gain @ r @ gain.swapaxes(1, 2)
        log += np.log(prior)
        prob[:, k] = np.exp(log - np.logaddexp(log[0], log[1]))
        previous[k] = tau
    lead = history.shape[1] - 1 - previous
    out = np.empty((n, horizon, 2))
    for step in range(horizon):
        paths = [move(state[j], lead + step + 1, j == 1)[0][:, :2] for j in range(2)]
        out[:, step] = prob[0, :, None] * paths[0] + prob[1, :, None] * paths[1]
    return out


def realign_history(history, age):
    """Place changed positions at their source times, interpolate to the 1-Hz grid, and extend at constant velocity."""
    out, grid = np.array(history, dtype=float), np.arange(history.shape[1])
    for i, window in enumerate(np.asarray(history, dtype=float)):
        k = np.flatnonzero(np.r_[True, np.any(window[1:] != window[:-1], axis=1)])
        tau = k - np.asarray(age[i], dtype=float)[k]
        k, tau = k[np.r_[True, np.diff(tau) > 1e-3]], tau[np.r_[True, np.diff(tau) > 1e-3]]
        if len(tau) < 2:
            continue
        p = window[k]
        out[i] = np.stack([np.interp(grid, tau, p[:, c]) for c in (0, 1)], axis=1)
        for late, a, b in ((grid > tau[-1], -1, -2), (grid < tau[0], 0, 1)):
            velocity = (p[b] - p[a]) / (np.sign(tau[b] - tau[a]) * max(abs(tau[b] - tau[a]), .5))
            out[i, late] = p[a] + velocity * (grid[late] - tau[a])[:, None]
    return out


def summarize(errors, day, mask):
    days = np.unique(day[mask])
    return dict(ADE=float(errors[mask].mean()), FDE=float(errors[mask][:, -1].mean()),
                day_equal_ADE=float(np.mean([errors[mask & (day == d)].mean() for d in days])), windows=int(mask.sum()))


def compare(target, other, day, mask, draws=2000, seed=0):
    """Relative ADE change of target vs other: day-cluster bootstrap 95% CI and window-level Wilcoxon p."""
    from scipy.stats import wilcoxon
    a, b = target[mask].mean(1), other[mask].mean(1)
    days = np.unique(day[mask])
    groups = [np.flatnonzero(day[mask] == d) for d in days]
    rng = np.random.RandomState(seed)
    ratios = []
    for _ in range(draws):
        idx = np.concatenate([groups[i] for i in rng.randint(0, len(groups), len(groups))])
        ratios.append(a[idx].mean() / b[idx].mean() - 1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return dict(change=float(a.mean() / b.mean() - 1), ci95=[float(lo), float(hi)],
                wilcoxon_p=float(wilcoxon(a, b).pvalue), days_better=int(sum(a[g].mean() < b[g].mean() for g in groups)),
                days=len(groups))


def bootstrap_p(target, other, day, mask, draws=20000, seed=0):
    """Two-sided day-cluster bootstrap p-value of the relative ADE change of target vs other."""
    _, index = np.unique(day[mask], return_inverse=True)
    a, b = np.bincount(index, target[mask].mean(1)), np.bincount(index, other[mask].mean(1))
    sample = np.random.RandomState(seed).randint(0, len(a), (draws, len(a)))
    ratios = a[sample].sum(1) / b[sample].sum(1) - 1
    return min(1., 2 * (min(np.sum(ratios <= 0), np.sum(ratios >= 0)) + 1) / (draws + 1))


def holm(p_values):
    """Holm step-down adjusted p-values."""
    adjusted, top = np.empty(len(p_values)), 0.
    for rank, i in enumerate(np.argsort(p_values)):
        top = max(top, min(1., (len(p_values) - rank) * p_values[i]))
        adjusted[i] = top
    return adjusted


def compare_p95(target, other, day, draws=2000, seed=0):
    """Relative change of the 95th-percentile window ADE of target vs other, day-cluster bootstrap 95% CI."""
    a, b = target.mean(1), other.mean(1)
    groups = [np.flatnonzero(day == d) for d in np.unique(day)]
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(draws):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        ratios.append(np.percentile(a[idx], 95) / np.percentile(b[idx], 95) - 1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    pa, pb = np.percentile(a, 95), np.percentile(b, 95)
    return dict(p95=[float(pa), float(pb)], change=float(pa / pb - 1), ci95=[float(lo), float(hi)])
