"""Little's MCAR test for continuous columns under multivariate normality.

Implements EM estimates of mean/covariance under MAR followed by Little's
chi-square statistic over unique observed-data patterns. Intended for EDA,
not as proof that MAR or MNAR holds. See Little (1988), JASA 83:1198–1202.
"""
import numpy as np
from scipy.stats import chi2


def little_mcar_test(frame, max_iter=80, tol=1e-5):
    x = np.asarray(frame, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("MCAR requires >=2 numeric columns")
    x = x[~np.isnan(x).all(axis=1)]
    n, p = x.shape
    if n < 10 or np.any(np.isnan(x).all(axis=0)):
        raise ValueError("Too few observations or all-missing column")
    mu = np.nanmean(x, axis=0)
    filled = np.where(np.isnan(x), mu, x)
    sigma = np.cov(filled, rowvar=False) + 1e-6 * np.eye(p)
    patterns, membership = np.unique(~np.isnan(x), axis=0, return_inverse=True)
    groups = [(np.flatnonzero(membership == k), np.flatnonzero(mask),
               np.flatnonzero(~mask)) for k, mask in enumerate(patterns)]

    for _ in range(max_iter):
        sx = np.zeros(p)
        sxx = np.zeros((p, p))
        for rows, obs, mis in groups:
            if not len(rows):
                continue
            ex = np.empty((len(rows), p))
            ex[:, obs] = x[np.ix_(rows, obs)]
            conditional_cov = np.zeros((p, p))
            if len(mis):
                if len(obs):
                    cov_oo = sigma[np.ix_(obs, obs)] + 1e-8 * np.eye(len(obs))
                    gain = sigma[np.ix_(mis, obs)] @ np.linalg.pinv(cov_oo)
                    ex[:, mis] = mu[mis] + (ex[:, obs] - mu[obs]) @ gain.T
                    cov_mm = sigma[np.ix_(mis, mis)] - gain @ sigma[np.ix_(obs, mis)]
                else:
                    ex[:, mis] = mu[mis]
                    cov_mm = sigma[np.ix_(mis, mis)]
                conditional_cov[np.ix_(mis, mis)] = cov_mm
            sx += ex.sum(axis=0)
            sxx += ex.T @ ex + len(rows) * conditional_cov
        new_mu = sx / n
        new_sigma = sxx / n - np.outer(new_mu, new_mu)
        new_sigma = (new_sigma + new_sigma.T) / 2 + 1e-7 * np.eye(p)
        delta = max(np.linalg.norm(new_mu - mu) / (np.linalg.norm(mu) + 1),
                    np.linalg.norm(new_sigma - sigma) / (np.linalg.norm(sigma) + 1))
        mu, sigma = new_mu, new_sigma
        if delta < tol:
            break

    statistic = 0.0
    degrees = 0
    for rows, obs, _ in groups:
        if not len(obs) or not len(rows):
            continue
        delta = x[np.ix_(rows, obs)].mean(axis=0) - mu[obs]
        cov = sigma[np.ix_(obs, obs)] + 1e-7 * np.eye(len(obs))
        statistic += len(rows) * delta @ np.linalg.pinv(cov) @ delta
        degrees += len(obs)
    degrees -= p
    if degrees <= 0:
        raise ValueError("Not enough missingness patterns for Little's MCAR test")
    return {"chi_square": float(statistic), "df": int(degrees),
            "p_value": float(chi2.sf(statistic, degrees)),
            "patterns": len(groups), "observations": n}
