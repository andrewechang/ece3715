import math
import numpy as np

_erfc = np.frompyfunc(math.erfc, 1, 1)

def q_function(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * np.asarray(_erfc(x / np.sqrt(2.0)), dtype=float)

def phi_cdf(x):
    return q_function(-np.asarray(x, dtype=float))

def q_inverse(p, newton_steps=3):
    p_in = np.asarray(p, dtype=float)
    out = np.where(p_in <= 0, np.inf, -np.inf)
    inside = (p_in > 0) & (p_in < 1)
    p = p_in[inside]
    u = 1.0 - p
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549671033879372e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    lo = 0.02425
    x = np.empty_like(u)
    tail_lo = u < lo
    tail_hi = u > 1 - lo
    mid = ~(tail_lo | tail_hi)
    q = np.sqrt(-2 * np.log(u[tail_lo]))
    x[tail_lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = np.sqrt(-2 * np.log(p[tail_hi]))
    x[tail_hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = u[mid] - 0.5
    r = q * q
    x[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    for _ in range(newton_steps):                # Q(x) - p = 0,  dQ/dx = -phi(x)
        pdf = np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)
        x = x + (q_function(x) - p) / pdf
    out[inside] = x
    return out[()] if out.ndim == 0 else out

def llr_quadratic_coeffs(mu0, S0, mu1, S1):
    mu0, mu1 = np.asarray(mu0, float), np.asarray(mu1, float)
    S0i, S1i = np.linalg.inv(S0), np.linalg.inv(S1)
    A = -0.5 * (S1i - S0i)
    b = S1i @ mu1 - S0i @ mu0
    _, logdet0 = np.linalg.slogdet(S0)
    _, logdet1 = np.linalg.slogdet(S1)
    c = (-0.5 * mu1 @ S1i @ mu1 + 0.5 * mu0 @ S0i @ mu0
         - 0.5 * (logdet1 - logdet0))
    return A, b, c

def log_likelihood_ratio(x, mu0, S0, mu1, S1):
    x = np.atleast_2d(np.asarray(x, float))
    d0 = x - np.asarray(mu0, float)
    d1 = x - np.asarray(mu1, float)
    q0 = np.einsum("ij,ij->i", d0 @ np.linalg.inv(S0), d0)
    q1 = np.einsum("ij,ij->i", d1 @ np.linalg.inv(S1), d1)
    _, logdet0 = np.linalg.slogdet(S0)
    _, logdet1 = np.linalg.slogdet(S1)
    return -0.5 * q1 + 0.5 * q0 - 0.5 * (logdet1 - logdet0)


def linear_discriminant(x, mu0, mu1, S):
    x = np.atleast_2d(np.asarray(x, float))
    mu0, mu1 = np.asarray(mu0, float), np.asarray(mu1, float)
    w = np.linalg.solve(S, mu1 - mu0)
    tau = w @ (mu0 + mu1) / 2.0
    return x @ w - tau

def roc_curve_from_scores(s0, s1):
    s0 = np.ravel(np.asarray(s0, float))
    s1 = np.ravel(np.asarray(s1, float))
    scores = np.concatenate([s0, s1])
    labels = np.concatenate([np.zeros(s0.size), np.ones(s1.size)])
    order = np.argsort(-scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1.0 - labels)
    last = np.r_[np.nonzero(np.diff(scores))[0], scores.size - 1]
    pd = np.r_[0.0, tp[last] / s1.size]
    pfa = np.r_[0.0, fp[last] / s0.size]
    auc = np.trapezoid(pd, pfa)
    return pfa, pd, auc

def empirical_error_rate(decisions, truth):
    decisions = np.asarray(decisions).astype(int).ravel()
    truth = np.asarray(truth).astype(int).ravel()
    return float(np.mean(decisions != truth))

def binomial_se(p, n):
    return np.sqrt(p * (1.0 - p) / n)


def pooled_covariance(x0, x1):
    d0 = x0 - x0.mean(axis=0)
    d1 = x1 - x1.mean(axis=0)
    return (d0.T @ d0 + d1.T @ d1) / (x0.shape[0] + x1.shape[0] - 2)

def quadratic_coefficients(mu0, mu1, cov0, cov1):
    inv0 = np.linalg.inv(cov0)
    inv1 = np.linalg.inv(cov1)
    A = (inv0 - inv1) / 2
    b = inv1 @ mu1 - inv0 @ mu0
    c = (mu0 @ inv0 @ mu0 - mu1 @ inv1 @ mu1
         - np.linalg.slogdet(cov1)[1] + np.linalg.slogdet(cov0)[1]) / 2
    return A, b, c


def log_likelihood_ratio(x, mu0, cov0, mu1, cov1):
    A, b, c = quadratic_coefficients(mu0, mu1, cov0, cov1)
    return np.einsum('...i,ij,...j->...', x, A, x) + x @ b + c


def linear_discriminant(x, mu0, mu1, cov):
    w = np.linalg.solve(cov, mu1 - mu0)
    return (x - (mu0 + mu1) / 2) @ w


def estimate_error(scores0, scores1):
    p0 = np.mean(scores0 > 0)
    p1 = np.mean(scores1 <= 0)
    error = (p0 + p1) / 2
    se = np.sqrt(p0 * (1-p0)/len(scores0) + p1*(1-p1)/len(scores1))/2
    return error, se



def estimate_parameters(X0, X1):
    N0 = len(X0)
    N1 = len(X1)

    mu0_hat = np.mean(X0, axis=0)
    mu1_hat = np.mean(X1, axis=0)

    S0 = np.cov(X0, rowvar=False)
    S1 = np.cov(X1, rowvar=False)

    # Pooled covariance
    Sigma_hat = (
        (N0 - 1) * S0 + (N1 - 1) * S1
    ) / (N0 + N1 - 2)

    return mu0_hat, mu1_hat, Sigma_hat


def build_estimated_detector(mu0_hat, mu1_hat, Sigma_hat):

    d = len(mu0_hat)

    # Check whether covariance is singular
    if np.linalg.matrix_rank(Sigma_hat) < d:
        return None, None

    w = np.linalg.solve(
        Sigma_hat, mu1_hat - mu0_hat
    )

    b = -0.5 * (mu1_hat + mu0_hat) @ w

    return w, b


def estimated_test_error(X0_test, X1_test, w, b):

    pred0 = (X0_test @ w + b >= 0).astype(int)
    pred1 = (X1_test @ w + b >= 0).astype(int)

    error0 = np.mean(pred0 != 0)
    error1 = np.mean(pred1 != 1)

    return 0.5 * (error0 + error1)


def training_size_experiment(
    N, mu0, mu1, Sigma,
    X0_test, X1_test, repetitions, rng
):

    errors = []

    for _ in range(repetitions):

        # Generate independent training data
        X0_train = rng.multivariate_normal(
            mu0, Sigma, size=N
        )

        X1_train = rng.multivariate_normal(
            mu1, Sigma, size=N
        )

        # Estimate parameters
        mu0_hat, mu1_hat, Sigma_hat = (
            estimate_parameters(X0_train, X1_train)
        )

        # Build detector
        w, b = build_estimated_detector(
            mu0_hat, mu1_hat, Sigma_hat
        )

        if w is None:
            continue

        # Evaluate using separate test data
        error = estimated_test_error(
            X0_test, X1_test, w, b
        )

        errors.append(error)

    return np.array(errors)


def singularity_experiment(N, d, repetitions, rng):

    mu0 = np.zeros(d)
    mu1 = np.zeros(d)
    mu1[0] = 2

    Sigma = np.eye(d)

    singular_count = 0

    for _ in range(repetitions):

        X0 = rng.multivariate_normal(
            mu0, Sigma, size=N
        )

        X1 = rng.multivariate_normal(
            mu1, Sigma, size=N
        )

        _, _, Sigma_hat = estimate_parameters(X0, X1)

        if np.linalg.matrix_rank(Sigma_hat) < d:
            singular_count += 1

    return singular_count / repetitions