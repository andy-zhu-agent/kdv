"""Tail regressions used by study_learning; historical bodies unchanged."""
import numpy as np

def fit_tail(k, a, kind, width):
    """Fit a terminal window, without access to a true multiplier.

    linear / power: original free-intercept OLS, THEN endpoint anchoring.
    linear_anchor / power_anchor: endpoint is fixed DURING regression.
    The endpoint residual is identically zero in anchored fits.
    """
    k, a = np.asarray(k, dtype=float), np.asarray(a, dtype=float)
    if k.ndim != 1 or a.shape != k.shape or len(k) < 2 or np.any(np.diff(k) <= 0):
        raise ValueError('Use paired, strictly increasing positive wavenumbers.')
    if np.any(k <= 0) or not np.all(np.isfinite(a)):
        raise ValueError('Positive k and finite coefficients required.')
    model = dict(kind=kind, width=width, kc=float(k[-1]), ac=float(a[-1]))
    if kind == 'constant':
        return model
    if not 2 <= width <= len(k):
        raise ValueError('A fitting window needs 2 <= width <= prefix length.')
    x, y = k[-width:], a[-width:]
    if kind.startswith('power') and (a[-1] == 0 or np.any(y * a[-1] <= 0)):
        raise ValueError('Power fitting requires same-sign, nonzero coefficients.')
    if kind == 'linear':
        slope, intercept = np.polyfit(x, y, 1)
        model.update(slope=float(slope), fit_intercept=float(intercept))
    elif kind == 'power':
        exponent, intercept = np.polyfit(np.log(x), np.log(abs(y)), 1)
        model.update(exponent=float(exponent), log_intercept=float(intercept))
    elif kind == 'linear_anchor':
        X, Y = x-k[-1], y-a[-1]
        model['slope'] = float(np.dot(X,Y)/np.dot(X,X))
    elif kind == 'power_anchor':
        X, Y = np.log(x/k[-1]), np.log(abs(y/a[-1]))
        model['exponent'] = float(np.dot(X,Y)/np.dot(X,X))
    else:
        raise ValueError(kind)
    return model

def extrapolate(k, model):
    k = np.asarray(k, dtype=float)
    if model['kind'].startswith('power'):
        return model['ac']*(k/model['kc'])**model['exponent']
    if model['kind'].startswith('linear'):
        return model['ac']+model['slope']*(k-model['kc'])
    return np.full_like(k, model['ac'])
