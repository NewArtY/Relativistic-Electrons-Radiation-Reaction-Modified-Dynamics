"""Independent frequency-domain checks of the centered Gaussian sign boundary.

Run with Python 3 plus NumPy and SciPy. No production calculation is imported.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre


@lru_cache(None)
def gauss(n):
    return roots_legendre(n)


def grid(end, scale, n):
    x, weights = gauss(n)
    knots = [0.0, min(end, scale)]
    while knots[-1] < end:
        knots.append(min(end, knots[-1] * 2))
    lo, hi = np.array(knots[:-1]), np.array(knots[1:])
    width = (hi-lo)[:, None]/2
    return ((lo+hi)[:, None]/2 + width*x).ravel(), (width*weights).ravel()


def parseval(alpha, sigma, W=None, order=40):
    """omega = physical frequency times W^2/2. Limiting variables omit c, W."""
    beta = 1 if W is None else 1 - 2*alpha/W**2
    smax = 44 if W is None else min(W**2/2, 44.)
    s, ws = grid(smax, min(alpha, .5), order)
    nu = alpha + beta*s
    weights = np.exp(-s)*ws
    if W is None:
        polar_force = weights
    else:
        x = 2*s/W**2
        c = x**2/2 + 2*alpha*(1-x)/W**2
        norm = np.sum(weights*(1+(1-x)**2)/2)
        polar_force = c*weights/norm
    # Fourier transform of -F'(nu*T) is proportional to
    # omega/nu^2 times exp[-sigma^2(omega/nu-1)^2/2].
    # Integrate its *amplitude* over directions before squaring.
    fmax = (alpha+beta*smax)*(1+10/sigma)
    freq, wf = grid(fmax, min(alpha, .5), order+8)
    freq, wf = np.r_[-freq, freq], np.tile(wf, 2)
    polar = np.column_stack((polar_force/nu**2,
                             polar_force*(1+beta)*s/nu**3))
    loss = feedback = 0.0
    for chunk in np.array_split(np.arange(len(freq)), max(1, len(freq)//128)):
        f = freq[chunk, None]
        block = f*np.exp(-(.5*sigma**2)*(f/nu - 1)**2)
        a, b = (block @ polar).T
        loss += np.dot(wf[chunk], a*a)
        feedback += np.dot(wf[chunk], a*b)
    ratio = float(feedback/loss)
    if W is None:
        return ratio
    cd = float(sigma**2*W**2/(2*(1+beta))*loss)
    return dict(ratio=ratio, C_D=cd, C_fb=cd*ratio)


def alpha_for(W, g):
    beta = np.sqrt((1-1/g)*(1+1/g))
    return W**2/(2*g*g*(1+beta))


def run():
    checks = {"scaled": [], "finite": [], "example_coefficients": [], "endpoint": []}
    # Diagonal-line weak limit with the Gaussian diagonal mass integrated out.
    # Integrate in t, not via a tabulated exponential integral.
    diagonal=lambda a: 4*quad(lambda t: np.exp(-2*t)*t/(a+t), 0, np.inf,
                               epsabs=1e-14, epsrel=1e-13)[0]
    long_root=brentq(lambda a: diagonal(a)-1,.2,.5,xtol=5e-15)
    checks["diagonal_long_pulse"]=dict(alpha=long_root,slope=.5/np.sqrt(long_root))
    for sigma in (2, 4, 8, 16):
        alphas = [brentq(lambda a: parseval(a, sigma, order=order)-1, .23, .46,
                         xtol=5e-15) for order in (36, 48)]
        checks["scaled"].append(dict(sigma=sigma, alpha=alphas[1],
                                     change=alphas[1]-alphas[0], slope=.5/np.sqrt(alphas[1])))
    for W, sigma in ((2, 16), (3, 4), (24, 8), (96, 16)):
        roots = [brentq(lambda g: parseval(alpha_for(W,g), sigma, W, order)["ratio"]-1,
                        max(1,.55*W), 1.05*W, xtol=6e-14) for order in (36,48)]
        checks["finite"].append(dict(W=W, sigma=sigma, root=roots[1], change=roots[1]-roots[0]))
    for g in (2, 2.5):
        checks["example_coefficients"].append(dict(gamma=g, **parseval(alpha_for(3,g),4,3)))
    for g in (1, 10, 100, 1000):
        checks["endpoint"].append(dict(gamma=g, **parseval(alpha_for(3,g),4,3)))
    return checks


if __name__ == "__main__":
    output = json.dumps(run(), indent=2)
    Path(__file__).with_suffix(".json").write_text(output+"\n", encoding="utf-8")
    print(output)
