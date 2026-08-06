"""Physics-Informed Neural Network with the Landau-Lifshitz residual (Section 7).

A lightweight, dependency-free (pure NumPy) reference implementation of the
PINN-LL architecture of the manuscript: a 4 x 64 tanh MLP with Fourier-feature
input encoding, trained by a two-parameter ``(a0, eps_rad)`` curriculum (Eq. 39).
The time derivative ``dtheta/dt`` in the physics residual is evaluated by a
central finite difference, which keeps the back-propagation first-order and
avoids a heavy autodiff dependency while remaining faithful to Eqs. (40)-(43).

The full production benchmarks quoted in Table 6 were obtained with the
GPU/PyTorch implementation (Appendix C); this module reproduces the same
qualitative result -- PINN-LL restores physical consistency in the RD regime
where the classical PINN-L fails -- at laptop cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rapidity import alpha_from_saturation, solve_rapidity


# --------------------------------------------------------------------------- #
#  Network
# --------------------------------------------------------------------------- #
def fourier_features(t: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Map time to ``[cos(2 pi B t), sin(2 pi B t)]`` (Fourier encoding)."""
    arg = 2.0 * np.pi * np.outer(t, B)
    return np.concatenate([np.cos(arg), np.sin(arg)], axis=1)


def _init_params(layer_sizes, rng):
    params = []
    for nin, nout in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.standard_normal((nin, nout)) * np.sqrt(1.0 / nin)
        b = np.zeros(nout)
        params.append([W, b])
    return params


def _forward(params, X):
    """Forward pass; returns output (N,) and a cache for weighted back-prop."""
    a = X
    cache = [a]
    n = len(params)
    for i, (W, b) in enumerate(params):
        z = a @ W + b
        if i < n - 1:
            a = np.tanh(z)
        else:
            a = z
        cache.append(a)
    return a[:, 0], cache


def _backward_weighted(params, cache, w):
    """Return sum_n w_n * d(out_n)/d(params) as a list of [dW, db]."""
    grads = [None] * len(params)
    n = len(params)
    delta = w[:, None]                      # dL/d(output), shape (N,1)
    for i in reversed(range(n)):
        a_prev = cache[i]
        a_cur = cache[i + 1]
        if i < n - 1:
            delta = delta * (1.0 - a_cur ** 2)   # tanh'
        dW = a_prev.T @ delta
        db = delta.sum(axis=0)
        grads[i] = [dW, db]
        delta = delta @ params[i][0].T
    return grads


def _axpy(acc, grads, scale):
    if acc is None:
        return [[scale * g[0], scale * g[1]] for g in grads]
    for a, g in zip(acc, grads):
        a[0] += scale * g[0]
        a[1] += scale * g[1]
    return acc


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
@dataclass
class PINNResult:
    history: dict = field(default_factory=dict)        # arrays keyed by name
    stage_iters: list = field(default_factory=list)    # cumulative stage ends
    stage_err: dict = field(default_factory=dict)      # error vs reference
    theta_pred: np.ndarray | None = None
    t: np.ndarray | None = None
    net: object | None = None          # the trained network (timing benchmarks)


class PINN:
    """4 x 64 tanh PINN for the rapidity equation (Eq. 28)."""

    def __init__(self, n_freq=16, width=64, depth=4, t_max=20.0, seed=0):
        self.rng = np.random.default_rng(seed)
        self.t_max = t_max
        # log-uniform frequencies between the envelope rate and the carrier
        self.B = np.logspace(-1.0, 0.3, n_freq)
        din = 2 * n_freq
        sizes = [din] + [width] * depth + [1]
        self.params = _init_params(sizes, self.rng)

    def features(self, t):
        return fourier_features(t / self.t_max, self.B)

    def predict(self, t):
        y, _ = _forward(self.params, self.features(np.atleast_1d(t)))
        return y

    # -- optimiser -------------------------------------------------------- #
    def _adam_init(self):
        self._m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in self.params]
        self._v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in self.params]
        self._step = 0

    def _adam_apply(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8, clip=5.0):
        self._step += 1
        # global-norm gradient clipping -- essential for the stiff LL residual
        gnorm = np.sqrt(sum(float(np.sum(g[k] ** 2)) for g in grads for k in (0, 1)))
        scale = clip / gnorm if gnorm > clip else 1.0
        for p, m, v, g in zip(self.params, self._m, self._v, grads):
            for k in (0, 1):
                gk = g[k] * scale
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk ** 2
                mhat = m[k] / (1 - b1 ** self._step)
                vhat = v[k] / (1 - b2 ** self._step)
                p[k] -= lr * mhat / (np.sqrt(vhat) + eps)

    # -- losses ----------------------------------------------------------- #
    def _physics_grad(self, t_col, alpha, eps0, with_ll, h=1e-2):
        """Gradient and value of the physics residual loss (Eqs. 41-42).

        The LL term is the quadratic-normalisation damping of Eq. (13),
        ``eps0 sinh^3 theta cosh theta`` (referee 2, comment 1); the submitted
        version used ``eps_rad sinh theta cosh theta``, one power of
        ``sinh theta`` weaker.
        """
        Xp, X0, Xm = (self.features(t_col + h), self.features(t_col),
                      self.features(t_col - h))
        yp, cp = _forward(self.params, Xp)
        y0, c0 = _forward(self.params, X0)
        ym, cm = _forward(self.params, Xm)
        dtheta = (yp - ym) / (2 * h)
        # Clamp the argument of the hyperbolic terms to keep the stiff LL
        # residual finite if the network transiently predicts a large rapidity.
        # The bound is tighter than before because the damping now grows as
        # sinh^3 rather than sinh; theta* = 5.00, so 8 leaves ample headroom.
        yc = np.clip(y0, -3.0, 8.0)
        sh, ch = np.sinh(yc), np.cosh(yc)
        drive = alpha * np.tanh(yc)
        rhs = drive - eps0 * sh ** 3 * ch if with_ll else drive
        r = dtheta - rhs
        N = len(t_col)
        loss = float(np.mean(r ** 2))
        # dF/dtheta
        if with_ll:
            dF = alpha / ch ** 2 - eps0 * (3.0 * sh ** 2 * ch ** 2 + sh ** 4)
        else:
            dF = alpha / ch ** 2
        c = 2.0 * r / N
        grads = _axpy(None, _backward_weighted(self.params, cp, c / (2 * h)), 1.0)
        grads = _axpy(grads, _backward_weighted(self.params, cm, -c / (2 * h)), 1.0)
        grads = _axpy(grads, _backward_weighted(self.params, c0, -c * dF), 1.0)
        return loss, grads

    def _data_grad(self, t_data, theta_data):
        X = self.features(t_data)
        y, c = _forward(self.params, X)
        N = len(t_data)
        r = y - theta_data
        loss = float(np.mean(r ** 2))
        grads = _backward_weighted(self.params, c, 2.0 * r / N)
        return loss, grads


def _reference(alpha, eps, t_max, n=400):
    t, th = solve_rapidity(alpha, eps, t_max=t_max, n_eval=n, with_ll=True)
    return t, th


def train_curriculum(gamma_sat, eps_target, *, with_ll=True, seed=0,
                     iters=(1200, 1200, 1200, 1500), lr=2e-3, n_col=500,
                     n_data=25, t_max=120.0) -> PINNResult:
    """Four-stage ``(a0, eps_rad)`` curriculum (Section 7.2).

    ``with_ll=False`` reproduces the classical PINN-L baseline (the LL term is
    never activated in the physics residual), which fails to capture the
    attractor in the radiation-dominated regime.
    """
    alpha_target = alpha_from_saturation(gamma_sat, eps_target)
    net = PINN(t_max=t_max, seed=seed)
    net._adam_init()

    # Full-physics reference trajectory (DOP853) -- the ground truth.
    t_ref, th_ref = _reference(alpha_target, eps_target, t_max)
    t_col = np.linspace(0.3, t_max - 0.3, n_col)
    # Data anchors the rise and early plateau (t < 0.4 t_max), pinning the
    # network to the true attractor where the reference is defined and
    # preventing collapse to the trivial theta=0 fixed point.  The data-free
    # tail (t > 0.4 t_max) is governed purely by the physics residual: PINN-LL
    # holds the attractor, whereas PINN-L (classical physics) runs away -- the
    # behaviour that distinguishes the two architectures.
    t_data = np.linspace(0.0, 0.40 * t_max, n_data)
    th_data = np.interp(t_data, t_ref, th_ref)

    hist = {"iter": [], "L_total": [], "L_data": [], "L_phys": [], "L_inv": []}
    stage_iters, stage_err = [], {}
    git = 0

    # alpha ramp (stage II), eps ramp (stage III)
    a_ramp = np.linspace(0.05 * alpha_target, alpha_target, iters[1])
    # Four decades of ramp below the target, independent of its magnitude
    # (eps0 = 1.18e-8 is much smaller than the old linear eps_rad ~ 1e-5).
    e_ramp = np.logspace(np.log10(eps_target) - 4.0, np.log10(eps_target),
                         iters[2])

    def err_vs_ref():
        pred = net.predict(t_ref)
        return float(np.max(np.abs(pred - th_ref)))

    for stage in range(4):
        for k in range(iters[stage]):
            # Data anchors the initial condition early; the physics residual is
            # made to dominate in later stages so the *physics* (classical vs
            # LL) determines the converged trajectory -- this is what exposes the
            # failure of PINN-L in the stiff RD regime.
            if stage == 0:        # classical, small drive, data-led
                alpha, eps, w_data = 0.05 * alpha_target, 0.0, 1.0
                use_ll = False
            elif stage == 1:      # ramp a0
                alpha, eps, w_data = a_ramp[k], 0.0, 0.6
                use_ll = False
            elif stage == 2:      # ramp eps (switch LL on)
                alpha = alpha_target
                eps = e_ramp[k] if with_ll else 0.0
                use_ll = with_ll
                w_data = 0.5
            else:                 # full fine-tune
                alpha, eps = alpha_target, (eps_target if with_ll else 0.0)
                use_ll = with_ll
                w_data = 0.4

            Ld, gd = net._data_grad(t_data, th_data)
            Lp, gp = net._physics_grad(t_col, alpha, eps, use_ll)
            grads = _axpy(None, gd, w_data)
            grads = _axpy(grads, gp, 1.0)
            stage_lr = {0: lr, 1: lr, 2: 0.5 * lr, 3: 0.25 * lr}[stage]
            net._adam_apply(grads, stage_lr)

            # invariant/energy-balance proxy: residual against the FULL physics
            Linv, _ = net._physics_grad(t_col, alpha_target, eps_target, True)
            hist["iter"].append(git)
            hist["L_total"].append(w_data * Ld + Lp)
            hist["L_data"].append(Ld)
            hist["L_phys"].append(Lp)
            hist["L_inv"].append(Linv)
            git += 1
        stage_iters.append(git)
        stage_err[stage] = err_vs_ref()

    res = PINNResult(history={k: np.asarray(v) for k, v in hist.items()},
                     stage_iters=stage_iters, stage_err=stage_err,
                     theta_pred=net.predict(t_ref), t=t_ref, net=net)
    return res
