"""Independent endpoint, symmetry, and zero-field radiation coefficient checks."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.special import ellipe, ellipk, roots_legendre

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from focused_rr import Fields, Laser, Magnet


def refbeam(phase, xyz, v, case, nmu, naz):
    """Integrate the cone using a rotated azimuth mesh and direct complex waves."""
    x, y, z = xyz
    w, sigma = case["waist"], case["sigma"]
    q, u = roots_legendre(nmu)
    lim = min(48, w**2 / 2)
    s = (q+1)*lim/2
    mu = 1-2*s/w**2
    if case.get("laser") == "plane":
        mu, u, s = np.ones(1), np.ones(1), np.zeros(1)
    st = np.sqrt(1-mu*mu)[:, None]
    az = (np.arange(naz)+.351)*2*np.pi/naz + np.arctan2(y, x)
    nx, ny = st*np.cos(az), st*np.sin(az)
    ax = nx + 1j*ny
    c = np.array([1-nx*ax, 1j-ny*ax, -mu[:, None]*ax])
    m = np.broadcast_arrays(-1j*mu[:, None], mu[:, None], 1j*nx-ny)
    eta = phase+(1-mu[:, None])*z-x*nx-y*ny
    envelope = np.exp(-eta**2/(2*sigma**2) - 1j*eta + 1j*case["cep"])
    a = (eta/sigma**2+1j)
    t = u*np.exp(-s)
    t *= case["a0"] / (naz*np.dot(t,(1+mu**2)/2))
    ray = (1-(nx*v[0]+ny*v[1]+mu[:, None]*v[2]))
    coef = t[:, None]*envelope
    ell = a*coef
    dell = (1/sigma**2-a*a)*ray*coef
    return np.array([(np.asarray(vec)*fac).real.sum(axis=(1,2))
                     for vec,fac in ((c,ell),(m,ell),(c,dell),(m,dell))])


def elliptic(x, y, z, b, r):
    rho = np.hypot(x,y)
    if rho == 0:
        return np.array([0, 0, b*(1+(z/r)**2)**-1.5])
    rp = np.hypot(r+rho, z)
    rm2 = (r-rho)**2+z*z
    k2 = 4*r*rho/rp**2
    K, E = ellipk(k2), ellipe(k2)
    c = b*r/(np.pi*rp)
    br = c*z/rho*(E*(r*r+rho*rho+z*z)/rm2-K)
    return np.array([br*x/rho,br*y/rho,c*(K+E*(r*r-rho*rho-z*z)/rm2)])


def loss_coefficient():
    ga, sigma, w = 2., 8., 24.
    beta = np.sqrt(1-1/ga**2)
    # Independent full-hemisphere quadrature. Gaussian time integral done analytically.
    q, v = roots_legendre(144)
    s = (q+1)*w*w / 4
    mu = 1-2*s/w**2
    e = (1+mu*mu)/2
    weights = v*np.exp(-s)
    coeff = weights*(e-beta*mu) / np.dot(weights,e)
    nu = 1-beta*mu
    a, b = nu[:, None], nu[None, :]
    t = a*a+b*b
    r = a*b/t
    integral = (np.sqrt(2*np.pi)*sigma/np.sqrt(t)
                * np.exp(-sigma**2*(a-b)**2/(2*t))*r*(1+1/sigma**2+2*r))
    return (1-beta)*ga**2*(coeff @ integral @ coeff)


def magnetized_coefficient():
    """Solve the scalar Larmor-frame oscillator and integrate budgets afterwards."""
    ga, sigma, w, radius, bound = 2., 8., 24., 240., 800.
    beta = np.sqrt(1-ga**-2)
    b = ga*(1-beta)
    s, weights = roots_legendre(96)
    s = (s+1)*24
    mu = 1-2*s/w**2
    weights *= np.exp(-s)
    weight_e = (1+mu*mu)/2
    weights /= np.dot(weights,weight_e)
    nu = 1-beta*mu

    def waves(t):
        eta = nu*np.asarray(t)[...,None]
        fp = np.exp(-eta**2/(2*sigma**2)+1j*eta)
        s1 = eta/sigma**2-1j
        l = s1*fp
        lp = (1/sigma**2-s1*s1)*fp
        e = np.sum(l*weights*weight_e,axis=-1)
        f = -np.sum(l*weights*(weight_e-beta*mu),axis=-1)
        d = np.sum(l*weights*(1-mu)**2/2,axis=-1)
        grad = np.sum(lp.conj()*weights*mu*(1-mu**2)/2,axis=-1)
        return e, f, d, grad

    def larmor(t):
        # An additive constant in the rotation is arbitrary for zero initial data.
        den = 1+(beta*t/radius)**2
        return np.exp(.5j*b*t/(ga*np.sqrt(den))), b/(ga*den**1.5)

    def oscillator(t, y):
        rotation, omega = larmor(t)
        return y[1], waves(t)[1]*rotation.conjugate()/ga - (omega/2)**2*y[0]

    ts = np.linspace(-bound,bound,8001)
    sol = solve_ivp(oscillator,(-bound,bound),np.zeros(2,dtype=complex),
                    t_eval=ts,method="DOP853",rtol=3e-12,atol=2e-14,max_step=3.)
    if not sol.success:
        raise ArithmeticError(sol.message)
    rot, om = larmor(ts)
    disp = rot*sol.y[0]
    vel = rot*sol.y[1]+.5j*om*disp
    omprime = -3*om*beta**2*ts/(radius**2+(beta*ts)**2)
    e,f,d,g = waves(ts)
    accel = f+1j*ga*(om*vel+omprime*disp/2)
    ez = np.real(disp*g)
    brad = -ga*omprime*disp/(2*beta)
    rates = [(1-beta)*ez-np.real(vel.conj()*d), np.imag(vel.conj()*brad),
             (1-beta)*ga**2*abs(accel)**2, -np.real(vel.conj()*e)-beta*ez]
    return dict(zip(("dh_laser","dh_loop","loss_over_epsilon","work_laser"),
                    (float(simpson(k,x=ts)) for k in rates)))


def main():
    folder = root / "data" / "focused_rr"
    configs = {c["case"]: c for c in json.loads((folder/"grid.json").read_text())["production"]}
    maxima = defaultdict(lambda: (-1., ""))
    def register(key, val, label):
        if val > maxima[key][0]:
            maxima[key] = (float(val), label)
    with (folder/"scan.csv").open() as source:
        records = [r for r in csv.DictReader(source) if r["rr"] == "True" and r["status"]=="ok"]
    for r in records:
        cfg = configs[r["case"]]
        getvec = lambda *names: np.array([float(r[n]) for n in names])
        phase = float(r["phase"])
        xyz = getvec("x","y","z")
        gamma_final = float(r.get("gamma_final") or r["gamma"])
        v = getvec("px","py","pz") / gamma_final
        f = Fields(Laser(cfg["a0"], cfg["sigma"], cfg["waist"], cfg["cep"],
                         n_polar=cfg["n_polar"], n_azimuth=cfg["n_azimuth"],
                         kind=cfg.get("laser","focused")),
                   Magnet(cfg["b"],cfg["radius"],kind=cfg.get("magnet","loop"),n_loop=cfg["n_loop"]))
        el, bl, bm, del_, dbl, dbm = f.evaluate(phase,xyz,v)
        hi = refbeam(phase,xyz,v,cfg,144,160)
        err = np.linalg.norm(hi - np.array([el,bl,del_,dbl]),axis=-1)
        for key, val in zip(("E","B","DE","DB"),err):
            register(key+" divided by a0",val/cfg["a0"],r["case"])
        if f.magnet.kind == "loop" and cfg["b"]:
            analytic = lambda step: elliptic(*(xyz+step*v),cfg["b"],cfg["radius"])
            register("loop B divided by abs b",np.linalg.norm(bm-analytic(0.))/abs(cfg["b"]),r["case"])
            d = .0005*cfg["radius"]
            deriv = (-analytic(2*d)+8*analytic(d)-8*analytic(-d)+analytic(-2*d))/(12*d)
            register("loop DB divided by abs b/R",np.linalg.norm(dbm-deriv)*cfg["radius"]/abs(cfg["b"]),r["case"])
    report = dict(valid_LL_endpoints=len(records), endpoint_maxima=dict(maxima),
                  unmagnetized_axial_full_exposure_CD=loss_coefficient(),
                  magnetized_axial_larmor_frame=magnetized_coefficient())
    destination = Path(__file__).with_name("reviewer_field_checks.json")
    destination.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
