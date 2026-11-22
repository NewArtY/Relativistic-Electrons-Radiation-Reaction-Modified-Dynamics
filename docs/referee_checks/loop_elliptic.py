"""Independent matched-loop field, derivative and trajectory quadrature checks."""
import csv
import json
from math import factorial
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import elliprf, elliprd, eval_gegenbauer

DATA = Path(__file__).resolve().parents[2]/"data"/"focused_rr"


def field(x,y,z,m):
    """Lengths in loop radii, central Bz=1, Cartesian output along last axis."""
    r2 = x*x+y*y
    if m==-1:
        # Carlson symmetric forms are analytic for these complex-step probes.
        r = np.sqrt(r2)
        den = (r+1)**2+z*z
        delta = (r-1)**2+z*z
        mod = 4*r/den
        K = elliprf(0.,1-mod,1.)
        E = K-mod*elliprd(0.,1-mod,1.)/3
        pref = 1/(np.pi*np.sqrt(den))
        radial = pref*z/r2*(E*(1+r2+z*z)/delta-K)
        axial = pref*(K+E*(1-r2-z*z)/delta)
    else:
        # Generate the derivatives with Gegenbauer polynomials instead of the
        # production ODE recurrence. Expand (1+(z+t)^2)^(-3/2) in t.
        length = np.sqrt(1+z*z)
        def deriv(n):
            return factorial(n)*eval_gegenbauer(n,1.5,-z/length)/length**(n+3)
        axial = radial = 0.
        for n in range(m+1):
            a = (-r2/4)**n/factorial(n)**2
            axial += a*deriv(2*n)
            radial -= a*deriv(2*n+1)/(2*n+2)
    return np.stack((x*radial,y*radial,axial), axis=-1)


def check_grid():
    with (DATA/"nearaxis_field.csv").open() as f:
        rows=list(csv.DictReader(f))
    epsilon=1.e-17
    vel=np.array([.36,-.48,.8])
    field_error = directional_error = 0.
    for row in rows:
        p=np.array([float(row["r_over_R"]),0., float(row["z_over_R"])])
        m=int(row["order"])
        actual=field(*p,-1)
        delta=field(*p,m)-actual
        field_error=max(field_error,np.max(np.abs(delta[[0,2]]-
                        np.array([float(row["dBr"]),float(row["dBz"])]))))
        probe=p+1j*epsilon*vel
        ddelta=np.imag(field(*probe,m)-field(*probe,-1))/epsilon
        directional_error=max(directional_error,
                              abs(np.linalg.norm(ddelta)-float(row["directional_error"])))
    assert field_error < 5.e-13 and directional_error < 2.e-12
    return dict(grid_entries=len(rows),max_component_discrepancy=field_error,
                max_directional_discrepancy=directional_error)


def check_orbits():
    out=[]
    for name in ("headon_neg12","headon_neg40","headon_neg160","headon_exterior","coprop"):
        stem=DATA/"nearaxis_orbits"/(name+"_refined")
        if not stem.with_suffix(".npz").exists():
            raise FileNotFoundError(stem.with_suffix(".npz"))
        rows=json.loads(stem.with_suffix(".json").read_text())
        with np.load(stem.with_suffix(".npz")) as track:
            for row in rows:
                if row["status"]!="ok":
                    continue
                m=row["order"]
                data={k:track[f"m{m}/{k}"] for k in ("x","y","z","px","py","gamma","time")}
                R=row["radius"]
                B=row["b"]*field(*(data[c]/R for c in "xyz"),m)
                rate=(data["px"]*B[:,1]-data["py"]*B[:,0])/data["gamma"]
                # Prune nearly coincident samples at the two grid intersections.
                t=data["time"]
                keep=np.r_[True,np.diff(t)>1e-6]
                H=float(CubicSpline(t[keep],rate[keep]).integrate(t[0],t[-1]))
                difference=H-row["fringe"]
                out.append(dict(case=name,order=m,integrated_H=H,
                                absolute_difference=abs(difference),
                                relative_difference=abs(difference/row["fringe"])))
    return out


if __name__=="__main__":
    out=dict(grid=check_grid(),orbits=check_orbits())
    Path(__file__).with_suffix(".json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
