"""Cross-check the detector CSV with h instead of p_z as a dynamic variable.

Use phase as independent variable, terminate at a specified downstream plane,
and compare to the archived multi-detector Cartesian-time integrations.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[2]
DATA = CODE/"data"/"focused_rr"
sys.path.insert(0, str(CODE/"src"))
from focused_rr import Fields, Laser, Magnet, Units, integrate


def check_events(rows):
    tasks = json.loads((DATA/"detectors_grid.json").read_text())
    checks = []
    for family, case, rr, plane in (
            ("coprop", "plane_uniform", True, 2.),
            ("coprop", "focused_loop", False, .5),
            ("headon", "a60_b-1_d-0.5_cep0.25pi", True, -1.),
            ("headon", "a45_b+1_d+0.5_cep1.25pi", False, -.5)):
        row, = [r for r in rows if r["family"]==family and r["case"]==case
                and r["stage"]=="baseline" and r["rr"]==str(rr)
                and r["event"]=="detector" and float(r["plane_r"])==plane]
        cfg, = [t for t in tasks if t["family"]==family and t["case"]==case
                and t["stage"]=="baseline" and t["rr"]==rr]
        laser = Laser(cfg["a0"], cfg["sigma"], cfg["waist"], cfg["cep"],
                      kind=cfg["laser"], n_polar=cfg["n_polar"], n_azimuth=cfg["n_azimuth"])
        loop = Magnet(cfg["b"], cfg["radius"], kind=cfg["magnet"], n_loop=cfg["n_loop"])
        position = (cfg["impact"]*cfg["waist"],0.,float(row["z_initial"]))
        momentum = (0.,0.,cfg["direction"]*np.sqrt(cfg["gamma"]**2-1))
        result = integrate(Fields(laser,loop),position,momentum,float(row["time_initial"]),
                           float(row["phase"])+20,variable="phase",rr=rr, units=Units(cfg["wavelength_m"]),
                           z_stop=float(row["z_plane"]),rtol=2.5e-12,atol=2.5e-14,
                           max_step=.7 if family=="coprop" else 2.3,samples=3).summary()
        keys = ("time","h","gamma","dh_laser","dh_loop","dh_rr","work_laser","work_rr")
        errors = {k: result[k]-float(row[k]) for k in keys}
        assert max(map(abs, errors.values())) < 2e-7
        checks.append(dict(case=case, rr=rr, plane=plane, phase_minus_time_solver=errors))
    return checks


def audit_rows(rows):
    obs = [r for r in rows if r["event"]=="detector"]
    ok = [r for r in obs if r["status"]=="ok"]
    stats = dict(rows=len(rows),detectors=len(obs),ok=len(ok),
                 min_directed_pz=min(float(r["direction"])*float(r["pz"]) for r in ok),
                 max_plane_residual=max(abs(float(r["z"])-float(r["z_plane"])) for r in ok),
                 crossings=sorted(set(int(r["crossing_count"]) for r in ok)),
                 pz_turn_counts=sorted(set(int(r["turn_count"]) for r in ok)))
    contrast, bracket = [], []
    obs = [r for r in ok if r["stage"]=="refined"]
    for p in (.5,1.,2.,4.,6.,8.):
        co = {r["case"]:r for r in obs if r["family"]=="coprop" and r["rr"]=="True"
              and float(r["plane_r"])==p}
        c = sum((1 if k in ("focused_loop","plane_uniform") else -1)*float(r["h"])
                for k,r in co.items())/float(co["focused_loop"]["h_initial"])
        contrast.append(dict(plane=p,I_h_over_hi=c,
                             E_over_a0={k:float(r["e_laser_over_a0"]) for k,r in co.items()}))
    for p in (0.,-.25,-.5,-1.,-2.,-4.,-5.,-8.):
        grouped = []
        for a in (45,60):
            sample = [r for r in obs if r["family"]=="headon" and float(r["plane_r"])==p
                      and float(r["a0"])==a]
            impulses = [float(r["dh_loop"]) for r in sample]
            grouped.append(dict(a0=a,cases=len(sample), min=min(impulses),max=max(impulses),
                                peak_endpoint_E=max(float(r["e_laser_over_a0"]) for r in sample)))
        bracket.append(dict(plane=p,groups=grouped))
    return dict(stats=stats,coprop=contrast,headon=bracket)


if __name__ == "__main__":
    with (DATA/"detectors_endpoints.csv").open() as f:
        rows=list(csv.DictReader(f))
    results = audit_rows(rows)
    results["phase_integrations"]=check_events(rows)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results["phase_integrations"],indent=2))
