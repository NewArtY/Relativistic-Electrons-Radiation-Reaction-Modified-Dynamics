"""Direct epsilon sensitivity on the nonlinear, unmagnetized Lorentz orbit.

State is (r, p, d_epsilon r, d_epsilon p, projected loss integral) at epsilon=0.
Opt-in validation for the two weak-feedback examples.
"""
import json
import sys
from math import cos, exp, sin, sqrt
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

CODE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(CODE/"src"))
from focused_rr.fields import Laser


@njit
def response(T,y,modes,variance):
    r,p,dr,dp=y[:3],y[3:6],y[6:9],y[9:12]
    gamma=sqrt(1+np.dot(p,p))
    beta=p/gamma
    dbeta=(dp-beta*np.dot(beta,dp))/gamma
    # Independently form the fields, their material derivatives and their
    # spatial variations at fixed T in the direction d_epsilon r.
    E=np.zeros(3)
    B=np.zeros(3)
    DE=np.zeros(3)
    DB=np.zeros(3)
    dE=np.zeros(3)
    dB=np.zeros(3)
    for ray in modes:
        n=ray[:3]
        eta=T-np.dot(n,r)
        u=eta/variance
        env=exp(-.5*eta*u)*complex(cos(eta),-sin(eta))
        wave=(u+1j)*env
        slope=(1/variance-(u+1j)**2)*env
        adv=1-np.dot(n,beta)
        spatial=-np.dot(n,dr)
        for i in range(3):
            e=complex(ray[3+i],ray[6+i])
            b=complex(ray[9+i],ray[12+i])
            E[i]+=(wave*e).real
            B[i]+=(wave*b).real
            e1=(slope*e).real
            b1=(slope*b).real
            DE[i]+=e1*adv
            DB[i]+=b1*adv
            dE[i]+=e1*spatial
            dB[i]+=b1*spatial
    force=E+np.cross(beta,B)
    vE=np.dot(beta,E)
    Q=gamma**2*(np.dot(force,force)-vE*vE)
    source=-gamma*(DE+np.cross(beta,DB))+np.cross(force,B)+vE*E-Q*beta
    out=np.empty(13)
    out[:3]=beta
    out[3:6]=-force
    out[6:9]=dbeta
    out[9:12]=source-dE-np.cross(dbeta,B)-np.cross(beta,dB)
    out[12]=Q*(1-beta[2])
    return out


def tangent(gamma):
    W,sigma,a0=3.,4.,.025
    bound=9*sigma/(1-np.sqrt(1-gamma**-2))
    pz=np.sqrt(gamma**2-1)
    y=np.zeros(13)
    y[2]=-bound*pz/gamma
    y[5]=pz
    # Production uses 160x12; the first tangent check independently changes
    # the angular and time grids. The second probes a tighter ODE/field grid.
    results=[]
    for polar,azimuth,step in ((56,8,1.8),(96,12,1.1)):
        modes=Laser(a0,sigma,W,n_polar=polar,n_azimuth=azimuth).modes()
        sol=solve_ivp(response,(-bound,bound),y,args=(modes,sigma**2),method="DOP853",
                      rtol=2e-12,atol=2e-15,t_eval=[bound],max_step=step)
        assert sol.success
        result=sol.y[:,-1]
        p=result[3:6]
        beta=p/np.sqrt(1+p@p)
        net=(beta@result[9:12]-result[11])/a0**2
        loss=result[12]/a0**2
        results.append(dict(polar=polar,azimuth=azimuth,max_step=step,
                            net=float(net),direct=float(loss),ratio=float(1+net/loss)))
    return dict(gamma=gamma,a0=a0,W=W,sigma=sigma,results=results)


if __name__=="__main__":
    results=[tangent(gamma) for gamma in (2.,2.5)]
    Path(__file__).with_suffix(".json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))
