"""Illustrative dynamic completely mixed river reach (CSTR).
State variables: NH4-N [mg N/L], biodegradable oxygen demand B [mg O2/L], DO [mg O2/L].
Flow [m3/day], volume [m3], time [day]. Not a calibrated river model.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

@dataclass(frozen=True)
class RiverParameters:
    volume_m3: float = 40000.
    upstream_flow_m3_day: float = 80000.
    upstream_nh_mgN_L: float = 0.15
    upstream_bod_mgO2_L: float = 2.
    upstream_do_mgO2_L: float = 8.
    do_saturation_mgO2_L: float = 9.
    nitrification_day: float = 0.25
    bod_decay_day: float = 0.35
    reaeration_day: float = 0.9
    oxygen_per_nitrified_n: float = 4.57
    bod_per_biodegradable_cod: float = 0.65

def simulate_river(effluent, params=None, initial=None, substeps=4):
    """Solve river dynamics for piecewise-constant effluent over successive input intervals.

    Required effluent columns: t (days, strictly increasing), Q (m3/day), SNH (mg N/L).
    Provide BOD explicitly in mg O2/L, or SS and XS (mg COD/L) for a
    clearly illustrative COD->BOD conversion. The final input row is held
    for one final interval equal to the preceding interval length.
    """
    p=params or RiverParameters()
    df=effluent.sort_values('t').reset_index(drop=True)
    if len(df)<2: raise ValueError('At least two effluent timestamps are needed')
    if not {'t','Q','SNH'}.issubset(df.columns): raise ValueError('Required: t, Q, SNH')
    if 'BOD' in df:
        bod=df.BOD.to_numpy(float)
    elif {'SS','XS'}.issubset(df.columns):
        bod=p.bod_per_biodegradable_cod*(df.SS.to_numpy(float)+df.XS.to_numpy(float))
    else: raise ValueError('Provide BOD or SS and XS')
    times=df.t.to_numpy(float)
    if np.any(np.diff(times)<=0): raise ValueError('Time must strictly increase')
    q=df.Q.to_numpy(float); nh=df.SNH.to_numpy(float)
    do=df.DO.to_numpy(float) if 'DO' in df else np.zeros(len(df))
    if np.any(~np.isfinite(np.column_stack((q,nh,bod,do)))) or np.any(q<0) or np.any(np.column_stack((nh,bod,do))<0):
        raise ValueError('Effluent inputs must be finite and nonnegative')
    if p.volume_m3<=0 or p.upstream_flow_m3_day<0: raise ValueError('Invalid river hydraulics')
    def mixed(idx):
        qt=p.upstream_flow_m3_day+q[idx]
        if qt<=0: raise ValueError('Total river flow must be positive')
        return np.array([(p.upstream_flow_m3_day*p.upstream_nh_mgN_L+q[idx]*nh[idx])/qt,
                         (p.upstream_flow_m3_day*p.upstream_bod_mgO2_L+q[idx]*bod[idx])/qt,
                         (p.upstream_flow_m3_day*p.upstream_do_mgO2_L+q[idx]*do[idx])/qt])
    y=np.asarray(initial if initial is not None else mixed(0),float)
    if y.shape!=(3,): raise ValueError('Initial state must contain NH4-N, BOD, DO')
    outputs=[(times[0],*y)]
    widths=np.r_[np.diff(times),times[-1]-times[-2]]
    for i,(start,width) in enumerate(zip(times,widths)):
        qt=p.upstream_flow_m3_day+q[i]
        rate=qt/p.volume_m3
        inflow=mixed(i)
        def rhs(t,state):
            n,b,o=state
            nitrification=p.nitrification_day*max(n,0.)
            oxidation=p.bod_decay_day*max(b,0.)
            return [rate*(inflow[0]-n)-nitrification,
                    rate*(inflow[1]-b)-oxidation,
                    rate*(inflow[2]-o)+p.reaeration_day*(p.do_saturation_mgO2_L-o)
                    -p.oxygen_per_nitrified_n*nitrification-oxidation]
        grid=np.linspace(start,start+width,substeps+1)
        sol=solve_ivp(rhs,(start,start+width),y,t_eval=grid,rtol=1e-7,atol=1e-9)
        if not sol.success: raise RuntimeError(sol.message)
        for j in range(1,len(grid)):
            outputs.append((grid[j],*sol.y[:,j]))
        y=sol.y[:,-1]
    return pd.DataFrame(outputs,columns=['t','NH4_N','BOD','DO'])
