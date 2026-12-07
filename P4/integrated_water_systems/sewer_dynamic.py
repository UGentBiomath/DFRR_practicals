"""Conceptual dynamic combined-sewer network: storage, capacity-limited links, CSOs,
conservative ammonium and first-order biodegradable COD, and storm runoff.

Units: time day, volume m3, flow m3/day, concentration mg/L, mass g.
1 m3 * 1 mg/L = 1 g. Subdaily forcing is illustrative, not measured intensity.
An explicit mass-conserving finite-volume update keeps volume nonnegative and
prevents overflowing physical storage. This is NOT a hydraulic Saint-Venant model.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import networkx as nx

@dataclass
class SewerParameters:
    capacities: tuple=(2.0, 2.8, 4.0)  # m3 storage, nodes S1 S2 S3
    outlet_capacities: tuple=(1.6, 2.3, 3.0)  # m3/day, S1->S2, S2->S3, S3->WWTP
    discharge_coefficients: tuple=(1.0, 1.1, 1.0) # day^-1, linear reservoirs
    connected_areas_m2: tuple=(250., 350., 450.)
    runoff_coefficients: tuple=(.65, .7, .75)
    cod_decay_day: float=.12
    initial_fraction: float=.05
    storm_cod_mg_l: float=12.
    storm_nh4_mg_l: float=.3

NODES=('S1','S2','S3')

def sewer_graph(params=None):
    p=params or SewerParameters()
    g=nx.DiGraph()
    for i,node in enumerate(NODES):
        g.add_node(node,storage_capacity_m3=p.capacities[i],area_m2=p.connected_areas_m2[i],cso_outlet=f'CSO_{node}')
    for i,(a,b) in enumerate(zip(NODES,('S2','S3','WWTP'))):
        g.add_edge(a,b,capacity_m3_day=p.outlet_capacities[i],cost=(1.0,1.5,2.0)[i])
    return g

def subdaily_rainfall(daily_mm,steps_per_day=24,profile='storm'):
    """Preserve each day's rainfall depth; create hypothetical hourly distribution."""
    if steps_per_day<2:raise ValueError('steps_per_day must be >= 2')
    daily=np.asarray(daily_mm,float)
    if np.any(~np.isfinite(daily)) or np.any(daily<0):raise ValueError('rainfall must be finite and nonnegative')
    if profile=='uniform':weights=np.ones(steps_per_day)
    elif profile=='storm':
        x=np.arange(steps_per_day);center=int(.6*steps_per_day)
        weights=np.exp(-.5*((x-center)/max(1.,steps_per_day/9))**2)
    elif profile=='two_peaks':
        x=np.arange(steps_per_day)
        weights=np.exp(-.5*((x-.3*steps_per_day)/max(1.,steps_per_day/12))**2)+np.exp(-.5*((x-.75*steps_per_day)/max(1.,steps_per_day/12))**2)
    else:raise ValueError('profile: storm, uniform or two_peaks')
    return np.concatenate([v*weights/weights.sum() for v in daily])

def simulate_dynamic_sewer(rainfall_mm_day,household_flow_m3_day=None,params=None,steps_per_day=24,
                           profile='storm',pipe_upgrades=None,blocked_pipes=(),
                           wastewater_cod_mg_l=180.,wastewater_nh4_mg_l=24.,
                           node_flow_m3_day=None,node_cod_mg_l=None,node_nh4_mg_l=None):
    """Three directed storage nodes; all links discharge by k*V, capped by capacity.
    CSO is excess above physical storage capacity, routed from each node to river.
    Pollutant masses travel with the same fluxes; COD additionally decays.
    Household input may be a scalar or daily array of neighbourhood discharge.
    Returns subdaily node states and aggregated WWTP/CSO flow and loads.
    """
    p=params or SewerParameters()
    daily=np.asarray(rainfall_mm_day,float)
    if daily.ndim!=1 or len(daily)==0:raise ValueError('daily rainfall array required')
    if len(p.capacities)!=3 or len(p.outlet_capacities)!=3:raise ValueError('three nodes required')
    if np.any(np.asarray(p.capacities)<=0) or np.any(np.asarray(p.outlet_capacities)<0):raise ValueError('invalid capacities')
    if household_flow_m3_day is None:household_flow_m3_day=np.full(len(daily),1.2)
    h=np.broadcast_to(np.asarray(household_flow_m3_day,float),(len(daily),))
    if np.any(h<0):raise ValueError('negative household flow')
    dt=1./steps_per_day
    rain=subdaily_rainfall(daily,steps_per_day,profile)
    qh=np.repeat(h,steps_per_day)
    def daily_quality(x):
        a=np.broadcast_to(np.asarray(x,float),(len(daily),))
        if np.any(~np.isfinite(a)) or np.any(a<0): raise ValueError('Invalid wastewater quality')
        return a
    wc=daily_quality(wastewater_cod_mg_l); wn=daily_quality(wastewater_nh4_mg_l)
    hf=h[:,None]*np.array([.45,.35,.20]) if node_flow_m3_day is None else np.asarray(node_flow_m3_day,float)
    hc=np.broadcast_to(wc[:,None],hf.shape) if node_cod_mg_l is None else np.asarray(node_cod_mg_l,float)
    hn=np.broadcast_to(wn[:,None],hf.shape) if node_nh4_mg_l is None else np.asarray(node_nh4_mg_l,float)
    if any(a.shape!=(len(daily),3) or np.any(~np.isfinite(a)) or np.any(a<0) for a in (hf,hc,hn)): raise ValueError('Invalid node forcing')
    if not np.allclose(hf.sum(axis=1),h): raise ValueError('Node flows must sum to household flow')
    cap=np.asarray(p.capacities,float)
    link_cap=np.asarray(p.outlet_capacities,float).copy()
    for idx,addition in (pipe_upgrades or {}).items():link_cap[int(idx)]+=float(addition)
    for idx in blocked_pipes:link_cap[int(idx)]=0.
    if np.any(link_cap<0):raise ValueError('negative upgraded pipe capacity')
    v=cap*p.initial_fraction
    cod=v*90.
    nh=v*12.
    rows=[]
    for step,rain_depth in enumerate(rain):
        # 1. Add external inflows (rain mm per substep; wastewater m3/day).
        runoff=np.asarray(p.connected_areas_m2)*np.asarray(p.runoff_coefficients)*rain_depth/1000.
        d=step//steps_per_day
        household=hf[d]*dt
        inflow=runoff+household
        v+=inflow
        cod+=household*hc[d]+runoff*p.storm_cod_mg_l
        nh+=household*hn[d]+runoff*p.storm_nh4_mg_l
        # 2. Internal conveyance, respecting available volume, flow capacity.
        to_wwtp=0.;wwtp_cod=0.;wwtp_nh=0.
        for i in range(3):
            q=min(link_cap[i],p.discharge_coefficients[i]*v[i])*dt
            q=min(q,v[i])
            c_cod=cod[i]/v[i] if v[i]>0 else 0.
            c_nh=nh[i]/v[i] if v[i]>0 else 0.
            m_cod=q*c_cod;m_nh=q*c_nh
            v[i]-=q;cod[i]-=m_cod;nh[i]-=m_nh
            if i<2:
                v[i+1]+=q;cod[i+1]+=m_cod;nh[i+1]+=m_nh
            else:
                to_wwtp=q;wwtp_cod=m_cod;wwtp_nh=m_nh
        # 3. Physically bounded storage, spill excess to river.
        cso=np.maximum(v-cap,0.)
        cso_cod=np.zeros(3);cso_nh=np.zeros(3)
        for i in range(3):
            if cso[i]>0:
                cso_cod[i]=cod[i]*cso[i]/v[i]
                cso_nh[i]=nh[i]*cso[i]/v[i]
                cod[i]-=cso_cod[i];nh[i]-=cso_nh[i]
                v[i]=cap[i]
        # 4. First-order COD degradation, positive and bounded.
        cod_loss=float(cod.sum()*(1-np.exp(-p.cod_decay_day*dt)))
        cod*=np.exp(-p.cod_decay_day*dt)
        row={'t':(step+1)*dt,'day':step//steps_per_day,'rain_mm_step':rain_depth,
             'Q_to_WWTP_m3':to_wwtp,'COD_to_WWTP_g':wwtp_cod,'NH4_to_WWTP_g':wwtp_nh,
             'Q_CSO_m3':float(cso.sum()),'COD_CSO_g':float(cso_cod.sum()),'NH4_CSO_g':float(cso_nh.sum()),
             'COD_in_g':float((household*hc[d]+runoff*p.storm_cod_mg_l).sum()),'NH4_in_g':float((household*hn[d]+runoff*p.storm_nh4_mg_l).sum()),'COD_decay_g':cod_loss,
             'Q_runoff_m3':float(runoff.sum()),'Q_household_m3':float(household.sum())}
        for i,node in enumerate(NODES):
            row[f'V_{node}_m3']=v[i];row[f'Q_CSO_{node}_m3']=cso[i]
            row[f'COD_{node}_g']=cod[i];row[f'NH4_{node}_g']=nh[i]
        rows.append(row)
    return pd.DataFrame(rows)

def daily_sewer_outputs(frame):
    """Aggregate interval volumes/loads; convert to daily-average m3/day, mg/L."""
    agg={c:'sum' for c in frame if c.startswith(('Q_','COD_to_','NH4_to_','COD_CSO','NH4_CSO')) and c!='Q_household_m3'}
    agg['Q_household_m3']='sum'
    agg.update({f'V_{node}_m3':'last' for node in NODES})
    out=frame.groupby('day',as_index=False).agg(agg)
    out['Q_to_WWTP']=out.Q_to_WWTP_m3
    out['Q_CSO']=out.Q_CSO_m3
    out['Q_total_in']=out.Q_household_m3+out.Q_runoff_m3
    out['cso_fraction']=np.divide(out.Q_CSO,out.Q_total_in,out=np.zeros(len(out)),where=out.Q_total_in>0)
    for target,flow,nh,cod in [('WWTP','Q_to_WWTP_m3','NH4_to_WWTP_g','COD_to_WWTP_g'),('CSO','Q_CSO_m3','NH4_CSO_g','COD_CSO_g')]:
        out[f'SNH_{target}']=np.divide(out[nh],out[flow],out=np.zeros(len(out)),where=out[flow]>0)
        out[f'COD_{target}']=np.divide(out[cod],out[flow],out=np.zeros(len(out)),where=out[flow]>0)
    return out
