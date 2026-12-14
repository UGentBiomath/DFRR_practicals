"""Daily event-driven wrapper around the original household equations and controls.
All volumes m3; rates m3/day; concentration in original generic units.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from .household_core import (initialize_parameters, mass_balance, flowrates_from_RW,
                             purge_pgw_tank, refill_rw_tank)

@dataclass
class HouseholdConfig:
    roof_area: float = 40.
    decentralized: bool = True
    rw_capacity: float = 10.
    bw_capacity: float = 0.7  # teaching override; original capacity is 10 m3
    empty_fraction: float = 1.
    phase: int = 0
    initial_rw_fraction: float = 1.
    ro_recovery: float = .8
    ro_rejection: float = .99


def simulate_household(days=30, config=None, rainfall_mm_day=None, ro_callback=None):
    """Return daily household records. Threshold-based BW emptying; event is sewer discharge.

    Rainwater emergency refill is treated as EXTERNAL potable supply, not free water.
    Generic pollutant is a chloride-like indicator, NOT COD or nitrogen.
    """
    c = config or HouseholdConfig()
    p = initialize_parameters(c.roof_area, max(1, int(np.ceil(days/30))))
    p['RW_capacity'] = c.rw_capacity
    p['BW_capacity'] = c.bw_capacity
    p['BW_emptying_threshold'] = .95*c.bw_capacity
    p['RO_rec'], p['RO_rem'] = c.ro_recovery, c.ro_rejection
    # Original input constants; use reproducible synthetic daily rain if absent.
    rain = np.asarray(rainfall_mm_day if rainfall_mm_day is not None else
                      2 + 4*(1+np.sin(np.arange(days)*2*np.pi/9))/2, dtype=float)
    if len(rain) < days: raise ValueError('Rainfall must cover all days')
    harvested = rain[:days] * c.roof_area * p['Raincf'] / 1000
    garden = np.full(days, .015)
    y = np.asarray(p['initial_conditions'],float)
    y[0] = c.rw_capacity*c.initial_rw_fraction
    p['PURGE']=0.
    records=[]
    for d in range(days):
        # Each daily row records the end-of-day state and transfers during that day.
        if not c.decentralized:
            # Reference household: potable utility supplies use, wastewater discharged daily.
            q_bw=p['Q_TL']; q_gw=p['Q_GW_Prod']
            records.append(dict(day=d,RW=0.,PW=0.,PGW=0.,BW=0.,C_PGW=0.,
                bw_to_sewer=q_bw,grey_to_sewer=q_gw,purge_to_sewer=0.,
                ro_reject_to_sewer=0.,overflow_to_sewer=0.,
                potable_import=p['Q_P_WUse']+p['Q_GW_Use'],rain_harvested=0.,
                shortage=0.,ro_feed=0.,ro_recovery=0.,generic_to_sewer=0.,decentralized=False,refill_event=0))
            continue
        flows=flowrates_from_RW(y[1],y[0],y[2],p['PW_capacity'],p['PGW_capacity'],p['lvl_of_PW'],d==0)
        # Original initial flow guess can exceed available rain; enforce daily feasible feed.
        available=max(0.,y[0]+harvested[d])
        garden_served=min(garden[d],available)
        garden_shortage=garden[d]-garden_served
        feed_total=min(sum(flows), max(0.,available-garden_served))
        if sum(flows)>0: flows=[f*feed_total/sum(flows) for f in flows]
        if ro_callback and feed_total>0:
            rec,rej=ro_callback(feed_total, p['RWCONT'])
            if not (0<=rec<=1 and 0<=rej<=1): raise ValueError('Invalid RO fractions')
            p['RO_rec'],p['RO_rem']=rec,rej
        ro={'RO_rec':p['RO_rec'],'RO_rem':p['RO_rem']}
        # Freeze daily forcing and use the source mass_balance ODE.
        rhs=lambda t,z: mass_balance(t,z,flows,ro,np.array([harvested[d]]),np.array([garden_served]),p,False)
        sol=solve_ivp(rhs,(0,1),y,rtol=1e-6,atol=1e-8)
        if not sol.success: raise RuntimeError(sol.message)
        y=sol.y[:,-1].copy()
        # Record event transfers BEFORE resetting tank levels.
        overflow=max(y[0]-p['RW_capacity'],0.);y[0]=min(y[0],p['RW_capacity'])
        # Original redistribution RW -> PW -> PGW; excess PGW leaves system.
        y[1]+=overflow
        pw_excess=max(y[1]-p['PW_capacity'],0.);y[1]=min(y[1],p['PW_capacity']);y[2]+=pw_excess
        pgw_excess=max(y[2]-p['PGW_capacity'],0.);y[2]=min(y[2],p['PGW_capacity'])
        purge=min(max(y[2],0.),p['max_PURGE_rate']) if y[4]>p['C_PGW_limit'] else 0.
        y[2]-=purge
        bw_discharge=0.
        if y[3]>=p['BW_emptying_threshold']:
            bw_discharge=max(0.,y[3])*c.empty_fraction
            y[3]-=bw_discharge
        # Original refill rule interpreted as externally imported water.
        rw_import=0.
        if y[0]<.05*p['RW_capacity']:
            # Original function returns remaining capacity, not target volume.
            rw_import=max(0.,p['RW_capacity']-y[0]);y[0]+=rw_import
        # Negative tank states represent unmet demand, not physically negative water.
        shortage=max(-y[1],0.)+max(-y[2],0.)+garden_shortage
        y[:4]=np.maximum(y[:4],0.)
        # Reject already enters BW via original ODE; do not double-count in sewer.
        records.append(dict(day=d,RW=y[0],PW=y[1],PGW=y[2],BW=y[3],C_PGW=y[4],
            bw_to_sewer=bw_discharge,grey_to_sewer=0.,purge_to_sewer=purge,
            ro_reject_to_sewer=0.,overflow_to_sewer=pgw_excess,
            potable_import=rw_import,rain_harvested=harvested[d],shortage=shortage,
            ro_feed=feed_total,ro_recovery=p['RO_rec'],generic_to_sewer=purge*y[4],decentralized=True,refill_event=int(rw_import>0)))
    return pd.DataFrame(records)


def simulate_neighbourhood(n=12, adoption=.5, days=30, seed=4, roof_scale=1.0, rw_capacity=10., initial_rw_fraction=1., bw_capacity=.7, roof_areas=None, **kwargs):
    rng=np.random.default_rng(seed)
    k=round(n*adoption)
    frames=[]
    for i in range(n):
        cfg=HouseholdConfig(roof_area=float(rng.uniform(30,65) if roof_areas is None else roof_areas[i])*roof_scale,
                            decentralized=i<k,phase=i%7,rw_capacity=rw_capacity,initial_rw_fraction=initial_rw_fraction,bw_capacity=bw_capacity)
        f=simulate_household(days,cfg,**kwargs);f['household']=i
        frames.append(f)
    all_households=pd.concat(frames,ignore_index=True)
    summed=all_households.groupby('day').sum(numeric_only=True).reset_index()
    summed['Q_sewer']=summed[['bw_to_sewer','grey_to_sewer','purge_to_sewer','overflow_to_sewer']].sum(axis=1)
    return all_households,summed
