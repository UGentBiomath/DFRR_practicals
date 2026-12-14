"""Additional functions and methods for P5 on optimisation"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from rdflib import Graph, RDF, Literal
import integrated_water_systems as iws
from . import integrated_candidates, rank

from .household_sizing import evaluate_household_design


def household_grid(base, graph, rain_multiplier=1., n=7):
    """Same sizing model and bounds as B1; denser grid at small tanks."""
    if int(n)!=n or n<2 or not np.isfinite(rain_multiplier) or rain_multiplier<0:
        raise ValueError('Use integer n >= 2 and finite nonnegative rainfall multiplier')
    rain=np.asarray(base.rain,dtype=float)*rain_multiplier
    rows=[]
    for v in np.geomspace(.5,6,int(n)):
        for a in np.linspace(10,iws.roofs_from_graph(graph,base.n)[0],int(n)):
            rows.append(evaluate_household_design(rain,v,a))
    return pd.DataFrame(rows)

def pump_schedule(capacity=450., minimum=100., initial=180., pump_flow=50., demand_multiplier=1., peak_price_multiplier=1.):
    """Illustrative reservoir MILP, eight three-hour intervals."""
    dt=3.; power=10.; n=8
    price=np.array([.08,.06,.12,.22,.13,.12,.28,.17]); price[[3,6]]*=peak_price_multiplier
    demand=np.array([15,10,25,45,30,35,25,15])*demand_multiplier
    if not (0<=minimum<=initial<=capacity and pump_flow>0 and demand_multiplier>=0 and peak_price_multiplier>=0): raise ValueError('Invalid settings')
    # Decision vector [u_0,...,u_7,V_0,...,V_8].
    A=np.zeros((n,2*n+1))
    for t in range(n): A[t,t]=-dt*pump_flow; A[t,n+t]=-1; A[t,n+t+1]=1
    lb=np.r_[np.zeros(n),np.full(n+1,minimum)]; ub=np.r_[np.ones(n),np.full(n+1,capacity)]
    lb[n]=ub[n]=initial; lb[-1]=initial
    res=milp(np.r_[price*power*dt,np.zeros(n+1)],integrality=np.r_[np.ones(n),np.zeros(n+1)],bounds=Bounds(lb,ub),constraints=LinearConstraint(A,-dt*demand,-dt*demand))
    table=pd.DataFrame(dict(hour=np.arange(n)*dt,price=price,demand=demand))
    if res.success:
        table['pump_on']=np.rint(res.x[:n]).astype(int); table['storage_start']=res.x[n:-1]; table['storage_end']=res.x[n+1:]
    return res,table

SOURCES=['Surface','Groundwater','Reclaimed']; USERS=['Industry','Agriculture','Urban']

def allocation_graph(base_graph):
    """Hypothetical allocation metadata in an independent KG copy."""
    g=Graph(); g.bind('w',iws.EX)
    for triple in base_graph:g.add(triple)
    E=iws.EX
    for name,supply,quality in zip(SOURCES,[400,300,500],[80,150,300]):
        node=E['AllocSource'+name]; g.add((node,RDF.type,E.AllocationSource)); g.add((node,E.availableFlow,Literal(supply))); g.add((node,E.chloride,Literal(quality)))
    for name,demand,limit in zip(USERS,[350,400,250],[250,200,150]):
        node=E['AllocUser'+name]; g.add((node,RDF.type,E.AllocationUser));g.add((node,E.requiredFlow,Literal(demand)));g.add((node,E.chlorideLimit,Literal(limit)))
    for i,a in enumerate(SOURCES):
        for j,b in enumerate(USERS):
            node=E[f'AllocationLink{i}{j}'];g.add((node,RDF.type,E.AllocationLink));g.add((node,E.fromNode,E['AllocSource'+a]));g.add((node,E.toNode,E['AllocUser'+b]));g.add((node,E.unitCost,Literal(float([[.8,.6,.9],[1,.7,.8],[.5,.4,1.2]][i][j]))))
    return g

def allocate_water(g, supply_multipliers=(1,1,1), demand_multiplier=1., reclaimed_cost_multiplier=1., quality=False):
    s=iws.query(g,'SELECT ?source ?supply ?chloride WHERE {?source a w:AllocationSource; w:availableFlow ?supply; w:chloride ?chloride.}').set_index('source').loc[['AllocSource'+a for a in SOURCES]]
    d=iws.query(g,'SELECT ?user ?demand ?limit WHERE {?user a w:AllocationUser; w:requiredFlow ?demand; w:chlorideLimit ?limit.}').set_index('user').loc[['AllocUser'+a for a in USERS]]
    e=iws.query(g,'SELECT ?source ?user ?cost WHERE {?link a w:AllocationLink; w:fromNode ?source; w:toNode ?user; w:unitCost ?cost.}')
    C=e.pivot(index='source',columns='user',values='cost').loc[s.index,d.index].to_numpy(float)
    S=s.supply.to_numpy(float)*np.asarray(supply_multipliers); D=d.demand.to_numpy(float)*demand_multiplier; C[2]*=reclaimed_cost_multiplier
    if not np.isfinite(np.r_[S,D,C.ravel()]).all() or min(S.min(),D.min(),C.min())<0: raise ValueError('Use nonnegative finite inputs')
    A=np.repeat(np.eye(3),3,axis=1); E=np.tile(np.eye(3),(1,3)); b=S.copy()
    if quality:
        A=np.vstack([A,E*np.repeat(s.chloride.to_numpy(float),3)]); b=np.r_[b,D*d.limit.to_numpy(float)]
    res=linprog(C.ravel(),A_ub=A,b_ub=b,A_eq=E,b_eq=D,bounds=(0,None),method='highs')
    flows=pd.DataFrame(res.x.reshape(3,3),index=SOURCES,columns=USERS) if res.success else None
    return res,flows,S,D,C

def robust_candidates(base,graph,rainfall_stress=1.5,river_flow_stress=.5,storage_factor=2.):
    """Same eight decisions under four illustrative environmental worlds."""
    if rainfall_stress<0 or river_flow_stress<=0: raise ValueError('Invalid environmental multipliers')
    frames=[]
    for world,rain,flow in [('Reference',1.,1.),('Heavy rainfall',rainfall_stress,1.),('Low river flow',1.,river_flow_stress),('Combined',rainfall_stress,river_flow_stress)]:
        scenario=iws.replace(base,river_params=iws.replace(base.river_params,upstream_flow_m3_day=base.river_params.upstream_flow_m3_day*flow))
        table,_=integrated_candidates(scenario,graph,rain_multiplier=rain,storage_factor=storage_factor)
        frames.append(table.assign(world=world))
    return pd.concat(frames,ignore_index=True)

def robust_rank(table,weights=(.3,.3,.4),probabilities=(.4,.2,.2,.2),budget=3,minimum_DO=5.,maximum_unmet=0.):
    worlds=['Reference','Heavy rainfall','Low river flow','Combined']; p=np.asarray(probabilities,float)
    if p.shape!=(4,) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1): raise ValueError('Four nonnegative probabilities summing to one required')
    t=rank(table,['potable_import_m3','CSO_m3','DO_deficit'],weights).copy()
    t['feasible']=(t.cost_units<=budget)&(t.min_DO_mg_L>=minimum_DO)&(t.unmet_demand_m3<=maximum_unmet+1e-8)
    scores=t.pivot(index='strategy',columns='world',values='score').loc[:,worlds]
    feasible=t.pivot(index='strategy',columns='world',values='feasible').loc[:,worlds]
    summary=pd.DataFrame({'reference':scores.Reference,'expected':scores.to_numpy()@p,'worst_case':scores.max(axis=1),'reference_feasible':feasible.Reference,'all_worlds_feasible':feasible.all(axis=1)})
    return summary,scores,feasible
