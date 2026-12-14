"""P5 helpers using unchanged P4 models."""
from itertools import product
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import minimize, milp, Bounds, LinearConstraint, differential_evolution
from rdflib import Graph, RDF, Literal
import integrated_water_systems as iws

def rank(table, objectives, weights, feasible=None):
    """Rank feasible sampled candidates by scaled weighted objectives."""
    t=table.copy(); a=t[list(objectives)].to_numpy(float); w=np.asarray(weights,float)
    if len(w)!=a.shape[1] or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0: raise ValueError('Use nonnegative weights with positive sum')
    if not np.isfinite(a).all(): raise ValueError('Nonfinite objective')
    span=np.ptp(a,axis=0); scaled=(a-a.min(axis=0))/np.where(span>0,span,1)
    t['score']=scaled@(w/w.sum()); t['feasible']=True if feasible is None else np.asarray(feasible,bool)
    t['pareto']=[not np.any(np.all(a<=row,axis=1)&np.any(a<row,axis=1)&t.feasible.to_numpy()) if ok else False for row,ok in zip(a,t.feasible)]
    return t.sort_values(['feasible','score'],ascending=[False,True])

from .household_sizing import (simulate_design_household, household_scales,
                               evaluate_household_design)


def household_design(base, graph, weights=(.5,.5), rain_multiplier=1., maxiter=20):
    """Continuous sizing via differential evolution using the modified balance model."""
    rain=np.asarray(base.rain,dtype=float)*rain_multiplier
    if not np.isfinite(rain_multiplier) or rain_multiplier<0:
        raise ValueError('Rain multiplier must be finite and nonnegative')
    roof_max=iws.roofs_from_graph(graph,base.n)[0]
    w=np.asarray(weights,float)
    if w.shape!=(2,) or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError('Two nonnegative weights required')
    w=w/w.sum(); rows=[]
    cost_scale, water_scale=household_scales(len(rain))
    def evaluate(x):
        v,a=map(float,x)
        row=evaluate_household_design(rain,v,a)
        row['score']=w[0]*row['design_cost']/cost_scale+w[1]*row['imports_m3']/water_scale
        rows.append(row)
        return row['score']
    sol=differential_evolution(evaluate,[(.5,6.),(10.,roof_max)],seed=7,
                               maxiter=maxiter,popsize=8,polish=False,tol=.001)
    evaluate(sol.x); return sol,pd.DataFrame(rows),rows[-1]

def wwtp_candidates(sewer, values=(50.,100.,200.)):
    """Evaluate actual BSM1 at fixed upstream forcing; reuse sewer result."""
    rows=[]; results={}
    for k in values:
        k=float(k)
        if k<=0: raise ValueError('Positive kLa required')
        s=iws.replace(sewer.scenario,name=f'kLa={k:g}',wwtp_config={**sewer.scenario.wwtp_config,'closed_loop':False,'kla_last':k})
        r=iws.wwtp_stage(iws.replace(sewer,scenario=s),mode='bsm1')
        results[k]=r
        rows.append(dict(kla=k,energy_kWh_d=r.wwtp_kpis['aeration_energy_kWh_d_est'],nh4_kg=iws.indicators(r)['WWTP_effluent_NH4_kg'],mean_NH4=iws.indicators(r)['mean_effluent_NH4_mg_L']))
    return pd.DataFrame(rows),results

def integrated_candidates(base, graph, rain_multiplier=1., storage_factor=2., mode="screening", upgraded_kla=200.):
    """Enumerate eight binary strategies with screening or full dynamic BSM1."""
    if mode not in ("screening", "bsm1"): raise ValueError("Choose screening or bsm1")
    if not np.isfinite(upgraded_kla) or upgraded_kla <= 0: raise ValueError("Positive upgraded kLa required")
    if rain_multiplier<0 or storage_factor<1: raise ValueError('Nonnegative rain; storage factor >=1')
    rows=[]; results={}
    for reuse,storage,treatment in product((0,1),repeat=3):
        key=f'{reuse}{storage}{treatment}'
        p=iws.replace(base.sewer_params,capacities=tuple(c*(storage_factor if storage else 1) for c in base.sewer_params.capacities))
        s=iws.replace(base,name=key,rain=tuple(np.asarray(base.rain)*rain_multiplier),adoption=1. if reuse else base.adoption,sewer_params=p,screening_nh_fraction=.06 if treatment else base.screening_nh_fraction)
        # The meaning of the treatment intervention depends on the selected plant model.
        if mode=='bsm1':
            s=iws.replace(s,screening_nh_fraction=base.screening_nh_fraction,
                          wwtp_config={**base.wwtp_config,'closed_loop':False,
                                       'kla_last':float(upgraded_kla) if treatment else base.wwtp_config['kla_last']})
        r=iws.run(s,graph=graph,stage='river',mode=mode); results[key]=r
        stats=iws.indicators(r)
        # Use only the interval-end values for the rectangular quadrature (initial state is not an interval).
        deficit=float(np.maximum(0,7-r.river.DO.to_numpy()[-len(s.rain)*s.steps_per_day:]).sum()/s.steps_per_day)
        rows.append(dict(strategy=key,reuse=reuse,storage=storage,treatment=treatment,cost_units=2*reuse+2*storage+treatment,**stats,DO_deficit=deficit))
    return pd.DataFrame(rows),results

def route_graph(base_graph):
    """Copy P4 KG and add a hypothetical reclaimed-water distribution network."""
    g=Graph(); g.bind('w',iws.EX)
    for triple in base_graph:g.add(triple)
    E=iws.EX
    for a,b,w in [('CentralWWTP','RouteA',4),('CentralWWTP','RouteB',2),('RouteA','RouteC',5),('RouteA','RouteD',3),('RouteB','RouteC',8),('RouteB','RouteD',4),('RouteC','Industry',2),('RouteD','Industry',3)]:
        p=E[f'ReuseLink_{a}_{b}'];g.add((p,RDF.type,E.ReuseConveyanceLink));g.add((p,E.fromNode,E[a]));g.add((p,E.toNode,E[b]));g.add((p,E.hasCost,Literal(w)));g.add((p,E.hasCostUnit,Literal('cost units')))
    return g

def shortest_route(g, multiplier=1.):
    """Query graph inputs; change one cost on a local table, not original KG."""
    if not np.isfinite(multiplier) or multiplier<0: raise ValueError('Nonnegative finite multiplier required')
    edges=iws.query(g,'''SELECT ?link ?source ?target ?cost WHERE {
      ?link a w:ReuseConveyanceLink ; w:fromNode ?source ; w:toNode ?target ; w:hasCost ?cost .
    } ORDER BY ?source ?target''')
    edges['cost']=edges.cost.astype(float)
    edges.loc[(edges.source=='RouteB')&(edges.target=='RouteD'),'cost']*=multiplier
    G=nx.DiGraph()
    for e in edges.itertuples():G.add_edge(e.source,e.target,weight=e.cost)
    path=nx.shortest_path(G,'CentralWWTP','Industry',weight='weight',method='dijkstra'); cost=nx.path_weight(G,path,'weight')
    return edges,G,path,cost

from .extensions import household_grid, pump_schedule, allocation_graph, allocate_water, robust_candidates, robust_rank

# Reusable figure helpers (public interface remains opt.plot_...).
from .visuals import (plot_continuous, plot_household_search, plot_household_trajectory,
                      plot_capacity_sensitivity, plot_household_pareto, plot_wwtp_tradeoff,
                      plot_pump_schedule, plot_water_allocation, plot_robust_scores, plot_route)
