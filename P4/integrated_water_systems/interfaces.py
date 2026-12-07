"""Explicit illustrative wastewater quality mapping; never map chloride to COD."""
import numpy as np
import pandas as pd
ASM=['SI','SS','XI','XS','XBH','XBA','XP','SO','SNO','SNH','SND','XND','SALK']
# Assumed COD and nitrogen concentrations in mg/L, NOT derived from original model.
QUALITY={'bw':{'SS':100.,'XS':350.,'SNH':45.,'SND':10.,'XI':70.},
         'grey':{'SS':90.,'XS':110.,'SNH':8.,'SND':4.,'XI':30.},
         'purge':{'SS':12.,'XS':15.,'SNH':2.,'SND':1.},
         'overflow':{'SS':5.,'XS':5.,'SNH':1.}}

def to_asm1(neighbourhood, quality=None):
    q=quality or QUALITY
    out=pd.DataFrame({'t':neighbourhood['day'].to_numpy(float),
                      'Q':neighbourhood['Q_sewer'].to_numpy(float)})
    for component in ASM:
        mass=np.zeros(len(out))
        for flow,typ in [('bw_to_sewer','bw'),('grey_to_sewer','grey'),
                         ('purge_to_sewer','purge'),('overflow_to_sewer','overflow')]:
            mass+=neighbourhood[flow].to_numpy(float)*q[typ].get(component,0.)
        out[component]=np.divide(mass,out['Q'],out=np.zeros_like(mass),where=out['Q']>0)
    out['SALK']=7.0 # simplified fixed alkalinity, mol/m3 (equivalent to mmol/L; not mg/L)
    return out

def mix_asm1(a,b):
    if not np.allclose(a['t'],b['t']):raise ValueError('Align time grids first')
    result=pd.DataFrame({'t':a['t'].to_numpy(),'Q':a['Q'].to_numpy()+b['Q'].to_numpy()})
    for key in ASM:
        result[key]=np.divide(a['Q']*a[key]+b['Q']*b[key],result['Q'],out=np.zeros(len(result)),where=result['Q']>0)
    return result

def other_catchment(days=30,q=18000.):
    d=pd.DataFrame({'t':np.arange(days,dtype=float),'Q':np.full(days,q)})
    d.update({})
    defaults={'SI':30.,'SS':70.,'XI':50.,'XS':200.,'XBH':30.,'XBA':0.,'XP':0.,'SO':0.,'SNO':0.,'SNH':30.,'SND':6.,'XND':10.,'SALK':7.}
    for key in ASM:d[key]=defaults[key]
    return d

def river_mix(effluent, river_flow=80000.,river_nh=0.15,travel_days=.5,k_nh=.3):
    """Illustrative instantaneous mixing + first-order decay, equal units mg N/L."""
    q=effluent['Q'].to_numpy(float); c=effluent['SNH'].to_numpy(float)
    mixed=(q*c+river_flow*river_nh)/(q+river_flow)
    return pd.DataFrame({'t':effluent['t'],'NH4_mixed':mixed,'NH4_downstream':mixed*np.exp(-k_nh*travel_days)})


STREAMS=['bw_to_sewer','grey_to_sewer','purge_to_sewer','overflow_to_sewer']

def node_boundary(households, days, quality=None, assignment=None):
    """Map each household to one sewer node; preserve daily volume and loads.
    Default assignment matches the KG (household index modulo three).
    COD here means biodegradable COD (SS + XS), not total COD.
    """
    f=households.copy()
    f['node']=f.household.map(assignment) if assignment is not None else f.household%3
    if f.node.isna().any() or not f.node.isin([0,1,2]).all(): raise ValueError('Missing or invalid household-node mapping')
    flows=[]; cod=[]; nh=[]
    for i in range(3):
        a=f[f.node==i].groupby('day')[STREAMS].sum().reindex(range(days),fill_value=0).reset_index()
        a['Q_sewer']=a[STREAMS].sum(axis=1)
        b=to_asm1(a,quality)
        flows.append(b.Q); cod.append(b.SS+b.XS); nh.append(b.SNH)
    return tuple(np.column_stack(x) for x in (flows,cod,nh))
