"""Incremental coupling of the retained integrated models.

Households: daily ODE + events; sewer: subdaily conservative finite-volume
balance; WWTP: illustrative screening OR the original dynamic ASM1/BSM1;
river: dynamic mixed-reach ODE. Rates are m3/d, loads g, time days.
"""
from dataclasses import dataclass, field, replace
from copy import deepcopy
import numpy as np
import pandas as pd
from .household_adapter import simulate_neighbourhood, simulate_household, HouseholdConfig
from .interfaces import ASM, QUALITY, to_asm1, node_boundary, mix_asm1, other_catchment
from .sewer_dynamic import SewerParameters, simulate_dynamic_sewer, daily_sewer_outputs
from .river_dynamics import RiverParameters, simulate_river

STAGES=('household','sewer','wwtp','river')

@dataclass(frozen=True)
class Scenario:
    name: str='Reference'
    rain: tuple=(0.,0.,35.,12.,0.,20.,0.)
    n: int=12
    adoption: float=.5
    rw_capacity: float=8.
    roof_area: float=50.  # scale factor relative to 50 m2, see graph mapping
    initial_rw_fraction: float=1.
    bw_capacity: float=.7
    seed: int=4
    rain_profile: str='storm'
    steps_per_day: int=24
    sewer_params: SewerParameters=field(default_factory=SewerParameters)
    blocked_pipes: tuple=()
    pipe_upgrades: dict=field(default_factory=dict)
    quality: dict=field(default_factory=lambda:deepcopy(QUALITY))
    catchment_multiplier: float=1.  # replicate identical local catchments at downstream boundary
    background_flow: float=18000.
    screening_nh_fraction: float=.12
    screening_cod_fraction: float=.08
    wwtp_config: dict=field(default_factory=dict)
    river_params: RiverParameters=field(default_factory=RiverParameters)

    def __post_init__(self):
        if len(self.rain)<2 or np.any(~np.isfinite(self.rain)) or np.any(np.asarray(self.rain)<0):
            raise ValueError('Provide at least two finite nonnegative daily rain depths')
        if self.n<1 or not 0<=self.adoption<=1 or not 0<=self.initial_rw_fraction<=1:
            raise ValueError('Invalid household count, adoption or initial storage fraction')
        if self.rw_capacity<=0 or self.roof_area<=0 or self.bw_capacity<=0:
            raise ValueError('Household tank capacities and collection area must be positive')
        if self.steps_per_day<2 or int(self.steps_per_day)!=self.steps_per_day:
            raise ValueError('steps_per_day must be an integer >= 2')
        if not np.isfinite(self.catchment_multiplier) or self.catchment_multiplier<=0:
            raise ValueError('Catchment multiplier must be positive')
        if self.background_flow<0 or not 0<=self.screening_nh_fraction<=1 or not 0<=self.screening_cod_fraction<=1:
            raise ValueError('Invalid background flow or screening residual fraction')
        if any(i not in (0,1,2) for i in self.blocked_pipes) or any(i not in (0,1,2) for i in self.pipe_upgrades):
            raise ValueError('Pipe indices must be 0, 1 or 2')

@dataclass
class SystemResult:
    scenario: Scenario
    stage: str
    mode: str
    households: pd.DataFrame
    neighbourhood: pd.DataFrame
    sewer: pd.DataFrame|None=None
    sewer_subdaily: pd.DataFrame|None=None
    wwtp_influent: pd.DataFrame|None=None
    effluent: pd.DataFrame|None=None
    cso: pd.DataFrame|None=None
    river_input: pd.DataFrame|None=None
    river: pd.DataFrame|None=None
    wwtp_states: pd.DataFrame|None=None
    wwtp_kpis: dict|None=None


def household_stage(s, roofs=None):
    """Independent repeatable first stage. Same seed and household assignments."""
    h,nb=simulate_neighbourhood(n=s.n,adoption=s.adoption,days=len(s.rain),seed=s.seed,
        roof_scale=s.roof_area/50.,rw_capacity=s.rw_capacity,rainfall_mm_day=s.rain,
        initial_rw_fraction=s.initial_rw_fraction,bw_capacity=s.bw_capacity,roof_areas=roofs)
    return SystemResult(s,'household','not run',h,nb)


def sewer_stage(result, assignment=None):
    """Use exactly the supplied household outputs, no upstream re-simulation."""
    s=result.scenario
    hf,hc,hn=node_boundary(result.households,len(s.rain),s.quality,assignment)
    local=to_asm1(result.neighbourhood,s.quality)
    np.testing.assert_allclose(hf.sum(axis=1),local.Q,atol=1e-10)
    np.testing.assert_allclose((hf*hc).sum(axis=1),local.Q*(local.SS+local.XS),atol=1e-9)
    np.testing.assert_allclose((hf*hn).sum(axis=1),local.Q*local.SNH,atol=1e-9)
    sub=simulate_dynamic_sewer(s.rain,result.neighbourhood.Q_sewer.to_numpy(),
        params=s.sewer_params,steps_per_day=s.steps_per_day,profile=s.rain_profile,
        blocked_pipes=s.blocked_pipes,pipe_upgrades=s.pipe_upgrades,
        node_flow_m3_day=hf,node_cod_mg_l=hc,node_nh4_mg_l=hn)
    return replace(result,stage='sewer',mode='not run',sewer=daily_sewer_outputs(sub),
        sewer_subdaily=sub,wwtp_influent=None,effluent=None,cso=None,river_input=None,river=None,
        wwtp_states=None,wwtp_kpis=None)


def interval_streams(result):
    """Convert each sewer interval volume/load into rate/concentration.

    Only biodegradable COD and NH4 are dynamically tracked. The SS/XS split
    uses daily household fractions; other ASM1 components are illustrative daily
    concentration placeholders, not conserved sewer species. Interval starts
    are t=0,...,T-dt; sewer rows describe interval-end storage.
    """
    s=result.scenario; f=result.sewer_subdaily; dt=1/s.steps_per_day
    local=to_asm1(result.neighbourhood,s.quality)
    base=local.iloc[f.day.to_numpy(int)].reset_index(drop=True).copy()
    base['t']=np.arange(len(f))/s.steps_per_day
    ratio=np.divide(base.SS.to_numpy(),(base.SS+base.XS).to_numpy(),out=np.full(len(base),.5),where=(base.SS+base.XS).to_numpy()>0)
    streams=[]
    for tag in ('to_WWTP','CSO'):
        d=base.copy(); v=f[f'Q_{tag}_m3'].to_numpy(float)
        d['Q']=v/dt
        cod=np.divide(f[f'COD_{tag}_g'],v,out=np.zeros(len(v)),where=v>0)
        nh=np.divide(f[f'NH4_{tag}_g'],v,out=np.zeros(len(v)),where=v>0)
        d['SS']=cod*ratio;d['XS']=cod*(1-ratio);d['SNH']=nh
        streams.append(d)
        # Rate * concentration * dt must recover the interval mass.
        np.testing.assert_allclose(d.Q*d.SNH*dt,f[f'NH4_{tag}_g'],atol=1e-8)
        np.testing.assert_allclose(d.Q*(d.SS+d.XS)*dt,f[f'COD_{tag}_g'],atol=1e-8)
    to_plant,cso=streams
    # Optional upscaling: replicate the ENTIRE representative catchment,
    # including CSO, not just its household wastewater. Concentrations stay fixed.
    for stream in streams: stream['Q']*=s.catchment_multiplier
    bg=other_catchment(len(to_plant),q=s.background_flow);bg['t']=to_plant.t
    return mix_asm1(to_plant,bg),cso


def wwtp_stage(result, mode='screening', initial_state=None, steady_state_days=0, progress=False):
    """Evaluate WWTP on the sewer grid; append BSM1's final boundary explicitly.

    Returned effluent is labelled with interval START time, but BSM1 quality
    values are interval-END samples held over the corresponding interval for
    river coupling (a numerical approximation, not an exact interval average).
    """
    if result.sewer_subdaily is None: raise ValueError('Run the sewer stage first')
    s=result.scenario; influent,cso=interval_streams(result)
    states=None;kpis=None
    if mode=='screening':
        eff=influent.copy()
        for c in ('SI','SS','XI','XS'):eff[c]*=s.screening_cod_fraction
        eff['SNH']*=s.screening_nh_fraction;eff['DO']=2.
    elif mode=='bsm1':
        from . import models_wwtp_p3_ml as wwtp
        # BSM1 integrates BETWEEN rows. Append a boundary at exactly T days,
        # avoiding the missing last day of the former implementation.
        terminal=influent.iloc[[-1]].copy();terminal['t']=float(len(s.rain))
        forcing=pd.concat([influent,terminal],ignore_index=True)
        kw={}
        if steady_state_days:
            if initial_state is not None:raise ValueError('Choose supplied initial state OR spin-up')
            kw.update(steady_state_influent=forcing.iloc[[0]],steady_state_days=steady_state_days)
        out=wwtp.simulate(forcing,config=s.wwtp_config,initial_state=initial_state,
            progress=progress,verbose=False,**kw)
        eff=wwtp.as_effluent_stream(out['effluent']).copy()
        np.testing.assert_allclose(eff.t.to_numpy(),np.arange(1,len(influent)+1)/s.steps_per_day,atol=1e-9)
        eff['t_end']=eff.t;eff['t']=influent.t.to_numpy();eff['DO']=eff.SO
        # Preserve tiny solver negatives in the raw ASM stream, but do not
        # feed negative concentrations to the river. Reject material negatives.
        if eff[['SNH','SS','XS','DO']].min().min() < -1e-5:
            raise ValueError('Materially negative BSM1 effluent concentration')
        eff[['SNH','SS','XS','DO']]=eff[['SNH','SS','XS','DO']].clip(lower=0)
        states=out['states'];kpis=out['kpis']
    else: raise ValueError("mode must be 'screening' or 'bsm1'")
    eff['BOD']=s.river_params.bod_per_biodegradable_cod*(eff.SS+eff.XS)
    return replace(result,stage='wwtp',mode=mode,wwtp_influent=influent,effluent=eff,cso=cso,
        wwtp_states=states,wwtp_kpis=kpis,river_input=None,river=None)


def river_stage(result):
    if result.effluent is None:raise ValueError('Run the WWTP stage first')
    s=result.scenario;e=result.effluent;c=result.cso
    np.testing.assert_allclose(e.t,c.t,atol=1e-9)
    combined=e[['t','Q','SNH','BOD','DO']].copy();q=e.Q.to_numpy()+c.Q.to_numpy()
    for component,ccso in [('SNH',c.SNH),('BOD',s.river_params.bod_per_biodegradable_cod*(c.SS+c.XS)),('DO',np.zeros(len(c)))]:
        combined[component]=np.divide(e.Q*e[component]+c.Q*ccso,q,out=np.zeros(len(q)),where=q>0)
    combined['Q']=q
    p=s.river_params
    # One river output interval per sewer step, not a daily-averaged CSO pulse.
    river=simulate_river(combined,params=p,initial=[p.upstream_nh_mgN_L,p.upstream_bod_mgO2_L,p.upstream_do_mgO2_L],substeps=1)
    np.testing.assert_allclose(river.t.iloc[-1],len(s.rain),atol=1e-9)
    return replace(result,stage='river',river=river,river_input=combined)


def run(scenario, stage='river', mode='screening', graph=None, initial_state=None, steady_state_days=0, progress=False):
    """Run only the requested prefix of the coupled model chain."""
    if stage not in STAGES:raise ValueError(f'Choose a stage from {STAGES}')
    mapping=roofs=None
    if graph is not None:
        from .workflows import assignment_from_graph, roofs_from_graph
        mapping=assignment_from_graph(graph,scenario.n);roofs=roofs_from_graph(graph,scenario.n)
    r=household_stage(scenario,roofs)
    if stage=='household':return r
    r=sewer_stage(r,mapping)
    if stage=='sewer':return r
    r=wwtp_stage(r,mode,initial_state,steady_state_days,progress)
    return r if stage=='wwtp' else river_stage(r)


def balances(result):
    """Sewer water, NH4 and biodegradable COD residuals over the full horizon."""
    f=result.sewer_subdaily;p=result.scenario.sewer_params
    if f is None:raise ValueError('Run sewer stage first')
    initial=sum(p.capacities)*p.initial_fraction
    final=sum(f.iloc[-1][f'V_{i}_m3'] for i in ('S1','S2','S3'))
    residual={'water_m3':float(initial+f.Q_runoff_m3.sum()+f.Q_household_m3.sum()-f.Q_to_WWTP_m3.sum()-f.Q_CSO_m3.sum()-final)}
    for species,conc in [('NH4',12),('COD',90)]:
        final=sum(f.iloc[-1][f'{species}_{i}_g'] for i in ('S1','S2','S3'))
        decay=f.COD_decay_g.sum() if species=='COD' else 0.
        residual[f'{species}_g']=float(initial*conc+f[f'{species}_in_g'].sum()-f[f'{species}_to_WWTP_g'].sum()-f[f'{species}_CSO_g'].sum()-decay-final)
    return residual


def indicators(r):
    h=r.households;nb=r.neighbourhood
    d={'adoption_actual':float(h.groupby('household').decentralized.first().mean()),
       'potable_import_m3':float(nb.potable_import.sum()),'unmet_demand_m3':float(nb.shortage.sum()),
       'refill_events':int(h.refill_event.sum()),'household_discharge_m3':float(nb.Q_sewer.sum()),
       'RO_energy_proxy_kWh':float(nb.ro_feed.sum()*1.2)}
    if r.sewer is not None:
        d.update(CSO_m3=float(r.sewer.Q_CSO.sum()),CSO_NH4_g=float(r.sewer.NH4_CSO_g.sum()),
                 sewer_to_WWTP_m3=float(r.sewer.Q_to_WWTP.sum()),
                 scaled_CSO_m3=float(r.sewer.Q_CSO.sum()*r.scenario.catchment_multiplier))
    if r.effluent is not None:
        dt=1/r.scenario.steps_per_day
        d.update(WWTP_effluent_NH4_kg=float((r.effluent.Q*r.effluent.SNH).sum()*dt/1000),
                 mean_effluent_NH4_mg_L=float(r.effluent.SNH.mean()))
    if r.river is not None:d.update(min_DO_mg_L=float(r.river.DO.min()),max_NH4_mg_L=float(r.river.NH4_N.max()))
    return d
