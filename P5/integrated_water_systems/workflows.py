"""Semantic discovery, reproducible scenarios and portable CSV result bundles."""
from dataclasses import asdict, fields, replace
from pathlib import Path
import hashlib, json, shutil, tempfile
import numpy as np
import pandas as pd
from rdflib import RDF, Literal
from .ontology import EX, query_table
from .rainfall_db import query_rainfall, DB
from .integrated import Scenario, SystemResult, STAGES, run, indicators
from .sewer_dynamic import SewerParameters
from .river_dynamics import RiverParameters

ROOT=Path(__file__).resolve().parent.parent
RESULTS=ROOT/'results'
TABLES=('households','neighbourhood','sewer','sewer_subdaily','wwtp_influent','effluent','cso','river_input','river','wwtp_states')
VARIABLES={'RiverDO':('river','DO','river'), 'RiverNH4':('river','NH4_N','river'),
           'EffluentNH4':('effluent','SNH','wwtp'), 'EffluentNH4_BSM1':('effluent','SNH','wwtp')}

def query(g,sparql):
    """Return a readable SPARQL SELECT table; prefix w: is predefined."""
    return query_table(g, f'PREFIX w: <{EX}>\n'+sparql)

def assignment_from_graph(g,n):
    mapping={}
    for i in range(n):
        nodes=[v for v in g.objects(EX[f'Household{i:02d}'],EX.dischargesTo) if (v,RDF.type,EX.SewerStorageNode) in g]
        if len(nodes)!=1 or nodes[0] not in [EX[f'SewerNode{j}'] for j in (1,2,3)]:
            raise ValueError(f'Household{i:02d} must have exactly one of the three sewer-node connections')
        mapping[i]=int(str(nodes[0])[-1])-1
    return mapping

def roofs_from_graph(g,n):
    roofs=[]
    for i in range(n):
        v=list(g.objects(EX[f'Household{i:02d}'],EX.hasRoofArea))
        if len(v)!=1 or not np.isfinite(float(v[0])) or float(v[0])<=0:
            raise ValueError(f'Household{i:02d} needs one positive roof area')
        roofs.append(float(v[0]))
    return roofs

def move_household(g,household=0,node=2):
    """Return an independent graph copy with one modified spatial mapping (1-based node)."""
    from rdflib import Graph
    if node not in (1,2,3):raise ValueError('Node must be 1, 2 or 3')
    h=EX[f'Household{household:02d}']
    if (h,RDF.type,EX.Household) not in g:raise ValueError('Unknown household')
    out=Graph();out.bind('w',EX)
    for t in g:out.add(t)
    for target in list(out.objects(h,EX.dischargesTo)):
        if (target,RDF.type,EX.SewerStorageNode) in out:out.remove((h,EX.dischargesTo,target))
    out.add((h,EX.dischargesTo,EX[f'SewerNode{node}']))
    return out

def rainfall_from_graph(g,household=0,start='2020-01-01',days=30):
    """Discover the source in RDF, then execute a SQL query against the registered source."""
    q=query(g,f'''SELECT ?source ?file WHERE {{ w:Household{household:02d} w:hasDataSource ?source .
      ?source w:hasSourceFile ?file . }}''')
    if len(q)!=1 or q.iloc[0]['source']!='RainfallSQLite' or q.iloc[0]['file']!='data/rainfall.sqlite':
        raise ValueError('No unique registered rainfall source for this household')
    return query_rainfall(start,days,db_path=DB),q

def sewer_parameters_from_graph(g):
    """Read numerical capacity/area metadata through a registered adapter."""
    def values(prefix,prop):
        output=[]
        for i in (1,2,3):
            value=list(g.objects(EX[f'{prefix}{i}'],EX[prop]))
            if len(value)!=1:raise ValueError(f'Missing/ambiguous {prefix}{i}.{prop}')
            output.append(float(value[0]))
        return tuple(output)
    return SewerParameters(capacities=values('SewerNode','hasCapacity'),
        outlet_capacities=values('Pipe','hasFlowCapacity'),
        connected_areas_m2=values('Catchment','hasConnectedArea'),
        runoff_coefficients=values('Catchment','hasRunoffCoefficient'))


def scenario_set(base):
    """Independent parallel worlds, not optimisation candidates."""
    return [base,replace(base,name='Heavy rainfall',rain=tuple(1.5*np.asarray(base.rain))),
        replace(base,name='More reuse',adoption=1.),
        replace(base,name='Pipe restriction',blocked_pipes=(1,)),
        replace(base,name='Better NH4 removal (screening)',screening_nh_fraction=.06),
        replace(base,name='Low river flow',river_params=replace(base.river_params,upstream_flow_m3_day=base.river_params.upstream_flow_m3_day*.5))]

def compare(scenarios,stage='river',mode='screening',graph=None,**kwargs):
    results={};rows=[]
    for s in scenarios:
        if s.name in results:raise ValueError('Use distinct scenario names')
        r=run(s,stage,mode,graph,**kwargs);results[s.name]=r
        rows.append({'scenario':s.name,**indicators(r)})
    return pd.DataFrame(rows).set_index('scenario'),results

def _jsonable(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    if isinstance(o,Path):return str(o)
    raise TypeError(type(o).__name__)

def _json(o):return json.dumps(o,sort_keys=True,default=_jsonable,allow_nan=False)

def code_hash():
    h=hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob('*.py')):
        h.update(f.name.encode());h.update(f.read_bytes())
    return h.hexdigest()

def request_metadata(s,stage,mode,graph=None,initial_state=None,steady_state_days=0):
    config=asdict(s);config.pop('name') # labels do not change simulation
    # JSON round trip normalises tuples and NumPy scalar types.
    return json.loads(_json({'scenario':config,'stage':stage,'mode':mode,
      'assignment':assignment_from_graph(graph,s.n) if graph is not None else None,
      'roofs':roofs_from_graph(graph,s.n) if graph is not None else None,
      'initial_state':initial_state,'steady_state_days':steady_state_days,'code_hash':code_hash()}))

def _key(meta):return hashlib.sha256(_json(meta).encode()).hexdigest()[:24]

def _scenario_from_dict(d,name):
    x=dict(d);x['name']=name
    for k in ('rain','blocked_pipes'):x[k]=tuple(x[k])
    x['sewer_params']=SewerParameters(**x['sewer_params']);x['river_params']=RiverParameters(**x['river_params'])
    x['pipe_upgrades']={int(k):v for k,v in x['pipe_upgrades'].items()}
    return Scenario(**x)

def save_result(result,path,metadata=None):
    """Portable tables and provenance, no pickle. Write via temporary directory."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(f'{path} already exists; choose a new destination')
    meta=metadata or {'scenario':asdict(result.scenario),'stage':result.stage,'mode':result.mode,'code_hash':code_hash()}
    tmp=Path(tempfile.mkdtemp(prefix='.p4-',dir=path.parent));manifest={}
    try:
        for name in TABLES:
            df=getattr(result,name)
            if df is None:continue
            file=tmp/f'{name}.csv';df.to_csv(file,index=False)
            manifest[name]={'rows':len(df),'columns':list(df.columns),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
        (tmp/'manifest.json').write_text(json.dumps({'format':1,'name':result.scenario.name,'stage':result.stage,'mode':result.mode,'scenario':asdict(result.scenario),'request':meta,'tables':manifest,'wwtp_kpis':result.wwtp_kpis},indent=2,default=_jsonable,allow_nan=False))
        tmp.rename(path)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return path

def load_result(path,expected=None):
    """Read a saved scenario; verify content hashes, schemas and requested provenance."""
    path=Path(path);m=json.loads((path/'manifest.json').read_text())
    if m['format']!=1:raise ValueError('Unknown result format')
    if expected is not None and m['request']!=expected:raise ValueError('Cached result does not match request or model version')
    tables={}
    for name,spec in m['tables'].items():
        if name not in TABLES:raise ValueError('Unexpected result table')
        file=path/f'{name}.csv'
        if hashlib.sha256(file.read_bytes()).hexdigest()!=spec['sha256']:raise ValueError(f'Corrupted table {name}')
        df=pd.read_csv(file)
        if len(df)!=spec['rows'] or list(df.columns)!=spec['columns']:raise ValueError(f'Invalid schema {name}')
        if not np.isfinite(df.select_dtypes('number')).all().all():raise ValueError(f'Non-finite values in {name}')
        tables[name]=df
    s=_scenario_from_dict(m['scenario'],m['name']);r=SystemResult(s,m['stage'],m['mode'],**tables,wwtp_kpis=m.get('wwtp_kpis'))
    if r.stage not in STAGES:raise ValueError('Unknown stage')
    n=len(s.rain)*s.steps_per_day
    if len(r.households)!=s.n*len(s.rain) or len(r.neighbourhood)!=len(s.rain):raise ValueError('Invalid household time grid')
    if STAGES.index(r.stage)>=1 and (r.sewer_subdaily is None or len(r.sewer_subdaily)!=n):raise ValueError('Invalid sewer time grid')
    if STAGES.index(r.stage)>=2:
        for d in (r.wwtp_influent,r.effluent,r.cso):
            if d is None or len(d)!=n or not np.allclose(d.t,np.arange(n)/s.steps_per_day):raise ValueError('Invalid WWTP time grid')
    if r.stage=='river' and (r.river is None or len(r.river)!=n+1 or not np.allclose(r.river.t,np.arange(n+1)/s.steps_per_day)):raise ValueError('Invalid river time grid')
    return r

def run_cached(s,stage='river',mode='screening',graph=None,root=RESULTS,initial_state=None,steady_state_days=0,progress=False,allow_compute=True):
    meta=request_metadata(s,stage,mode,graph,initial_state,steady_state_days);path=Path(root)/_key(meta)
    if path.exists():return replace(load_result(path,meta),scenario=s),'cache hit',path
    if not allow_compute:raise FileNotFoundError(f'No matching precomputed result in {root}; ask instructor to generate it or enable computation')
    r=run(s,stage,mode,graph,initial_state,steady_state_days,progress)
    save_result(r,path,meta);return r,'simulated',path

def list_results(root=RESULTS):
    rows=[]
    for file in sorted(Path(root).glob('*/manifest.json')):
        m=json.loads(file.read_text());rows.append({'name':m['name'],'mode':m['mode'],'stage':m['stage'],'days':len(m['scenario']['rain']),'path':str(file.parent),'same_code':m['request'].get('code_hash')==code_hash()})
    return pd.DataFrame(rows,columns=['name','mode','stage','days','path','same_code'])

def query_or_simulate(g,variable,s,mode='screening',**kwargs):
    if variable not in VARIABLES:raise ValueError(f'Choose one of {tuple(VARIABLES)}')
    if variable=='EffluentNH4' and mode!='screening' or variable=='EffluentNH4_BSM1' and mode!='bsm1':
        raise ValueError('Effluent variable must match WWTP model mode')
    meta=query(g,f'''SELECT ?model ?column ?unit ?source WHERE {{ w:{variable} w:producedBy ?model ;
         w:hasColumn ?column ; w:hasUnit ?unit ; w:hasDataSource ?source . }}''')
    table,col,stage=VARIABLES[variable]
    producer='RiverModel' if stage=='river' else ('BSM1Model' if mode=='bsm1' else 'WWTPScreeningModel')
    if len(meta)!=1 or meta.iloc[0]['column']!=col or meta.iloc[0]['model']!=producer or meta.iloc[0]['source']!='SimulationResults':
        raise ValueError('Metadata does not match a registered computational adapter')
    r,status,path=run_cached(s,stage,mode,g,**kwargs)
    return getattr(r,table)[['t',col]].copy(),meta,status


def reference_scenario(graph=None):
    """Seven-day reference forcing for exercises; synthetic rainfall, not observations."""
    from .ontology import build_graph
    g=build_graph(12) if graph is None else graph
    n=len(set(g.subjects(RDF.type,EX.Household)))
    return Scenario(n=n,catchment_multiplier=200.,background_flow=15000.,
        sewer_params=sewer_parameters_from_graph(g),wwtp_config={'closed_loop':False,'kla_last':100.})


def full_scenarios(base):
    """A named scenario library for actual BSM1 runs (no screening-only factors)."""
    return {
        'reference':base,
        'heavy-rainfall':replace(base,name='Heavy rainfall',rain=tuple(1.5*np.asarray(base.rain))),
        'more-reuse':replace(base,name='More reuse',adoption=1.),
        'lower-aeration':replace(base,name='Lower aeration',wwtp_config={**base.wwtp_config,'closed_loop':False,'kla_last':50.}),
        'higher-aeration':replace(base,name='Higher aeration',wwtp_config={**base.wwtp_config,'closed_loop':False,'kla_last':200.}),
        'restricted-pipe':replace(base,name='Pipe restriction',blocked_pipes=(1,)),
        'low-river-flow':replace(base,name='Low river flow',river_params=replace(base.river_params,upstream_flow_m3_day=base.river_params.upstream_flow_m3_day*.5)),
    }


def load_initial_state(path):
    """Load a validated P3 BSM1 state vector from a numeric .npy file (no pickle)."""
    a=np.load(path,allow_pickle=False)
    if a.ndim!=1 or not np.isfinite(a).all():raise ValueError('Expected one finite BSM1 state vector')
    return a
