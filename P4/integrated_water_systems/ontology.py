"""Case ontology: classes, subclasses, properties, units, sources, controls and model I/O."""
from rdflib import Graph,Namespace,Literal,RDF,RDFS,OWL,XSD
from rdflib.namespace import SKOS
EX=Namespace('https://example.org/water-practical#')

def build_graph(n=12):
    g=Graph();g.bind('w',EX);g.bind('owl',OWL);g.bind('rdfs',RDFS)
    classes=['PhysicalAsset','WaterSystem','Household','Neighbourhood','Sewer','SewerStorageNode','SewerPipe','StormwaterCatchment','CSO','WWTP','RiverReach','Tank','RainwaterTank','PotableTank','GreywaterTank','BlackwaterTank','TreatmentUnit','ROUnit','MBRUnit','Model','DynamicModel','HouseholdODE','ROModel','BSM1','RiverODE','ControlPolicy','RefillPolicy','PurgePolicy','EmptyingPolicy','DataSource','RelationalDatabase','Observation','RainfallObservation','Variable','Flow','Concentration','StateVariable','Parameter','PerformanceIndicator','EnergyIndicator','CostIndicator','ResilienceIndicator','WaterQualityIndicator','Scenario','RainfallScenario','Agent','QueryAgent','SimulationAgent','Unit']
    for name in classes:g.add((EX[name],RDF.type,OWL.Class))
    hierarchy={'Household':'WaterSystem','Neighbourhood':'WaterSystem','Sewer':'PhysicalAsset','SewerStorageNode':'PhysicalAsset','SewerPipe':'PhysicalAsset','StormwaterCatchment':'PhysicalAsset','CSO':'PhysicalAsset','WWTP':'PhysicalAsset','RiverReach':'PhysicalAsset','Tank':'PhysicalAsset','RainwaterTank':'Tank','PotableTank':'Tank','GreywaterTank':'Tank','BlackwaterTank':'Tank','ROUnit':'TreatmentUnit','MBRUnit':'TreatmentUnit','TreatmentUnit':'PhysicalAsset','DynamicModel':'Model','HouseholdODE':'DynamicModel','BSM1':'DynamicModel','RiverODE':'DynamicModel','ROModel':'Model','RefillPolicy':'ControlPolicy','PurgePolicy':'ControlPolicy','EmptyingPolicy':'ControlPolicy','RelationalDatabase':'DataSource','RainfallObservation':'Observation','Flow':'Variable','Concentration':'Variable','StateVariable':'Variable','Parameter':'Variable','EnergyIndicator':'PerformanceIndicator','CostIndicator':'PerformanceIndicator','ResilienceIndicator':'PerformanceIndicator','WaterQualityIndicator':'PerformanceIndicator','RainfallScenario':'Scenario','QueryAgent':'Agent','SimulationAgent':'Agent'}
    for child,parent in hierarchy.items():g.add((EX[child],RDFS.subClassOf,EX[parent]))
    for prop in ['contains','hasModel','hasControl','hasState','hasParameter','hasInput','hasOutput','hasUnit','hasObservation','storedIn','observedAt','dischargesTo','receivesFrom','flowsTo','hasScenario','hasAgent','protects','hasDataSource','isPartOf','upstreamOf','hasOverflowOutlet']:
        g.add((EX[prop],RDF.type,OWL.ObjectProperty))
    for prop in ['hasCapacity','hasRoofArea','hasThreshold','hasValue','hasUnitSymbol','hasDate','hasRainfallMM','hasDescription','hasCost','hasEnergy','hasSourceFile','hasFlowCapacity','hasRunoffCoefficient','hasConnectedArea']:
        g.add((EX[prop],RDF.type,OWL.DatatypeProperty))
    def node(name,kind):g.add((EX[name],RDF.type,EX[kind]));return EX[name]
    district=node('District','Neighbourhood');sewer=node('SewerNetwork','Sewer');cso=node('CSOOutlet','CSO');wwtp=node('CentralWWTP','WWTP');river=node('ReceivingRiver','RiverReach')
    for a,b in [(district,sewer),(sewer,wwtp),(sewer,cso),(cso,river),(wwtp,river)]:g.add((a,EX.dischargesTo,b));g.add((b,EX.receivesFrom,a))
    for name,kind in [('HouseholdModel','HouseholdODE'),('ROModelInstance','ROModel'),('BSM1Model','BSM1'),('RiverModel','RiverODE')]:node(name,kind)
    # Retain aliases used by earlier notebook.
    node('BSM1','BSM1');node('ROModel','ROModel');g.add((wwtp,EX.hasModel,EX.BSM1Model));g.add((river,EX.hasModel,EX.RiverModel))
    node('RainfallSQLite','RelationalDatabase');g.add((EX.RainfallSQLite,EX.hasSourceFile,Literal('data/rainfall.sqlite')))
    node('GhentRainfall','RainfallObservation');g.add((EX.GhentRainfall,EX.storedIn,EX.RainfallSQLite));g.add((EX.GhentRainfall,EX.hasUnit,EX.mm_day))
    for u,sym in [('m2','m²'),('mm_day','mm/day'),('m3','m³'),('m3_day','m³/day'),('mg_L','mg/L'),('kWh','kWh'),('EUR','EUR'),('day','day')]:
        node(u,'Unit');g.add((EX[u],EX.hasUnitSymbol,Literal(sym)))
    for name,unit in [('Rainfall','mm_day'),('RW','m3'),('PW','m3'),('PGW','m3'),('BW','m3'),('NH4','mg_L'),('BOD','mg_L'),('DO','mg_L'),('SewerFlow','m3_day'),('RoofArea','m2'),('Energy','kWh')]:
        node(name,'StateVariable' if name in ['RW','PW','PGW','BW','NH4','BOD','DO'] else 'Variable');g.add((EX[name],EX.hasUnit,EX[unit]))
    for name,kind in [('RWRefill','RefillPolicy'),('PGWPurge','PurgePolicy'),('BWEmptying','EmptyingPolicy')]:node(name,kind)
    node('DynamicSewerModel','DynamicModel');g.add((sewer,EX.hasModel,EX.DynamicSewerModel))
    for i in range(3):
        name=f'SewerNode{i+1}'
        sn=node(name,'SewerStorageNode');g.add((sewer,EX.contains,sn))
        g.add((sn,EX.hasCapacity,Literal((2.,2.8,4.)[i],datatype=XSD.decimal)))
        catch=node(f'Catchment{i+1}','StormwaterCatchment')
        g.add((catch,EX.dischargesTo,sn))
        g.add((catch,EX.hasConnectedArea,Literal((250.,350.,450.)[i],datatype=XSD.decimal)))
        g.add((catch,EX.hasRunoffCoefficient,Literal((.65,.7,.75)[i],datatype=XSD.decimal)))
        outlet=node(f'CSO{i+1}','CSO');g.add((sn,EX.hasOverflowOutlet,outlet));g.add((outlet,EX.dischargesTo,river))
        nxt=EX[f'SewerNode{i+2}'] if i<2 else wwtp
        pipe=node(f'Pipe{i+1}','SewerPipe')
        g.add((sn,EX.dischargesTo,nxt));g.add((sn,EX.dischargesTo,outlet));g.add((sn,EX.upstreamOf,nxt));g.add((pipe,EX.flowsTo,nxt))
        g.add((pipe,EX.hasFlowCapacity,Literal((1.6,2.3,3.)[i],datatype=XSD.decimal)))
    for i in range(n):
        h=node(f'Household{i:02d}','Household');g.add((district,EX.contains,h));g.add((h,EX.isPartOf,district));g.add((h,EX.dischargesTo,sewer));g.add((h,EX.dischargesTo,EX[f'SewerNode{i%3+1}']));g.add((h,EX.hasModel,EX.HouseholdModel));g.add((h,EX.hasDataSource,EX.RainfallSQLite));g.add((h,EX.hasRoofArea,Literal(40+i%5*5,datatype=XSD.decimal)))
        for kind,capacity in [('Rainwater',10),('Potable',1),('Greywater',1),('Blackwater',.7)]:
            typ={'Rainwater':'RainwaterTank','Potable':'PotableTank','Greywater':'GreywaterTank','Blackwater':'BlackwaterTank'}[kind]
            t=node(f'{kind}Tank{i:02d}',typ);g.add((h,EX.contains,t));g.add((t,EX.hasCapacity,Literal(capacity,datatype=XSD.decimal)))
            if kind=='Rainwater':g.add((t,EX.hasControl,EX.RWRefill))
            if kind=='Greywater':g.add((t,EX.hasControl,EX.PGWPurge))
            if kind=='Blackwater':g.add((t,EX.hasControl,EX.BWEmptying))
        ro=node(f'RO{i:02d}','ROUnit');g.add((h,EX.contains,ro));g.add((ro,EX.hasModel,EX.ROModelInstance))
        for j in {i%5,(i+1)%5}:asset=node(f'LocalAsset{j}','PhysicalAsset');g.add((h,EX.protects,asset))
    for var in ['RW','PW','PGW','BW']:g.add((EX.HouseholdModel,EX.hasState,EX[var]))
    g.add((EX.HouseholdModel,EX.hasInput,EX.Rainfall));g.add((EX.HouseholdModel,EX.hasOutput,EX.SewerFlow))
    for var in ['NH4','BOD','DO']:g.add((EX.RiverModel,EX.hasState,EX[var]))
    # Explicit semantic contracts for the household–sewer interface and results.
    for name,sym in [('mgCOD_L','mgCOD/L'),('mgN_L','mgN/L'),('mgO2_L','mgO2/L')]:
        node(name,'Unit');g.add((EX[name],EX.hasUnitSymbol,Literal(sym)))
    for name,unit in [('WastewaterCOD','mgCOD_L'),('WastewaterNH4','mgN_L')]:
        node(name,'Variable');g.add((EX[name],EX.hasUnit,EX[unit]))
    for name,unit in [('NH4','mgN_L'),('BOD','mgO2_L'),('DO','mgO2_L')]:
        g.set((EX[name],EX.hasUnit,EX[unit]))
    adapter=node('HouseholdSewerAdapter','Model')
    for v in ['SewerFlow','WastewaterCOD','WastewaterNH4']:
        g.add((adapter,EX.hasOutput,EX[v]));g.add((EX.DynamicSewerModel,EX.hasInput,EX[v]))
    node('WWTPScreeningModel','Model');g.add((wwtp,EX.hasModel,EX.WWTPScreeningModel))
    for name,producer,column in [('RiverDO','RiverModel','DO'),('RiverNH4','RiverModel','NH4_N'),('EffluentNH4','WWTPScreeningModel','SNH')]:
        node(name,'Variable');g.add((EX[name],EX.producedBy,EX[producer]));g.add((EX[name],EX.hasColumn,Literal(column)))
        g.add((EX[name],EX.hasUnit,EX.mgO2_L if name=='RiverDO' else EX.mgN_L))
        g.add((EX[name],EX.hasDataSource,EX.SimulationResults))
    node('SimulationResults','DataSource')
    g.add((EX.SimulationResults,EX.hasSourceFile,Literal('results/')))
    # Explicit model contracts: mass loads and flow, not generic chloride.
    for name,sym in [('g_day','g/day'),('mgO2_L','mgO2/L')]:
        node(name,'Unit');g.set((EX[name],EX.hasUnitSymbol,Literal(sym)))
    for name,unit in [('WWTPInfluentFlow','m3_day'),('WWTPInfluentCODLoad','g_day'),('WWTPInfluentNH4Load','g_day'),('CSOFlow','m3_day'),('CSONH4Load','g_day'),('CSOCODLoad','g_day'),('EffluentFlow','m3_day'),('EffluentBOD','mgO2_L'),('EffluentDO','mgO2_L'),('EffluentNH4_BSM1','mgN_L')]:
        node(name,'Variable');g.add((EX[name],EX.hasUnit,EX[unit]))
    for v in ['WWTPInfluentFlow','WWTPInfluentCODLoad','WWTPInfluentNH4Load','CSOFlow','CSOCODLoad','CSONH4Load']:
        g.add((EX.DynamicSewerModel,EX.hasOutput,EX[v]))
    for m in ['BSM1Model','WWTPScreeningModel']:
        for v in ['WWTPInfluentFlow','WWTPInfluentCODLoad','WWTPInfluentNH4Load']:
            g.add((EX[m],EX.hasInput,EX[v]))
        for v in ['EffluentFlow','EffluentBOD','EffluentDO']:
            g.add((EX[m],EX.hasOutput,EX[v]))
    for v in ['EffluentFlow','EffluentBOD','EffluentDO','EffluentNH4','EffluentNH4_BSM1','CSOFlow','CSOCODLoad','CSONH4Load']:
        g.add((EX.RiverModel,EX.hasInput,EX[v]))
    g.add((EX.BSM1Model,EX.hasOutput,EX.EffluentNH4_BSM1))
    g.add((EX.WWTPScreeningModel,EX.hasOutput,EX.EffluentNH4))
    g.add((EX.EffluentNH4_BSM1,EX.producedBy,EX.BSM1Model))
    g.add((EX.EffluentNH4_BSM1,EX.hasColumn,Literal('SNH')))
    g.add((EX.EffluentNH4_BSM1,EX.hasDataSource,EX.SimulationResults))
    for v in ['RiverDO','RiverNH4']:
        g.add((EX.RiverModel,EX.hasOutput,EX[v]))
    for prop in ['producedBy']:
        g.add((EX[prop],RDF.type,OWL.ObjectProperty))
    g.add((EX.hasColumn,RDF.type,OWL.DatatypeProperty))
    return g

def query_table(graph,sparql):
    import pandas as pd
    result=graph.query(sparql)
    return pd.DataFrame([tuple(str(x).split('#')[-1] if x is not None else '' for x in row) for row in result],columns=[str(x) for x in result.vars])

def infer_subclasses(graph):
    """Small forward-chaining RDFS subclass inference; returns *new* graph."""
    g=Graph();[g.add(t) for t in graph];g.bind('w',EX)
    changed=True
    while changed:
        before=len(g)
        for child,parent in list(g.subject_objects(RDFS.subClassOf)):
            for ancestor in g.objects(parent,RDFS.subClassOf):g.add((child,RDFS.subClassOf,ancestor))
            for entity in g.subjects(RDF.type,child):g.add((entity,RDF.type,parent))
        changed=len(g)!=before
    return g
