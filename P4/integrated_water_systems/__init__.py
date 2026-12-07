"""Public student interface for Practical 4. Import once: import p4 as water."""
from dataclasses import replace
from copy import deepcopy
from pathlib import Path
from rdflib import RDF,RDFS,OWL,Literal
from .ontology import EX,build_graph,infer_subclasses
from .rainfall_db import query_rainfall,representative_years,year_statistics,initialize_database
from .household_adapter import HouseholdConfig,simulate_household
from .interfaces import QUALITY,to_asm1,node_boundary
from .sewer_dynamic import SewerParameters,subdaily_rainfall
from .river_dynamics import RiverParameters
from .integrated import Scenario,run,household_stage,sewer_stage,wwtp_stage,river_stage,indicators,balances
from .workflows import (query,assignment_from_graph,roofs_from_graph,move_household,rainfall_from_graph,
    sewer_parameters_from_graph,scenario_set,compare,run_cached,list_results,load_result,save_result,query_or_simulate,RESULTS,reference_scenario,full_scenarios,load_initial_state)
from .visuals import (plot_graph,plot_household,plot_rainfall,plot_sewer_network,plot_stage,plot_comparison,plot_dynamic_sewer,plot_series)

def table(records):
    import pandas as pd
    return pd.DataFrame(records)

def show(fig):
    import matplotlib.pyplot as plt
    from IPython.display import display
    display(fig);plt.close(fig)

def rain(start='2020-01-01',days=30):
    return tuple(query_rainfall(start,days).rain_mm.to_numpy(float))
