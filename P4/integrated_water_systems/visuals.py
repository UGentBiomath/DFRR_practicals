"""Plotting helpers keep notebook cells short; return matplotlib figures."""
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from rdflib import RDF
from .ontology import EX

def plot_graph(graph,households=4):
    keep={EX.District,EX.SewerNetwork,EX.CSOOutlet,EX.CentralWWTP,EX.ReceivingRiver}
    keep.update(EX[f'Household{i:02d}'] for i in range(households))
    edges=[(str(s).split('#')[-1],str(o).split('#')[-1]) for s,p,o in graph if p in [EX.contains,EX.dischargesTo] and s in keep and o in keep]
    nxg=nx.DiGraph();nxg.add_edges_from(edges)
    fig,ax=plt.subplots(figsize=(11,5))
    pos=nx.spring_layout(nxg,seed=13)
    nx.draw_networkx(nxg,pos,ax=ax,node_size=1800,font_size=8,arrows=True,arrowsize=16,node_color='#c9e5f0',edge_color='#7a8791')
    ax.set_title('Selected water-system topology (knowledge graph)');ax.axis('off');fig.tight_layout();return fig

def plot_rainfall(frame):
    fig,ax=plt.subplots(figsize=(10,3));ax.bar(frame.date,frame.rain_mm,width=.8);ax.set(xlabel='Date',ylabel='Rainfall (mm/day)',title='Historical daily rainfall');ax.tick_params(axis='x',rotation=45);fig.tight_layout();return fig

def plot_household(frame,title='Household tanks'):
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for c in ['RW','PW','PGW','BW']:axes[0].plot(frame.day,frame[c],label=c)
    axes[0].set(ylabel='Volume (m³)',title=title);axes[0].legend(ncol=4)
    axes[1].bar(frame.day,frame.rain_harvested,label='Harvested rain',alpha=.7)
    axes[1].bar(frame.day,frame.potable_import,label='External potable supply',alpha=.7)
    axes[1].set(xlabel='Day',ylabel='m³/day');axes[1].legend();fig.tight_layout();return fig

def plot_scenarios(results):
    fig,ax=plt.subplots(figsize=(10,4))
    for name,f in results.items():ax.plot(f.day,f.RW,label=name)
    ax.set(xlabel='Day',ylabel='RW tank (m³)',title='Historical rainfall scenario comparison');ax.legend();fig.tight_layout();return fig

def plot_neighbourhood(houses,nb):
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    axes[0,0].plot(nb.day,nb.Q_sewer);axes[0,0].set(title='Sewer discharge',ylabel='m³/day')
    axes[0,1].plot(nb.day,nb.potable_import);axes[0,1].set(title='Potable supply',ylabel='m³/day')
    axes[1,0].hist(houses.groupby('household').potable_import.sum(),bins=10);axes[1,0].set(title='Household potable supply volumes',xlabel='m³')
    axes[1,1].plot(nb.day,nb.bw_to_sewer);axes[1,1].set(title='Blackwater emptying events',xlabel='Day',ylabel='m³/day')
    fig.tight_layout();return fig

def plot_sewer(sewer):
    fig,ax=plt.subplots(figsize=(10,3));ax.plot(sewer.day,sewer.Q_total_in,label='Inflow');ax.plot(sewer.day,sewer.Q_to_WWTP,label='To WWTP');ax.fill_between(sewer.day,0,sewer.Q_CSO,alpha=.4,label='CSO');ax.legend();ax.set(xlabel='Day',ylabel='m³/day',title='Instantaneous sewer capacity / CSO');fig.tight_layout();return fig

def plot_integrated(result):
    fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=False)
    ax[0].plot(result.wwtp_influent.t,result.wwtp_influent.SNH,label='WWTP influent');ax[0].plot(result.effluent.t,result.effluent.SNH,label='WWTP effluent');ax[0].set(ylabel='NH4-N (mg/L)');ax[0].legend()
    ax[1].plot(result.sewer.day,result.sewer.Q_CSO);ax[1].set(ylabel='CSO (m³/day)')
    ax[2].plot(result.river.t,result.river.NH4_N,label='NH4-N');ax[2].plot(result.river.t,result.river.DO,label='DO');ax[2].set(xlabel='Day',ylabel='mg/L');ax[2].legend();fig.tight_layout();return fig

def plot_dynamic_sewer(frame):
    """Subdaily tank storage, CSO discharge and synthetic rainfall pulses."""
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
    for node in ('S1','S2','S3'):
        axes[0].plot(frame.t,frame[f'V_{node}_m3'],label=node)
    axes[0].set(ylabel='Storage (m³)',title='Dynamic sewer storage');axes[0].legend(ncol=3)
    axes[1].plot(frame.t,frame.Q_to_WWTP_m3,label='To WWTP')
    axes[1].fill_between(frame.t,0,frame.Q_CSO_m3,alpha=.5,label='CSO')
    axes[1].set(ylabel='Volume / time step (m³)');axes[1].legend()
    axes[2].bar(frame.t,frame.rain_mm_step,width=(frame.t.iloc[1]-frame.t.iloc[0])*.85)
    axes[2].set(xlabel='Time (days)',ylabel='Rainfall (mm/step)')
    fig.tight_layout();return fig

def plot_sewer_network(params=None,highlight_edges=()):
    from .sewer_dynamic import sewer_graph
    g=sewer_graph(params)
    pos={'S1':(0,0),'S2':(1,0),'S3':(2,0),'WWTP':(3,0)}
    fig,ax=plt.subplots(figsize=(9,2.8))
    nx.draw_networkx_nodes(g,pos,ax=ax,node_size=1700,node_color='#cde7ed')
    nx.draw_networkx_labels(g,pos,ax=ax,font_size=10)
    edges=list(g.edges)
    nx.draw_networkx_edges(g,pos,ax=ax,arrows=True,arrowsize=20,edge_color=['#d05b56' if i in highlight_edges else '#6b8190' for i in range(len(edges))],width=2.5,node_size=1700)
    labels={(a,b):f"{g[a][b]['capacity_m3_day']:.1f} m³/d" for a,b in edges}
    nx.draw_networkx_edge_labels(g,pos,edge_labels=labels,ax=ax,font_size=8)
    ax.set_xlim(-.4,3.4);ax.set_ylim(-.45,.5);ax.axis('off');ax.set_title('Conceptual directed sewer graph');fig.tight_layout();return fig


def plot_stage(result):
    """Visualise the most recently coupled subsystem without exposing imports."""
    if result.stage=='household':return plot_neighbourhood(result.households,result.neighbourhood)
    if result.stage=='sewer':return plot_dynamic_sewer(result.sewer_subdaily)
    if result.stage=='wwtp':
        fig,ax=plt.subplots(2,1,figsize=(10,5),sharex=True)
        for d,name in [(result.wwtp_influent,'Influent'),(result.effluent,'Effluent')]:
            ax[0].plot(d.t,d.Q,label=name);ax[1].plot(d.t,d.SNH,label=name)
        ax[0].set(ylabel='Flow (m³/d)',title=f'WWTP ({result.mode})');ax[1].set(xlabel='Day',ylabel='NH4-N (mg/L)')
        for a in ax:a.legend();a.grid(alpha=.2)
        fig.tight_layout();return fig
    fig,ax=plt.subplots(2,2,figsize=(11,6),sharex=False)
    ax[0,0].plot(result.neighbourhood.day,result.neighbourhood.potable_import);ax[0,0].set(title='Household imports',ylabel='m³/d',xlabel='Day')
    f=result.sewer_subdaily;ax[0,1].plot(f.t,f.Q_CSO_m3*result.scenario.steps_per_day);ax[0,1].set(title='CSO discharge',ylabel='m³/d',xlabel='Day')
    ax[1,0].plot(result.wwtp_influent.t,result.wwtp_influent.SNH,label='Influent');ax[1,0].plot(result.effluent.t,result.effluent.SNH,label='Effluent');ax[1,0].set(title=f'WWTP ({result.mode})',ylabel='NH4-N (mg/L)',xlabel='Day');ax[1,0].legend()
    ax[1,1].plot(result.river.t,result.river.DO,label='DO');ax[1,1].plot(result.river.t,result.river.NH4_N,label='NH4-N');ax[1,1].set(title='River response',ylabel='mg/L',xlabel='Day');ax[1,1].legend()
    for a in ax.flat:a.grid(alpha=.2)
    fig.tight_layout();return fig


def plot_comparison(results,variable='DO'):
    """Compare named scenarios on a selected output. Units are explicit."""
    options={'DO':('river','t','DO','River DO (mg O₂/L)'),
      'NH4':('river','t','NH4_N','River NH4-N (mg N/L)'),
      'effluent_NH4':('effluent','t','SNH','Effluent NH4-N (mg N/L)'),
      'CSO':('sewer','day','Q_CSO','CSO (m³/d)'),
      'potable':('neighbourhood','day','potable_import','Potable import (m³/d)'),
      'sewer':('neighbourhood','day','Q_sewer','Household discharge (m³/d)')}
    if variable not in options:raise ValueError(f'Choose from {tuple(options)}')
    table,x,y,label=options[variable];fig,ax=plt.subplots(figsize=(10,3.8))
    for name,r in results.items():
        d=getattr(r,table)
        if d is None:raise ValueError(f'{name} does not contain {table}')
        ax.plot(d[x],d[y],label=name)
    ax.set(xlabel='Day',ylabel=label);ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();return fig


def plot_series(frame,unit='',title='Retrieved time series'):
    col=[c for c in frame if c!='t']
    if len(col)!=1:raise ValueError('Expected t and one variable')
    fig,ax=plt.subplots(figsize=(10,3.5));ax.plot(frame.t,frame[col[0]],color='#377eb8')
    ax.set(title=title,xlabel='Day',ylabel=f'{col[0]} ({unit})' if unit else col[0]);ax.grid(alpha=.2);fig.tight_layout();return fig
