"""Reusable plotting helpers. Each returns a Matplotlib Figure.

Use integrated_water.show(fig) in notebooks to display and close a figure.
"""
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

def plot_continuous(solution, budget, x_weight):
    """Show objective contours, feasible region and optimal decision."""
    x, y = np.meshgrid(np.linspace(0,5,101),np.linspace(0,5,101))
    fig, ax = plt.subplots(figsize=(6,4))
    ax.contourf(x,y,(x+y<=budget).astype(float),levels=[.5,1.5],colors=['#dcefe4'])
    ax.contour(x,y,x_weight*(x-3)**2+(y-2)**2,levels=12,colors='gray',linewidths=.7)
    ax.plot(3,2,'x',label='Unconstrained optimum'); ax.plot(*solution.x,'ro',label='Constrained optimum')
    ax.set(xlabel='x',ylabel='y',xlim=(0,5),ylim=(0,5));ax.legend()
    return fig


def plot_household_search(history, best, design_days):
    """Show evaluated sizing candidates and the selected design."""
    fig, ax = plt.subplots(figsize=(6,4))
    p = ax.scatter(history.design_cost,history.imports_m3,c=history.tank_m3,cmap='viridis')
    ax.scatter(best['design_cost'],best['imports_m3'],marker='*',s=180,color='red',label='Selected')
    ax.set(xlabel='Annualised design cost proxy (EUR/year)',ylabel=f'{design_days}-day potable imports (m³)');ax.legend();fig.colorbar(p,label='Tank (m³)')
    return fig


def plot_household_trajectory(h, tank_capacity):
    """Show rainfall, storage and direct mains backup."""
    fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
    axes[0].bar(h.day+1,h.rainfall_mm,color='steelblue');axes[0].set_ylabel('Rain (mm/d)')
    axes[1].plot(np.arange(len(h)+1),np.r_[0.,h.RW],color='steelblue',label='End-of-day storage')
    axes[1].axhline(tank_capacity,ls='--',color='gray',label='Tank capacity');axes[1].set_ylabel('Stored water (m³)');axes[1].legend()
    axes[2].bar(h.day+1,h.potable_import,color='darkorange',label='Direct mains backup');axes[2].set(xlabel='Day',ylabel='Mains (m³/d)');axes[2].legend()
    fig.tight_layout()
    return fig


def plot_capacity_sensitivity(fixed_roof, roof_limit, design_days):
    """Compare imports and overflow at a fixed collection area."""
    fig,ax=plt.subplots(figsize=(7,3.5))
    ax.plot(fixed_roof.tank_m3,fixed_roof.imports_m3,'o-',color='steelblue',label='Potable imports')
    ax.plot(fixed_roof.tank_m3,fixed_roof.overflow_m3,'s--',color='darkorange',label='Tank overflow')
    ax.set(xlabel='Tank capacity (m³)',ylabel=f'Volume over {design_days} days (m³)',title=f'Fixed collection area = {roof_limit:g} m²');ax.legend();fig.tight_layout()
    return fig


def plot_household_pareto(feasible_h, front, pick, pick_eps, import_limit, design_days, epsilon_marker_size=100):
    """Show sampled front, weighted choice and epsilon-constrained choice."""
    fig, ax = plt.subplots(figsize=(7,4))
    ax.scatter(feasible_h.design_cost,feasible_h.imports_m3,c='gray',alpha=.5,label='Feasible grid')
    ax.plot(front.design_cost,front.imports_m3,'o-',color='seagreen',label='Sampled Pareto front')
    if pick is not None:
        ax.scatter(pick.design_cost,pick.imports_m3,marker='*',s=170,label='Weighted choice')
    if pick_eps is not None:
        ax.scatter(pick_eps.design_cost,pick_eps.imports_m3,marker='D',s=epsilon_marker_size,label='Epsilon choice')
    ax.axhline(import_limit,ls='--',color='orange',label='Import limit')
    ax.set(xlabel='Annualised design cost (EUR/year)',ylabel=f'Potable imports (m³/{design_days} days)');ax.legend()
    return fig


def plot_wwtp_tradeoff(ranked):
    """Show aeration energy and ammonium load of evaluated settings."""
    fig,ax=plt.subplots(figsize=(6,4));ax.scatter(ranked.energy_kWh_d,ranked.nh4_kg,c=ranked.feasible.map({True:'green',False:'gray'}))
    for row in ranked.itertuples():ax.annotate(f'{row.kla:g}',(row.energy_kWh_d,row.nh4_kg))
    ax.set(xlabel='Estimated aeration energy (kWh/d)',ylabel='Effluent NH4-N (kg/7 days)')
    return fig


def plot_pump_schedule(pump_table, initial_storage, minimum_storage, tank_capacity):
    """Show electricity tariff, pump operation and storage trajectory."""
    hours=np.r_[pump_table.hour,24]
    fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
    axes[0].stairs(pump_table.price,hours); axes[0].set_ylabel('EUR/kWh')
    axes[1].stairs(pump_table.pump_on,hours); axes[1].set(ylabel='Pump on',yticks=[0,1])
    axes[2].plot(hours,np.r_[initial_storage,pump_table.storage_end],'o-')
    for level in [minimum_storage,tank_capacity]: axes[2].axhline(level,color='gray',ls='--')
    axes[2].set(xlabel='Hour',ylabel='Storage (m³)',xticks=hours)
    fig.tight_layout()
    return fig


def plot_water_allocation(flows):
    """Show source contributions to each consumer."""
    ax = flows.T.plot.bar(stacked=True,figsize=(7,4),ylabel='Allocated flow (m³/d)',rot=0)
    fig = ax.figure
    return fig


def plot_robust_scores(world_scores, chosen_strategies):
    """Compare selected strategies across environmental worlds."""
    fig,ax=plt.subplots(figsize=(8,4))
    for key in dict.fromkeys(chosen_strategies.values()):
        criteria=', '.join(c for c,k in chosen_strategies.items() if k==key)
        ax.plot(world_scores.columns,world_scores.loc[key],marker='o',label=f'{criteria}: {key}')
    ax.set(ylabel='Common normalised weighted score');ax.legend();ax.tick_params(axis="x", labelrotation=15);fig.tight_layout()
    return fig


def plot_route(G, path):
    """Draw the selected route with separated labels at crossing edges."""
    pos = {'CentralWWTP': (0,0), 'RouteA': (1,1), 'RouteB': (1,-1),
           'RouteC': (2,1), 'RouteD': (2,-1), 'Industry': (3,0)}
    labels = {'CentralWWTP': 'WRRF\n(S)', 'RouteA': 'A', 'RouteB': 'B',
              'RouteC': 'C', 'RouteD': 'D', 'Industry': 'Industry\n(T)'}
    fig, ax = plt.subplots(figsize=(9,4))
    nx.draw_networkx(G, pos, labels=labels, ax=ax, node_color='#dbeaf3',
                     node_size=2100, font_size=10, arrows=True, edge_color='#8798a5')
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=list(zip(path,path[1:])),
                           edge_color='#22865a', width=3, arrows=True, node_size=2100)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G,'weight'),
                                 label_pos=.33, ax=ax, font_size=10)
    ax.margins(.13)
    ax.set_title('Reclaimed water conveyance — minimum-cost route')
    ax.set_axis_off()
    fig.tight_layout()
    return fig
