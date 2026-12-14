"""Rainwater sizing model with demand-driven mains backup. It is an alternative model to P4.

Uses P4 demand, collection and recovery assumptions but replaces the full
multi-tank ODE by a daily rainwater balance for the B1/B2 design exercises.
The original P4 household adapter and all integrated simulations are untouched.
All volumes are m3 per daily interval; rainfall is mm/day.
"""
import numpy as np
import pandas as pd
from integrated_water_systems.household_core import initialize_parameters


def _demand_parameters(days):
    p = initialize_parameters(40., max(1, int(np.ceil(days / 30))))
    # Fixed greywater recovery offsets part of non-potable indoor demand.
    greywater_used = min(p['Q_GW_Use'], p['MBR_rec'] * p['Q_GW_Prod'])
    indoor = p['Q_P_WUse'] + p['Q_GW_Use'] - greywater_used
    return p['Raincf'], p['RO_rec'], .015, indoor, greywater_used


def household_scales(days):
    """Fixed reference scales: 200 EUR/year and no-rain mains demand (m3)."""
    if int(days) != days or days < 1:
        raise ValueError('Use a positive integer number of days')
    _, _, garden, indoor, _ = _demand_parameters(days)
    return 200., days * (garden + indoor)


def simulate_design_household(rainfall_mm_day, tank_m3, roof_m2):
    """Daily sizing balance, initially empty, unlimited demand-driven mains backup.

    Rain is collected before daily demand is served. Available rainwater serves
    garden demand first and then the residual indoor demand at fixed RO recovery.
    Mains supplies only the remaining demand directly, never the rainwater tank.
    This is a reduced quantity-only design model, not a water-quality assessment
    or a substitute for the full P4 household model.
    """
    rain = np.asarray(rainfall_mm_day, dtype=float)
    if (rain.ndim != 1 or len(rain) == 0 or not np.isfinite(rain).all()
            or (rain < 0).any()):
        raise ValueError('Rainfall must be a nonempty nonnegative finite series')
    if not np.isfinite([tank_m3, roof_m2]).all() or tank_m3 < 0 or roof_m2 < 0:
        raise ValueError('Tank and collection area must be nonnegative and finite')
    collection, recovery, garden, indoor, greywater_used = _demand_parameters(len(rain))
    storage = 0.
    rows = []
    for day, rainfall in enumerate(rain):
        start = storage
        harvested = collection * roof_m2 * rainfall / 1000.
        available = start + harvested
        overflow = max(0., available - tank_m3)
        available = min(tank_m3, available)
        garden_served = min(garden, available)
        ro_feed = min(indoor / recovery, available - garden_served)
        indoor_served = recovery * ro_feed
        storage = max(0., available - garden_served - ro_feed)
        imports = max(0., garden - garden_served) + max(0., indoor - indoor_served)
        rows.append(dict(day=day, rainfall_mm=rainfall, RW_start=start, RW=storage,
                         rain_harvested=harvested, overflow=overflow,
                         garden_rainwater= garden_served, ro_feed=ro_feed,
                         ro_reject=(1-recovery)*ro_feed, indoor_rainwater=indoor_served,
                         greywater_used=greywater_used, potable_import=imports,
                         shortage=0., demand_after_greywater=garden+indoor,
                         rainwater_balance_residual=start+harvested-overflow-garden_served-ro_feed-storage))
    return pd.DataFrame(rows)


def evaluate_household_design(rain, tank_m3, roof_m2):
    """Shared candidate evaluation for differential evolution and Pareto grid."""
    h = simulate_design_household(rain, tank_m3, roof_m2)
    return dict(tank_m3=float(tank_m3), roof_m2=float(roof_m2),
                design_cost=35*tank_m3+.9*roof_m2,
                imports_m3=float(h.potable_import.sum()),
                shortage_m3=float(h.shortage.sum()), final_RW_m3=float(h.RW.iloc[-1]),
                overflow_m3=float(h.overflow.sum()),
                useful_rainwater_m3=float(h.garden_rainwater.sum()+h.indoor_rainwater.sum()))
