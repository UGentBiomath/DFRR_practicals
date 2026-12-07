"""Selected original household functions from models_kg.py; control equations retained.
The teaching adapter applies events at daily boundaries and records their transfers.
"""
import numpy as np
from scipy.integrate import solve_ivp
def initialize_parameters(A_roof, months):
    # Constants
    Raincf = 0.81
    IE = 2.3  # Number of people per household
    RO_rec = 0.8
    MBR_rec = 0.9
    RO_rem = 0.99
    MBR_rem = 0.99
    lvl_of_PW = 0.2

    # Tank volumes and thresholds (m³)
    RW_capacity = 10  # Rainwater tank capacity in m³
    PW_capacity = 1   # Potable water tank capacity in m³
    PGW_capacity = 1  # Purified greywater tank capacity in m³
    BW_capacity = 10  # Blackwater tank capacity in m³
    BW_emptying_threshold = 0.95 * BW_capacity  # Threshold for BW tank emptying in m³
    Excess_RW = 0 # excess water in case of heavy rain

    # Contamination parameters
    RWCONT = 7.7 * 1000 # Rainwater concentration in mg/m^3 
    initCONTtankPGW = 10 * 1000  # Initial contamination in PGW tank in mg/m^3
    molar_mass_chloride = 35.45  # Molar mass of Cl⁻ in g/mol
    C_PGW_limit = 350  * 1000  # Contaminant concentration limit in PGW in mg/m³

    # Contaminant concentrations (Chloride, Friedler, 2004) in g/m³
    BTCONT = 166  # Bath
    SHCONT = 284  # Shower
    BSCONT = 237  # Bathroom sink
    WMCONT = 450  # Washing machine
    DWCONT = 716  # Dishwasher
    KSCONT = 223  # Kitchen sink

    # Household consumption (m³/day) #------------------------------------------------------------------------new test per hour
    conv = (1 / 1000) * IE / 1  # Convert liters per person per day to m³/day
    Q_BT = 5.1 * conv  # Bath, m³/day
    Q_SH = 23.8 * conv  # Shower, m³/day
    Q_BS = 9.4 * conv  # Bathroom sink, m³/day
    Q_WM = 16.6 * conv  # Washing machine and handwash clothes, m³/day
    Q_DW = 2.3 * conv  # Dishwasher, m³/day
    Q_KS = 17.1 * conv  # Kitchen sink (incl food & drinks & manual dishwashing), m³/day
    Q_TL = 21.3 * conv  # Toilet, m³/day
    Q_CL = (5.8 * conv) / IE  # Cleaning, m³/day (assumed not to increase with IE)
    Q_BTSH = Q_BT + Q_SH  # Bath & Shower, m³/day

    # Calculation of contaminant concentrations
    BTSHCONT = (Q_BT * BTCONT + Q_SH * SHCONT) / (Q_BT + Q_SH)  # mg/m³
    M_GW_Prod = (BTSHCONT +
                Q_BS * BSCONT +
                Q_WM * WMCONT +
                Q_DW * DWCONT +
                Q_KS * KSCONT)  # Total mass of contaminants in PGW, mg/m³ * m³/day = mg/day
    Q_GW_Prod = Q_BTSH + Q_BS + Q_WM + Q_DW + Q_KS  # Total greywater production, m³/day
    C_GW_Prod = M_GW_Prod / Q_GW_Prod  # Contaminant concentration in PGW, mg/m³

    # Other parameters
    Q_INFIL = 0.1 / 30
    max_PURGE_rate = 1  # 2.9 / 30
    PURGE = 0 # max_PURGE_rate / 20

    # Initial conditions assuming tanks start full
    initial_conditions = [RW_capacity, PW_capacity / 10000, PGW_capacity / 10000, 0, initCONTtankPGW]  # BW starts empty

    return {
        'Raincf': Raincf, 'IE': IE, 'A_roof': A_roof, 'RO_rec': RO_rec, 'MBR_rec': MBR_rec,
        'RO_rem': RO_rem, 'MBR_rem': MBR_rem, 'lvl_of_PW': lvl_of_PW, 'RW_capacity': RW_capacity,
        'PW_capacity': PW_capacity, 'PGW_capacity': PGW_capacity, 'BW_capacity': BW_capacity,
        'BW_emptying_threshold': BW_emptying_threshold, 'RWCONT': RWCONT, 'C_PGW_limit': C_PGW_limit,
        'BTSHCONT': BTSHCONT, 'M_GW_Prod': M_GW_Prod, 'Q_GW_Prod': Q_GW_Prod,
        'C_GW_Prod': C_GW_Prod, 'Q_INFIL': Q_INFIL, 'PURGE': PURGE, 'initial_conditions': initial_conditions,
        'Q_TL': Q_TL, 'Q_P_WUse': Q_BS + Q_KS, 'Q_GW_Use': Q_BTSH + Q_WM + Q_TL + Q_CL, 'max_PURGE_rate': max_PURGE_rate, 'Excess_RW': Excess_RW, 'months': months
    }

def mass_balance(t, y, flows_from_RW, RO_parameters, average_daily_harvested_rainfall, garden_usage, params, flag):
    RW, PW, PGW, BW, C_PGW = y  # Unpacking the tank volumes and contaminant concentration

    # Access RO_rec and RO_rem from the dictionary
    RO_rec = RO_parameters['RO_rec']
    RO_rem = RO_parameters['RO_rem']
    MBR_rec = params['MBR_rec']
    MBR_rem = params['MBR_rem']

    # Ensure PGW is not zero to avoid division by zero
    PGW_safe = max(PGW, 1e-6)

    # Dynamic garden water usage
    day_index = int(round(t)) % len(garden_usage)
    Q_RWUse = garden_usage[day_index]

    # [Q_RWPW, Q_RWPGW] = flowrates_from_RW(PW, RW, PGW, params['PW_capacity'], params['PGW_capacity'], params['lvl_of_PW'], flag)
    [Q_RWPW, Q_RWPGW] = flows_from_RW

    
    # **Calculate Qf_in and cf_in for RO model**
    #Qf_in = float(Q_RWPW) * 24  # Feed flow rate to RO [m³/h]
  

    # **Call run_RO_model**
    #results = run_RO_model(Qf_in, params['c_rain'])

    # **Update RO_rec and RO_rem**
    #RO_rec = float(results['recovery'])
    #RO_rem = float(results['rejection'])

    # Rainwater tank dynamics
    RW_inflow = average_daily_harvested_rainfall[day_index]  # Total inflow into RW tank
    RW_outflow = Q_RWUse + Q_RWPW + Q_RWPGW  # Total outflow from RW tank

    # PGW tank dynamics
    PGW_inflow = MBR_rec * params['Q_GW_Prod'] + RO_rec * Q_RWPGW  # Total inflow into PGW tank
    PGW_outflow = params['Q_GW_Use'] + params['PURGE']  # Total outflow from PGW tank

    # Differential equations for tank volumes
    dRW_dt = RW_inflow - RW_outflow
    dPW_dt = RO_rec * (Q_RWPW) - params['Q_P_WUse']
    dPGW_dt = PGW_inflow - PGW_outflow
    dBW_dt = (
        params['Q_TL'] + (1 - RO_rec) * (Q_RWPW) + (1 - RO_rec) * Q_RWPGW + (1 - MBR_rec) * params['Q_GW_Prod']
    )

    # Parameters for contaminant concentration
    C_GW_in = params['C_GW_Prod']  # Contaminant concentration in incoming greywater (mg/m³)
    C_RO_in = params['RWCONT']  # Contaminant concentration in RO inflow (if applicable)

    # Influent mass from MBR
    Influent_mass_MBR = MBR_rec * params['Q_GW_Prod'] * C_GW_in * (1 - MBR_rem)

    # Influent mass from RO (if applicable)
    Influent_mass_RO = RO_rec * Q_RWPGW * C_RO_in * (1 - RO_rem)

    # Total Influent Mass Rate
    Influent_mass_rate = Influent_mass_MBR + Influent_mass_RO

    # Effluent mass rate
    Effluent_mass_rate = params['Q_GW_Use'] * C_PGW

    # Differential equation for contaminant concentration
    dC_PGW_dt = (Influent_mass_rate - Effluent_mass_rate - C_PGW * dPGW_dt) / PGW_safe

    return [dRW_dt, dPW_dt, dPGW_dt, dBW_dt, dC_PGW_dt]

def flowrates_from_RW(PW, RW, PGW, PW_capacity, PGW_capacity, lvl_of_PW, flag):
    if flag:
        Q_RWPW = 0.8 * PW_capacity
        Q_RWPGW = 0.2 * PW_capacity
    else:
        if PW < 0:
            PW = 0
        RW_PW_Fill = PW_capacity - PW 
        RW_PGW_Fill = PGW_capacity - PGW

        # New condition: If PW tank is more than 20% full, do not refill it.
        if PW > lvl_of_PW * PW_capacity:
            Q_RWPW = 0
        else:
            # Calculate how much RW can go into PW tank
            Q_RWPW = min(RW, RW_PW_Fill)

        # Calculate flow to PGW tank
        remaining_RW = RW - Q_RWPW
        # New condition: If PGW tank is more than 20% full, do not refill it.
        if PGW > lvl_of_PW * PGW_capacity:
            Q_RWPGW = 0
        else:
            Q_RWPGW = min(remaining_RW, RW_PGW_Fill) if RW_PGW_Fill > 0 else 0

    return Q_RWPW, Q_RWPGW

def purge_pgw_tank(PGW_volume, C_PGW_limit, C_PGW, max_PURGE_rate):
    """
    Purges water from the PGW tank when contaminant concentration exceeds the limit.
    Attempts to purge the entire PGW tank volume or up to max_PURGE_rate, whichever is less.
    
    Parameters:
    - PGW_volume (float): Current volume in the PGW tank.
    - C_PGW_limit (float): Contaminant concentration limit.
    - C_PGW (float): Current contaminant concentration in PGW.
    - max_PURGE_rate (float): Maximum allowable purge rate.
    
    Returns:
    - PGW_volume (float): Updated PGW volume after purging.
    - actual_PURGE (float): Actual amount purged.
    """
    if C_PGW > C_PGW_limit:
        # Attempt to purge the entire PGW tank or up to the max_PURGE_rate
        actual_PURGE = min(PGW_volume, max_PURGE_rate)
        PGW_volume -= actual_PURGE
    else:
        actual_PURGE = 0  # No purging needed
    
    return PGW_volume, actual_PURGE

def cap_tank_volume(volume, capacity):
    return min(volume, capacity)

def empty_bw_tank(BW_volume, emptying_threshold):
    if BW_volume > emptying_threshold:
        return 0
    else:
        return BW_volume

def refill_rw_tank(RW_volume, capacity):
    if RW_volume < capacity * 0.05:
        if RW_volume < 0:
            return capacity
        else:
            return capacity - RW_volume
    else:
        return RW_volume

def conditional_checks(y, params, flag):
    RW, PW, PGW, BW, C_PGW = y  # Unpacking the tank volumes and contaminant concentration

    # Ensure volumes do not go negative
    PW = max(PW, 0)
    PGW = max(PGW, 0)
    RW = max(RW, 0)
    BW = max(BW, 0)

    # Cap PGW and RW volumes to their capacities
    PGW = cap_tank_volume(PGW, params['PGW_capacity'])
    RW = cap_tank_volume(RW, params['RW_capacity'])

    # control the flowrates from RW
    [Q_RWPW, Q_RWPGW] = flowrates_from_RW(PW, RW, PGW, params['PW_capacity'], params['PGW_capacity'], params['lvl_of_PW'], flag)
    flows_from_RW = [Q_RWPW, Q_RWPGW]

    # Purge PGW tank if contaminant levels are high
    PGW, actual_PURGE = purge_pgw_tank(PGW, C_PGW_limit=params['C_PGW_limit'], C_PGW=C_PGW, max_PURGE_rate=params['max_PURGE_rate'])

    BW = empty_bw_tank(BW, params['BW_emptying_threshold'])
    #PGW = purge_pgw_tank(PGW,  params['PURGE'],  params['C_PGW_limit'], C_PGW)
    #PGW = empty_pgw_tank(PGW, params['PGW_capacity'])
    #RW = empty_pgw_tank(RW, params['RW_capacity'])
    RW = refill_rw_tank(RW, params['RW_capacity'])  # Refill mechanism
   
    params['PURGE'] = actual_PURGE

    y = [RW, PW, PGW, BW, C_PGW]
    return y, flows_from_RW
