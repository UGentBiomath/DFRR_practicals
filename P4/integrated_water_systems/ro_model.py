"""Original two-stage RO membrane equations, extracted from models_kg.py.
Not invoked by default in the fast neighbourhood exercise; can be called for calibration.
"""
import numpy as np
from scipy.optimize import fsolve
import time
def total_mgL_to_mmol_m3(total_mgL):
    """
    Converts total rainwater concentration in mg/L to mmol/m³ based on assumed ion composition.
    
    Args:
        total_mgL (float): Total concentration of dissolved solids in mg/L.
    
    Returns:
        tuple: (individual concentrations in mmol/m³, total concentration in mmol/m³)
    """
    # Assumed ion composition (% of total mass) and molar masses (g/mol)
    ion_composition = {
        "Na+": {"percentage": 30, "molar_mass": 22.99},  # Sodium
        "Cl-": {"percentage": 30, "molar_mass": 35.45},  # Chloride
        "Ca2+": {"percentage": 20, "molar_mass": 40.08},  # Calcium
        "Mg2+": {"percentage": 10, "molar_mass": 24.31},  # Magnesium
        "K+": {"percentage": 10, "molar_mass": 39.10},  # Potassium
    }
    
    individual_mmol_m3 = {}
    for ion, properties in ion_composition.items():
        # Calculate mg/L for each ion
        ion_mgL = (properties["percentage"] / 100) * total_mgL
        # Convert to mmol/m³
        individual_mmol_m3[ion] = (ion_mgL / properties["molar_mass"]) * 1000
    
    # Sum all concentrations for total mmol/m³
    total_mmol_m3 = sum(individual_mmol_m3.values())
    return individual_mmol_m3, total_mmol_m3

def ROmodel(operationalPar, membranePar, est_0, n):
    # Function body remains the same as before
    # Unpack operational parameters
    R, T, Qf_in, cf_in, rho, eta, Diff, Pf, Pp = operationalPar

    # Unpack membrane parameters
    Atot, ltot, b, Lp, B, nleaves, h, dF, lM, thetasp = membranePar

    # Membrane properties
    vsp = 0.5 * np.pi * dF**2 * lM      # volume spacer [m³]
    vtot = lM**2 * h * np.sin(thetasp * np.pi / 180)   # total volume [m³]
    epsilon = 1 - vsp / vtot            # porosity [-]
    Svsp = 4 / dF                       # specific surface spacer [1/m]
    dh = 4 * epsilon / (2 / h + (1 - epsilon) * Svsp)  # hydraulic diameter [m]

    # Set degree of discretization
    A = Atot / n                         # area of each part
    l = ltot / n                         # length of each part

    # Preallocation of vectors
    Jw = np.zeros(n)                     # solvent flux [m/h]
    Js = np.zeros(n)                     # solute flux [mmol/(m²*h)]
    cp = np.zeros(n)                     # solute concentration at permeate side [mmol/m³]
    deltaPi = np.zeros(n)                # osmotic pressure difference [bar]
    cw = np.zeros(n)                     # solute concentration at membrane interface [mmol/m³]
    Qp = np.zeros(n)                     # permeate flow rate [m³/h]
    Qc = np.zeros(n)                     # concentrate flow rate [m³/h]
    cc = np.zeros(n)                     # solute concentration at concentrate side [mmol/m³]
    cf = np.zeros(n + 1)                 # feed concentration for each discretization
    Qf = np.zeros(n + 1)                 # feed flow for each discretization
    Pfc = np.zeros(n + 1)                # pressure at feed/concentrate side [bar]
    exitflag = np.zeros(n)
    fval = np.zeros((n, 5))

    # Start values
    cf[0] = cf_in
    Qf[0] = Qf_in
    Pfc[0] = Pf

    est = est_0.copy()  # Initial estimates

    for i in range(n):
        # Concentration polarization
        Sc = eta / (rho * Diff)                                   # Schmidt number [-]
        v = Qf[i] / (b * h * epsilon * nleaves)                   # cross flow velocity [m/h]
        Re = rho * v * dh / eta                                   # Reynolds number [-]
        Sh = 0.065 * Re**0.875 * Sc**0.25                         # Sherwood number [-]
        k = Sh * Diff / dh                                        # mass transfer coefficient [m/h]

        # Pressure drop
        lambda_ = 6.23 * Re**-0.3                                 # friction factor [-]
        Pdrop = lambda_ * rho * v**2 * l / (2 * dh) * 1e-5 / 3600**2   # pressure drop [bar]
        deltaP = Pfc[i] - Pdrop / 2 - Pp                          # pressure difference for part i
        Pfc[i + 1] = Pfc[i] - Pdrop                               # pressure for next part

        parameters = [Lp, B, R, T, cf[i], deltaP, k]              # Parameters for equation solver

        # Solve equations using fsolve
        def equations(estim):
            return ROmodel_eq(estim, parameters)

        sol, infodict, ier, mesg = fsolve(equations, est, full_output=True, xtol=1e-8, maxfev=8000)
        exitflag[i] = ier
        fval[i, :] = infodict['fvec']
        est = sol  # Update estimates for next iteration

        # Extract solution
        Jw[i], Js[i], cp[i], deltaPi[i], cw[i] = sol

        # Calculate flows and concentrations
        Qp[i] = Jw[i] * A
        Qc[i] = Qf[i] - Qp[i]
        cc[i] = (cf[i] * Qf[i] - cp[i] * Qp[i]) / Qc[i]
        cf[i + 1] = cc[i]
        Qf[i + 1] = Qc[i]

    # Outputs
    Qp_out = np.sum(Qp)                     # Total permeate flow [m³/h]
    cp_out = np.sum(cp * Qp) / Qp_out       # Average permeate concentration [mmol/m³]
    Qc_out = Qc[-1]                         # Final concentrate flow [m³/h]
    cc_out = cc[-1]                         # Final concentrate concentration [mmol/m³]
    Pc_out = Pfc[-1]                        # Final concentrate pressure [bar]

    return Qc_out, cc_out, Qp_out, cp_out, Pc_out, Jw, Js, cp, cc, deltaPi, cw, exitflag

def ROmodel_eq(estim, parametersRO):
    # Function body remains the same as before
    # Unpack parameters
    Lp, B, R, T, cf, deltaP, k = parametersRO

    # Unpack estimates
    Jw, Js, cp, deltaPi, cw = estim

    # Equations
    f = np.zeros(5)
    f[0] = Jw - Lp * (deltaP - deltaPi)                            # Water flux equation
    f[1] = Js - B * (cw - cp)                                      # Solute flux equation
    f[2] = deltaPi - 2 * (cw - cp) * R * T * 1e-5                  # Osmotic pressure equation
    f[3] = Js - Jw * cp                                            # Relation between water and solute flux
    f[4] = np.exp(Jw / k) - (cw - cp) / (cf - cp)                  # Concentration polarization

    return f

def run_RO_model(Qf_in, cf_in):
    """
    Function to run the RO model computations and plotting.

    Inputs:
        Qf_in: Feed flow rate [m³/h]
        cf_in: Solute concentration at feed side [mmol/m³]
    """
    # Start clock
    start_time = time.time()

    # Constants
    R = 8.31e-3  # [J/(mmol*K)]

    # Input variables
    T = 296.98                      # Temperature [K]
    # Qf_in and cf_in are passed as inputs
    rho = 997                       # Density [kg/m³]
    eta = 0.9143e-3 * 3600          # Dynamic viscosity [kg/(m*h)]
    Pf = 8.54                       # Feed pressure [bar]
    Pp = 3.05                       # Permeate pressure [bar]
    Diff = 1.7e-9 * 3600            # Diffusion coefficient [m²/h]
    Rm = 74                         # Membrane resistance [h²*bar/kg]
    Lp = 1 / (Rm * eta)             # Water permeability constant [m/(h*bar)]
    B = 6.5e-8 * 3600               # Solute permeability constant [m/h]

    # Membrane parameters
    A_active = 40.9                 # Active membrane area [m²]
    l_enveloppe = 0.965             # Length of a membrane envelope [m]
    b_enveloppe = 0.85              # Width of a membrane envelope [m]
    nleaves = 28                    # Number of leaves in one element
    h = 0.69e-3                     # Spacer thickness [m]
    dF = 0.33e-3                    # Filament thickness [m]
    lM = 3.27e-3                    # Average mesh size [m]
    thetasp = 105                   # Angle of spacer [degrees]

    # Degree of discretization
    n = 20 * 6

    # First stage estimates
    est_0 = [0.04, 1.1, 29.7, 0.11, 4576]

    # First stage calculations for one tube
    QfS1T1 = Qf_in / 4
    cfS1T1 = cf_in
    PfS1T1 = Pf
    operationalPar = [R, T, QfS1T1, cfS1T1, rho, eta, Diff, PfS1T1, Pp]
    AtotS1T1 = 6 * A_active
    ltotS1T1 = 6 * l_enveloppe
    membranePar = [AtotS1T1, ltotS1T1, b_enveloppe, Lp, B, nleaves, h, dF, lM, thetasp]
    QcS1T1, ccS1T1, QpS1T1, cpS1T1, PcS1T1, JwS1n, JsS1n, cpS1n, ccS1n, deltaPiS1n, cwS1n, exitflagS1 = ROmodel(
        operationalPar, membranePar, est_0, n
    )

    # Four identical tubes in the first stage
    QpS1 = 4 * QpS1T1
    QcS1 = 4 * QcS1T1
    cpS1 = cpS1T1
    ccS1 = ccS1T1
    PcS1 = PcS1T1

    # Second stage estimates
    est_0 = [JwS1n[-1], JsS1n[-1], cpS1n[-1], deltaPiS1n[-1], cwS1n[-1]]

    # Second stage calculations for one tube
    QfS2T1 = QcS1 / 2
    cfS2T1 = ccS1
    PfS2T1 = PcS1
    operationalPar = [R, T, QfS2T1, cfS2T1, rho, eta, Diff, PfS2T1, Pp]
    AtotS2T1 = 6 * A_active
    ltotS2T1 = 6 * l_enveloppe
    membranePar = [AtotS2T1, ltotS2T1, b_enveloppe, Lp, B, nleaves, h, dF, lM, thetasp]
    QcS2T1, ccS2T1, QpS2T1, cpS2T1, PcS2T1, JwS2n, JsS2n, cpS2n, ccS2n, deltaPiS2n, cwS2n, exitflagS2 = ROmodel(
        operationalPar, membranePar, est_0, n
    )

    # Two identical tubes in the second stage
    QpS2 = 2 * QpS2T1
    QcS2 = 2 * QcS2T1
    cpS2 = cpS2T1
    ccS2 = ccS2T1
    PcS2 = PcS2T1

    # Total outputs
    Qc = QcS2
    cc = ccS2
    Qp = QpS1 + QpS2
    cp = (cpS1 * QpS1 + cpS2 * QpS2) / Qp
    recovery = Qp / Qf_in
    rejection = 1 - cp / cf_in
    Jwn = np.concatenate((JwS1n, JwS2n))
    Jsn = np.concatenate((JsS1n, JsS2n))
    cpn = np.concatenate((cpS1n, cpS2n))
    ccn = np.concatenate((ccS1n, ccS2n))
    deltaPin = np.concatenate((deltaPiS1n, deltaPiS2n))
    cwn = np.concatenate((cwS1n, cwS2n))
    exitflag = np.concatenate((exitflagS1, exitflagS2))
    time_elapsed = time.time() - start_time

    # Print results
    # print("Total permeate flow Qp: {:.4f} m³/h".format(Qp))
    # print("Total concentrate flow Qc: {:.4f} m³/h".format(Qc))
    # print("Permeate concentration cp: {:.4f} mmol/m³".format(cp))
    # print("Concentrate concentration cc: {:.4f} mmol/m³".format(cc))
    # print("Recovery: {:.4f}".format(recovery))
    # print("Rejection: {:.4f}".format(rejection))
    # print("Computation time: {:.2f} seconds".format(time_elapsed))

    # ------------------ Call the plotting function -----------------------
    # plot_RO_results(n, Jwn, Jsn, cpn, deltaPin, cwn, recovery, Qc, Qp, PcS1, PcS2, cp, cc)

    # Return outputs if needed
    return {
        'Qp': Qp,
        'Qc': Qc,
        'cp': cp,
        'cc': cc,
        'recovery': recovery,
        'rejection': rejection,
        'Jwn': Jwn,
        'Jsn': Jsn,
        'cpn': cpn,
        'ccn': ccn,
        'deltaPin': deltaPin,
        'cwn': cwn,
        'exitflag': exitflag
    }
