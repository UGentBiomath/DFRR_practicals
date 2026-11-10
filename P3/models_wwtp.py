"""
Help functions and methods for modelling and simulation of WWTPs.

Course of Digitalisation for Resource Recovery
@Saba Daneshgar - BIOMATH, UGent


"""

from scipy.integrate import solve_ivp, simpson
from pathlib import Path
from IPython.display import display
import numpy as np
import pandas as pd
import abc


try:
    import ipywidgets as widgets
    from IPython.display import clear_output
except ImportError:
    widgets = None
    clear_output = None
import matplotlib.pyplot as plt
try:
    import plotly.graph_objects as go
except ImportError:
    go = None

from tqdm import tqdm
import time



ASM1_COMPONENTS = ['SI', 'SS', 'XI', 'XS', 'XBH', 'XBA', 'XP',
                   'SO', 'SNO', 'SNH', 'SND', 'XND', 'SALK']

class ASM(abc.ABC):

   def __init__(self, temp=20):

      self.temp = temp
      self._kinetic_params = None
      self._stoich_params = None

   def _monod(self, component, half_sat_coeff, inhibition=False):
        """
        calculates the monod equation for the component

        Parameters
        ----------
        component : float
            the concentration of the component
        half_sat_coeff : float
            half saturation coefficient for the component
        inhibition : bool
            indicates if the component has an inhibitory effect on the growth, acts as a switch function

        Returns
        -------
        calculated value of the monod term for the component

        """
        if inhibition:
            return half_sat_coeff/(half_sat_coeff +component)
        else:
            return component/(component + half_sat_coeff)

   def _arrhenius(self, temp, param, theta, temp_ref=20.):
      """
        updates the kinetic parameter with a temprature correction factor

        Parameters
        ----------
        temp : float
            actual temperature
        param : float
            value of the kinetic parameter at the reference temperature (20c)
        theta : float
            temperature correction factor for the kinetic parameter
        temp_ref : float
            the reference temperature, default is set to 20c

        Returns
        -------
        updated value of the kinetic parameter

        """

      return param * theta**(temp - temp_ref)

   @property
   def kinetic_params(self):
      """get the list of kinetic parameters of the ASM"""
      return self._kinetic_params

   @property
   def stoich_params(self):
      """get the list of stoichiometric paramters of the ASM"""
      return self._stoich_params

   @property
   def params(self):
      """get the full list of ASM parameters"""
      return {**self._kinetic_params, **self._stoich_params}



   @abc.abstractmethod
   def _temp_corr_kinetics(self, temp):
      pass

   @abc.abstractmethod
   def reaction_rates(self):
      pass


class ASM1(ASM):

   def __init__(self, temp=20):
      super().__init__(temp)
      # default ASM1 parameter values at temp=20c

      # kinetic parameters
      self.mu_h = 4.0
      self.k_s = 10.0
      self.k_oh = 0.2
      self.k_no = 0.5
      self.b_h = 0.3
      self.mu_a = 0.5
      self.k_nh = 1.0
      self.k_oa = 0.4
      self.b_a = 0.05
      self.eta_g = 0.8
      self.k_a = 0.05
      self.k_h = 3.0
      self.k_x = 0.1
      self.eta_h = 0.8

      # stoichiometric parameters
      self.y_h = 0.67
      self.y_a = 0.24
      self.f_p = 0.08
      self.i_xb = 0.08
      self.i_xp = 0.06


      self._kinetic_params = {'mu_H' : self.mu_h, 'K_S' : self.k_s, 'K_OH': self.k_oh, 'K_NO' : self.k_no, 'b_H' : self.b_h,
                              'mu_A' : self.mu_a, 'K_NH' : self.k_nh, 'K_OA' : self.k_oa, 'b_A' : self.b_a, 'eta_g' : self.eta_g,
                              'k_a' : self.k_a, 'k_h' : self.k_h, 'K_X' : self.k_x, 'eta_h' : self.eta_h}

      self._stoich_params = {'Y_H' : self.y_h, 'Y_A' : self.y_a, 'f_P' : self.f_p, 'i_XB' : self.i_xb, 'i_XP' : self.i_xp}

      self.nr_comps = 13
      self.nr_solubles = 7


   def _temp_corr_kinetics(self, temp):
      # Temperature correction is not yet validated for this ASM1 implementation.
      if temp != 20:
         raise NotImplementedError("ASM1 temperature correction is not implemented; use 20 C.")


   def reaction_rates(self, t, y):

      # ASM1 processes
      self.proc1 = self.mu_h*(self._monod(y[1], self.k_s))*(self._monod(y[7], self.k_oh))*y[4]
      self.proc2 = self.mu_h*(self._monod(y[1], self.k_s))*(self._monod(y[7], self.k_oh, inhibition=True))*(self._monod(y[8], self.k_no))*self.eta_g*y[4]
      self.proc3 = self.mu_a*(self._monod(y[9], self.k_nh))*(self._monod(y[7], self.k_oa))*y[5]
      self.proc4 = self.b_h*y[4]
      self.proc5 = self.b_a*y[5]
      self.proc6 = self.k_a*y[10]*y[4]
      self.proc7 = self.k_h*(self._monod((y[3]/max(y[4], 1e-12)), self.k_x))*(self._monod(y[7], self.k_oh)+self.eta_h*(self._monod(y[7], self.k_oh, inhibition=True))*(self._monod(y[8], self.k_no)))*y[4]
      self.proc8 = self.proc7*y[11]/max(y[3], 1e-12)

      # ASM1 reactions
      reac1 = 0.0
      reac2 = (-self.proc1-self.proc2)/self.y_h+self.proc7
      reac3 = 0.0
      reac4 = (1.0-self.f_p)*(self.proc4+self.proc5)-self.proc7
      reac5 = self.proc1+self.proc2-self.proc4
      reac6 = self.proc3-self.proc5
      reac7 = self.f_p*(self.proc4+self.proc5)
      reac8 = -((1.0-self.y_h)/self.y_h)*self.proc1-((4.57-self.y_a)/self.y_a)*self.proc3
      reac9 = -((1.0-self.y_h)/(2.86*self.y_h))*self.proc2+self.proc3/self.y_a
      reac10 = -self.i_xb*(self.proc1+self.proc2)-(self.i_xb+(1.0/self.y_a))*self.proc3+self.proc6
      reac11 = -self.proc6+self.proc8
      reac12 = (self.i_xb-self.f_p*self.i_xp)*(self.proc4+self.proc5)-self.proc8
      reac13 = -self.i_xb/14*self.proc1+((1.0-self.y_h)/(14.0*2.86*self.y_h)-(self.i_xb/14.0))*self.proc2-((self.i_xb/14.0)+1.0/(7.0*self.y_a))*self.proc3+self.proc6/14


      return [reac1, reac2, reac3, reac4, reac5, reac6, reac7, reac8, reac9, reac10, reac11, reac12, reac13]






class Bioreactor():

   def __init__(self, p):

      self.vol, self.SO_sat, self.kLa = p

   def aeration_energy(self):
      pass

   def mixing_energy(self):
      pass



   def derivatives(self, t, y, u, q, r):
      self.u = u
      self.reac = r
      self.Q = q

      self._dy = np.zeros(len(self.reac))
      for i in range(len(self.reac)):
         self._dy[i] = 1.0/self.vol*(self.Q*(self.u[i]-y[i]))+self.reac[i]

         if i == 7:
            self._dy[i] += self.kLa*(self.SO_sat - y[i])


      return self._dy


class Settler_Unit(abc.ABC):

   def __init__(self, p):
      self.Q_w = p


   @abc.abstractmethod
   def derivatives(self):
      pass



class Settler_Takacs(Settler_Unit):

   def __init__(self, p):

      super().__init__(p)



      self.v0_max = 250
      self.v0 = 474
      self.r_h = 0.000576
      self.r_p = 0.00286
      self.f_ns = 0.00228
      self.X_t = 3000
      self.area = 1500
      self.h = 0.4
      self.nr_layers = 10
      self.feedlayer = 5


   def derivatives(self, t, y, u, q, r):


      self.u = u
      self.Q_feed = q
      self.Q_r = r

      self.Q_u = self.Q_r + self.Q_w
      self.v_in = self.Q_feed/self.area
      self.Q_e = self.Q_feed - self.Q_u
      self.v_up = self.Q_e/self.area
      self.v_dn = self.Q_u/self.area

      # TSS inflow
      self._X_f = 0.75 * (self.u[2] + self.u[3] + self.u[4] + self.u[5] + self.u[6])

      # Velocities and fluxes
      self._vs = np.zeros(self.nr_layers)
      self._Js = np.zeros(self.nr_layers)
      self._Jsc = np.zeros(self.nr_layers)


      for i in range(0,self.nr_layers):
       self._vs[i] = max(0, min(self.v0_max, self.v0*(np.exp(-self.r_h*(y[i]-self.f_ns*self._X_f))-np.exp(-self.r_p*(y[i]-self.f_ns*self._X_f)))))

      for i in range(0,self.nr_layers):
         self._Js[i] = self._vs[i] * y[i]
         if i > self.feedlayer:
               if y[i-1] > self.X_t:
                  self._Jsc[i] = min(self._Js[i], self._Js[i-1])
               else:
                  self._Jsc[i] = self._Js[i]




      # initialize array of derivatives
      self._dy = np.zeros(80)

      for i in range(0,10):
         if i == self.feedlayer:
               self._dy[i] = (self.v_in * self._X_f + self._Jsc[i+1] - (self.v_up + self.v_dn) * y[i] - min(self._Js[i], self._Js[i-1]))/self.h
         elif i == 0:
               self._dy[i] = (self.v_dn * (y[i+1] - y[i]) + min(self._Js[i], self._Js[i+1]))/self.h
         elif i == 9:
               self._dy[i] = (self.v_up * (y[i-1] - y[i]) - self._Jsc[i])/self.h
         elif i < self.feedlayer:
               self._dy[i] = (self.v_dn * (y[i+1] - y[i]) + min(self._Js[i], self._Js[i+1]) - min(self._Js[i], self._Js[i-1]))/self.h
         elif i > self.feedlayer:
               self._dy[i] = (self.v_up * (y[i-1] - y[i]) + self._Jsc[i+1] - self._Jsc[i])/self.h


      # Soluble components S_I
      for i in range(10,20):
         if i < (self.feedlayer+10): # 11 - 15
            self._dy[i] = (self.v_dn*(y[i+1]-y[i]))/self.h
         elif i > (self.feedlayer+10): # 17 - 20
            self._dy[i] = (self.v_up*(y[i-1]-y[i]))/self.h
         else: # 16
            self._dy[i] = (self.v_in*self.u[0]-(self.v_dn+self.v_up)*y[i])/self.h

      # soluble component S_S
      for i in range(20,30):
         if i < (self.feedlayer+20):
            self._dy[i] = (self.v_dn*(y[i+1]-y[i]))/self.h
         elif i > (self.feedlayer+20):
            self._dy[i] = (self.v_up*(y[i-1]-y[i]))/self.h
         else:
            self._dy[i] = (self.v_in*self.u[1]-(self.v_dn+self.v_up)*y[i])/self.h

      # soluble component S_O
      for i in range(30,40):
         if i < (self.feedlayer+30):
            self._dy[i] = (self.v_dn*(y[i+1]-y[i]))/self.h
         elif i > (self.feedlayer+30):
            self._dy[i] = (self.v_up*(y[i-1]-y[i]))/self.h
         else:
            self._dy[i] = (self.v_in*self.u[7]-(self.v_dn+self.v_up)*y[i])/self.h

      # soluble component S_NO
      for i in range(40,50):
         if i < (self.feedlayer+40):
            self._dy[i] = (self.v_dn*(y[i+1]-y[i]))/self.h
         elif i > (self.feedlayer+40):
            self._dy[i] = (self.v_up*(y[i-1]-y[i]))/self.h
         else:
            self._dy[i] = (self.v_in*self.u[8]-(self.v_dn+self.v_up)*y[i])/self.h

      # soluble component S_NH
      for i in range(50,60):
         if i < (self.feedlayer+50):
            self._dy[i] = (self.v_dn*(y[i+1]-y[i]))/self.h
         elif i > (self.feedlayer+50):
            self._dy[i] = (self.v_up*(y[i-1]-y[i]))/self.h
         else:
            self._dy[i] = (self.v_in*self.u[9]-(self.v_dn+self.v_up)*y[i])/self.h

      # soluble component S_ND
      for i in range(60,70):
         if i < (self.feedlayer+60):
            self._dy[i] = (self.v_dn*(y[i+1]-y[i]))/self.h
         elif i > (self.feedlayer+60):
            self._dy[i] = (self.v_up*(y[i-1]-y[i]))/self.h
         else:
            self._dy[i] = (self.v_in*self.u[10]-(self.v_dn+self.v_up)*y[i])/self.h

      # soluble component S_ALK
      for i in range(70,80):
         if i < (self.feedlayer+70):
            self._dy[i] = (self.v_dn*(y[i+1]-y[i]))/self.h
         elif i > (self.feedlayer+70):
            self._dy[i] = (self.v_up*(y[i-1]-y[i]))/self.h
         else:
            self._dy[i] = (self.v_in*self.u[12]-(self.v_dn+self.v_up)*y[i])/self.h

      return self._dy


class Splitter():
   def __init__(self, sp_type='absolute'):

      self.sp_type = sp_type



class Splitter_2(Splitter):
    """Split a stream by plant capacity or treated fraction."""

    def output(self, df, max_q=0, frac=0):
        data = standardize_stream(df)
        q = data['Q'].to_numpy(float)
        if self.sp_type == 'absolute':
            if max_q <= 0:
                raise ValueError('max_q must be positive')
            q1 = np.minimum(q, float(max_q))
        elif self.sp_type == 'relative':
            if not 0 <= frac <= 1:
                raise ValueError('frac must be in [0,1]')
            q1 = q * float(frac)
        else:
            raise ValueError('sp_type must be absolute or relative')
        out1, out2 = data.copy(), data.copy()
        out1['Q'], out2['Q'] = q1, q - q1
        return out1, out2


class Combiner():

   def __init__(self):
      pass

class Combiner_2(Combiner):
    """Flow-weighted mixing of aligned streams with the same constituents."""

    def output(self, in_1, in_2):
        a, b = align_streams(in_1, in_2)
        cols = [c for c in a.columns if c not in ('t', 'Q')]
        q1, q2 = a.Q.to_numpy(float), b.Q.to_numpy(float)
        q = q1 + q2
        if np.any(q <= 0):
            raise ValueError('Combined flow must be positive')
        out = pd.DataFrame({'t': a.t.to_numpy(), 'Q': q})
        for c in cols:
            out[c] = (a[c].to_numpy(float) * q1 + b[c].to_numpy(float) * q2) / q
        return out[['t', *cols, 'Q']]


class Combiner_3(Combiner):

   def __init__(self):
      super().__init__()



   def _update_inputs(self):
      pass


   def output(self, f, q):

      self.feeds = f
      self.flows = q

      self.feed1, self.feed2, self.feed3 = self.feeds
      self.Q1, self.Q2, self.Q3 = self.flows

      Q = self.Q1 + self.Q2 + self.Q3

      concentrations = []

      for i in range(len(self.feed1)):
         c = (self.feed1[i] * self.Q1 + self.feed2[i] * self.Q2 + self.feed3[i] * self.Q3)/Q
         concentrations.append(c)

      return [concentrations, Q]



class Controller(abc.ABC):


   def __init__(self):

      self.y_M = None
      self.u = None

   @abc.abstractmethod
   def step(self):
      pass


class Ratio_Controller(Controller):

   def __init__(self, k=1.0):
      super().__init__()

      self.k = k

   def step(self):
      self.u = self.k * self.y_M

      return self.u

class OnOFFBand_Controller(Controller):

   def __init__(self, y_min=1.8, y_max=2.2, u_min=10, u_max=20):
      super().__init__()

      self.y_min = y_min
      self.y_max = y_max
      self.u_min = u_min
      self.u_max = u_max

   def step(self):
      if self.y_M < self.y_min:
         self.u = self.u_min
      elif self.y_M > self.y_max:
         self.u = self.u_max
      else:
         pass

      return self.u


class PID(Controller):

   def __init__(self, y_s, K_P, T_I, T_D, u0, u_min, u_max, antiwindup=False, T_t=None):
      super().__init__()

      self.y_s = y_s
      self.K_P = K_P
      self.T_I = T_I
      self.T_D = T_D
      self.u0 = u0
      self.u_min = u_min
      self.u_max = u_max

      self.antiwindup = antiwindup
      self.T_t = T_t

      self.proportional_term = 0
      self.integral_term = 0
      self.derivative_term = 0
      self.err_prev = 0
      self.u_prev = 0
      self.deriv_perv = 0

      self.t_step = 0

   def step(self):


      err = self.y_s - self.y_M

      self.proportional_term = err * self.K_P

      _integ = err * self.t_step
      self.integral_term = self.K_P * _integ / self.T_I


      _deriv = (err - self.err_prev) / self.t_step
      self.derivative_term = self.K_P * self.T_D * _deriv



      self.u = self.u0 + self.proportional_term + self.integral_term + self.derivative_term


      if self.u > self.u_max:
         self.u = self.u_max
      elif self.u < self.u_min:
         self.u = self.u_min
      else:
         pass

      self.err_prev = err


      return self.u









class WWTP(abc.ABC):

   def __init__(self, asm='ASM1'):



      if asm == 'ASM1':
         self.asm = ASM1()
      else:
         raise Exception('Invalid name for the activated sludge model (asm)! only "ASM1" is currently available')

   @abc.abstractmethod
   def derivatives(self):
      pass


   @abc.abstractmethod
   def get_effluent(self):
      pass


   def pumping_energy(self):
      pass

   def set_initial_conditions(self, y0):
      self.y0 = y0


   def _do_sat_corr(self, temp=20.):
      """
      updates the saturation concentration of dissolved oxygen for the actual temperature

      Parameters
      ----------
      temp : float
         actual temperature

      Returns
      -------
         the updated saturation concentration of DO for the current temperature

      """

      self.SO_sat = 14.65 - 0.41*temp + 0.00799*temp**2 - 0.0000778*temp**3


   def _update_aeration(self, y, dt):
      """Sampled PI/PID update, performed once per integration interval."""
      if self.open_loop:
         return
      ctrl = self._cont_aer
      error = float(ctrl.y_s - y[59])
      if not hasattr(ctrl, '_integral_accumulator'):
         ctrl._integral_accumulator = 0.0
      if not hasattr(ctrl, '_previous_error'):
         ctrl._previous_error = error
      derivative = (error - ctrl._previous_error) / dt if dt > 0 else 0.0
      proposed_integral = ctrl._integral_accumulator + error * dt
      integral_term = ctrl.K_P * proposed_integral / ctrl.T_I if ctrl.T_I > 0 else 0.0
      raw = ctrl.u0 + ctrl.K_P * error + integral_term + ctrl.K_P * ctrl.T_D * derivative
      output = float(np.clip(raw, ctrl.u_min, ctrl.u_max))
      # Conditional integration: do not accumulate further into saturation.
      if (raw == output or (raw > ctrl.u_max and error < 0) or
              (raw < ctrl.u_min and error > 0)):
         ctrl._integral_accumulator = proposed_integral
      ctrl._previous_error = error
      self._aerobic3.kLa = output

   def steady_state_sim(self, t_start, t_end, ss_inf, method='BDF', **solver_options):
      """Integrate under constant influent; does not claim convergence to steady state."""
      if not t_end > t_start:
         raise ValueError('t_end must exceed t_start')
      frame = ss_inf.copy()
      if len(frame) != 1 or 'Q' not in frame:
         raise ValueError('ss_inf must contain exactly one row and a Q column')
      self.ss_inf = frame
      self.Q_inf = float(frame['Q'].iloc[0])
      self.influent = frame[ASM1_COMPONENTS].iloc[0].to_numpy(dtype=float).tolist()
      if len(self.influent) != 13 or self.Q_inf <= self._settler.Q_w:
         raise ValueError('Influent requires Q > 0 and 13 ASM1 concentrations')
      self._dt = 0.0
      sol = solve_ivp(self.derivatives, (t_start, t_end), np.asarray(self.y0, dtype=float),
                      method=method, **solver_options)
      if not sol.success:
         raise RuntimeError(f'Steady-state integration failed: {sol.message}')
      self._ss_sol = sol
      self.effluent_ss = self._get_effluent_step(sol.y[:, -1])
      self.ss_solution = pd.DataFrame(sol.y.T, columns=self._variable_names)
      self.ss_solution.insert(0, 't', sol.t)
      return self.ss_solution

   def dynamic_sim(self, t_start, t_end, dyn_inf, method='BDF',
                   initial_state=None, progress=False, **solver_options):
      """Integrate piecewise-constant influent; output at interval endpoints.

      Influent row at time t[i] applies on [t[i], t[i+1]).
      Output at t[i+1] corresponds to the end of that interval.
      """
      frame = dyn_inf.copy().reset_index(drop=True)
      required = {'t', 'Q'}
      if not required.issubset(frame.columns):
         raise ValueError('dyn_inf must contain t and Q columns')
      t = frame['t'].to_numpy(dtype=float)
      if len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
         raise ValueError('Influent times must be finite and strictly increasing')
      if t_start < t[0] or t_end > t[-1] or t_start >= t_end:
         raise ValueError('Simulation interval must lie inside the influent time range')
      missing = set(ASM1_COMPONENTS) - set(frame.columns)
      if missing:
         raise ValueError(f'Missing ASM1 influent components: {sorted(missing)}')
      conc = frame[ASM1_COMPONENTS].to_numpy(dtype=float)
      flow = frame['Q'].to_numpy(dtype=float)
      if conc.shape[1] != 13 or not np.isfinite(conc).all() or not np.isfinite(flow).all() or np.any(flow <= self._settler.Q_w):
         raise ValueError('Influent requires Q > sludge wastage flow and 13 finite ASM1 concentrations')
      if initial_state is None:
         if hasattr(self, 'ss_solution'):
            state = self.ss_solution[self._variable_names].iloc[-1].to_numpy(dtype=float)
         else:
            state = np.asarray(self.y0, dtype=float).copy()
      else:
         state = np.asarray(initial_state, dtype=float).copy()
      if state.shape != (len(self._variable_names),):
         raise ValueError('initial_state has the wrong length')
      self.dyn_inf = frame
      self._dyn_time = frame['t']
      self._dyn_flow = frame['Q']
      self._dyn_conc = frame[ASM1_COMPONENTS]
      boundaries = np.unique(np.r_[t_start, t[(t > t_start) & (t < t_end)], t_end])
      records = []
      kla_history = []
      effluent = []
      q_e = []
      iterable = range(len(boundaries)-1)
      if progress:
         iterable = tqdm(iterable, desc='BSM1 simulation', unit='interval', leave=False)
      for j in iterable:
         a, b = float(boundaries[j]), float(boundaries[j+1])
         idx = int(np.searchsorted(t, a, side='right')-1)
         self.Q_inf = float(flow[idx])
         self.influent = conc[idx].tolist()
         self._dt = b-a
         sol = solve_ivp(self.derivatives, (a, b), state, method=method, **solver_options)
         if not sol.success:
            raise RuntimeError(f'Integration failed on [{a}, {b}]: {sol.message}')
         state = sol.y[:, -1].copy()
         records.append(state)
         effluent.append(self._get_effluent_step(state))
         q_e.append(self.Q_inf - self._settler.Q_w)
         kla_history.append(self._aerobic3.kLa)
         self._update_aeration(state, b-a)
      self._dyn_sol = records
      self.effluent = effluent
      self._effluent_flow = np.asarray(q_e)
      self._flow_influent = np.asarray([flow[int(np.searchsorted(t, a, side='right')-1)] for a in boundaries[:-1]])
      self._flow_internal = self._flow_influent * self._cont_int_rec.k
      self._flow_ras = self._flow_influent * self._cont_ras.k
      self._kla_last_history = np.asarray(kla_history)
      self.dyn_solution = pd.DataFrame(records, columns=self._variable_names)
      self.dyn_solution.insert(0, 't', boundaries[1:])
      return self.dyn_solution


class BSM1(WWTP):
   """
   a class for constructing the Benchmark Simulation Model No.1

   Attributes
   ----------
   asm : str
      the activated sludge model describing the biological reactions, default is set to ASM1
   temp : float
      temperature, default is set to 20c.
   open_loop : bool
      indicates whether the control system is in open-loop or closed-loop. Default is set to closed-loop.


   """
   def __init__(self, asm='ASM1', temp=20., open_loop=False):

      super().__init__(asm)




      self.Q_inf = 18466
      self.influent = [30., 69.5, 51.2, 202.32, 28.17, 0., 0., 0., 0., 31.56, 6.95, 10.59, 7.]
      self.open_loop = open_loop


      # biological tanks
      self.vol_anx = 1000.
      self.vol_aer = 1333.
      self.DO_Sat = 8.
      self.kLa = 240.
      self.kLa_last = 84.


      if temp - 20 != 0:
         self._do_sat_corr(temp)
         self.asm._temp_corr_kinetics(temp)

      # settling
      self._Q_w = 385.

      self._variable_names=["SI1", "SS1", "XI1", "XS1", "XBH1", "XBA1",
                           "XP1", "SO1", "SNO1", "SNH1", "SND1", "XND1", "SALK1",
                           "SI2", "SS2", "XI2", "XS2", "XBH2", "XBA2",
                           "XP2", "SO2", "SNO2", "SNH2", "SND2", "XND2", "SALK2",
                           "SI3", "SS3", "XI3", "XS3", "XBH3", "XBA3",
                           "XP3", "SO3", "SNO3", "SNH3", "SND3", "XND3", "SALK3",
                           "SI4", "SS4", "XI4", "XS4", "XBH4", "XBA4",
                           "XP4", "SO4", "SNO4", "SNH4", "SND4", "XND4", "SALK4",
                           "SI5", "SS5", "XI5", "XS5", "XBH5", "XBA5",
                           "XP5", "SO5", "SNO5", "SNH5", "SND5", "XND5", "SALK5",
                           "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9", "X10",
                           "SIs1", "SIs2", "SIs3", "SIs4", "SIs5", "SIs6", "SIs7", "SIs8", "SIs9", "SIs10",
                           "SSs1", "SSs2", "SSs3", "SSs4", "SSs5", "SSs6", "SSs7", "SSs8", "SSs9", "SSs10",
                           "SOs1", "SOs2", "SOs3", "SOs4", "SOs5", "SOs6", "SOs7", "SOs8", "SOs9", "SOs10",
                           "SNOs1", "SNOs2", "SNOs3", "SNOs4", "SNOs5", "SNOs6", "SNOs7", "SNOs8", "SNOs9", "SNOs10",
                           "SNHs1", "SNHs2", "SNHs3", "SNHs4", "SNHs5", "SNHs6", "SNHs7", "SNHs8", "SNHs9", "SNHs10",
                           "SNDs1", "SNDs2", "SNDs3", "SNDs4", "SNDs5", "SNDs6", "SNDs7", "SNDs8", "SNDs9", "SNDs10",
                           "SALKs1", "SALKs2", "SALKs3", "SALKs4", "SALKs5", "SALKs6", "SALKs7", "SALKs8", "SALKs9", "SALKs10"]

      self._anoxic1 = Bioreactor([self.vol_anx, self.DO_Sat, 0])
      self._anoxic2 = Bioreactor([self.vol_anx, self.DO_Sat, 0])
      self._aerobic1 = Bioreactor([self.vol_aer, self.DO_Sat, self.kLa])
      self._aerobic2 = Bioreactor([self.vol_aer, self.DO_Sat, self.kLa])
      self._aerobic3 = Bioreactor([self.vol_aer, self.DO_Sat, self.kLa_last])

      self._settler = Settler_Takacs(self._Q_w)



      self._cont_int_rec = Ratio_Controller(k=3)
      self._cont_ras = Ratio_Controller()
      self._cont_aer = PID(y_s=2, K_P=25, T_I=0.002, T_D=0, u0=84, u_min=0, u_max=360)
      self._aerobic3.kLa = 84.0


      C0 = self.initialize()
      self.set_initial_conditions(C0)


   def configure(self, internal_recycle_ratio=None, ras_ratio=None,
                 waste_flow=None, do_setpoint=None, kla_last=None,
                 kla_aerobic=None, asm_params=None):
      """Configure operating conditions and selected ASM1 parameters.

      Recycle ratios are relative to instantaneous influent flow.
      Flow units: m3/d; oxygen: mg/L; kLa: 1/d.
      """
      for value, name in [(internal_recycle_ratio, 'internal_recycle_ratio'),
                          (ras_ratio, 'ras_ratio'), (waste_flow, 'waste_flow'),
                          (do_setpoint, 'do_setpoint'), (kla_last, 'kla_last'),
                          (kla_aerobic, 'kla_aerobic')]:
         if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be finite and nonnegative')
      if internal_recycle_ratio is not None:
         self._cont_int_rec.k = float(internal_recycle_ratio)
      if ras_ratio is not None:
         self._cont_ras.k = float(ras_ratio)
      if waste_flow is not None:
         self._settler.Q_w = float(waste_flow)
      if do_setpoint is not None:
         self._cont_aer.y_s = float(do_setpoint)
      if kla_last is not None:
         self._aerobic3.kLa = float(kla_last)
      if kla_aerobic is not None:
         self._aerobic1.kLa = float(kla_aerobic)
         self._aerobic2.kLa = float(kla_aerobic)
      if asm_params:
         for key, value in asm_params.items():
            attr = key.lower()
            if attr not in vars(self.asm) or attr.startswith('_') or not isinstance(getattr(self.asm, attr), (int, float)):
               raise ValueError(f'Unknown ASM1 parameter: {key}')
            if not np.isfinite(value) or value <= 0:
               raise ValueError(f'ASM1 parameter {key} must be positive and finite')
            setattr(self.asm, attr, float(value))
            for dictionary in (self.asm._kinetic_params, self.asm._stoich_params):
               if key in dictionary:
                  dictionary[key] = float(value)
      return self

   def get_kpis(self, *, limits=None, exclude_initial_days=0):
       """Return effluent KPIs, BSM1-inspired energy estimates, and operating data.

       Energy figures are estimated from interval-end kLa and flow records;
       mixing uses constant 0.005 kW/m3 in unaerated tanks. These are
       illustrative estimates, not a certified BSM1 performance benchmark.
       """
       eff = self.get_effluent()
       kpis = summarize_stream(as_effluent_stream(eff), limits=limits,
                               exclude_initial_days=exclude_initial_days)
       t = eff.t.to_numpy(float)
       if len(t) > 1:
          duration = t[-1] - t[0]
          kla1 = self._aerobic1.kLa
          kla2 = self._aerobic2.kLa
          kla3 = self._kla_last_history
          # BSM1 standard aeration power approximation, kWh/day (kLa in 1/d).
          power = self.DO_Sat / (1.8*1000) * (
              self.vol_aer*(kla1+kla2) + self.vol_aer*kla3)
          kpis['aeration_energy_kWh_d_est'] = float(np.trapezoid(power, x=t)/duration)
          kpis['mixing_energy_kWh_d_est'] = float(24 * .005 * (2*self.vol_anx))
          # Conventional BSM1 pumping index, kWh/d, based on m3/d.
          pump = (.004*self._flow_internal + .008*self._flow_ras +
                  .05*self._settler.Q_w)
          kpis['pumping_energy_kWh_d_est'] = float(np.trapezoid(pump, x=t)/duration)
          kpis['total_energy_kWh_d_est'] = sum(kpis[k] for k in
              ('aeration_energy_kWh_d_est','mixing_energy_kWh_d_est','pumping_energy_kWh_d_est'))
       return kpis

   def initialize(self):
      """ set initial values for the BSM1"""


      #======================
      ## initial conditions
      #======================

      SIf  = 30.000         # [g COD/m3]
      SSf  = 69.500         # [g COD/m3]
      XIf  = 51.200         # [g COD/m3]
      XSf  = 202.32         # [g COD/m3]
      XBHf = 28.170         # [g COD/m3]
      XBAf = 0.0000         # [g COD/m3]
      XPf  = 0.0000         # [g COD/m3]
      SOf  = 0.0000         # [g COD/m3]
      SNOf = 0.0000         # [g NO/m3]
      SNHf = 31.560         # [g NH/m3]
      SNDf = 6.9500         # [g N/m3]
      XNDf = 10.590         # [g N/m3]
      S_ALKf = 5.3399       # [mol/m3]

      # initial conditions of the 5 biological tanks
      C0 = np.array([SIf, SSf, XIf, XSf, XBHf, 50, XPf, 0, 2, SNHf, SNDf, XNDf, S_ALKf,
                     SIf, SSf, XIf, XSf, XBHf, 50, XPf, 0, 2, SNHf, SNDf, XNDf, S_ALKf,
                     SIf, SSf, XIf, XSf, XBHf, 50, XPf, 8, 2, SNHf, SNDf, XNDf, S_ALKf,
                     SIf, SSf, XIf, XSf, XBHf, 50, XPf, 8, 2, SNHf, SNDf, XNDf, S_ALKf,
                     SIf, SSf, XIf, XSf, XBHf, 50, XPf, 2, 2, SNHf, SNDf, XNDf, S_ALKf,])


      # initial conditions of the settling tank

      # particulate components
      # Non-settable fraction
      f_ns   = 0.00228    # [-]
      frCOD_SS = 4/3      # COD to SS conversion factor

      # XI5 + XS5 + XBH5 + XBA5 + XP5
      Xo = 1/frCOD_SS*(C0[54] + C0[55] + C0[56] + C0[57] + C0[58])
      Xmin = f_ns * Xo
      X0 = np.zeros(10)
      X0[:] = Xo

      # alkalinity
      alk_sett = np.repeat(S_ALKf, 10)


      # soluble components
      SIs0  = np.zeros(10)
      SSs0  = np.zeros(10)
      SOs0  = np.zeros(10)
      SNOs0 = np.zeros(10)
      SNHs0 = np.zeros(10)
      SNDs0  = np.zeros(10)
      SIs0[:]  = C0[52]
      SSs0[:]  = C0[53]
      SOs0[:]  = C0[59]
      SNOs0[:] = C0[60]
      SNHs0[:] = C0[61]
      SNDs0[:] = C0[62]

      # adding initial conditions of the settler to the array of initial conditions of the tanks
      C0 = np.append(C0,X0)
      C0 = np.append(C0,SIs0)
      C0 = np.append(C0,SSs0)
      C0 = np.append(C0,SOs0)
      C0 = np.append(C0,SNOs0)
      C0 = np.append(C0,SNHs0)
      C0 = np.append(C0,SNDs0)
      C0 = np.append(C0,alk_sett)

      return C0

   def _get_effluent_step(self, y):

      _X_f = 0.75 * (y[54] + y[55] + y[56] + y[57] + y[58])

      _XIe = y[54] * y[74]/_X_f
      _XSe = y[55] * y[74]/_X_f
      _XBHe = y[56] * y[74]/_X_f
      _XBAe = y[57] * y[74]/_X_f
      _XPe = y[58] * y[74]/_X_f
      _XNDe = y[63] * y[74]/_X_f

      _SIe = y[84]
      _SSe = y[94]
      _SOe = y[104]
      _SNOe = y[114]
      _SNHe = y[124]
      _SNDe = y[134]
      _SALKe = y[144]

      effluent_concentrations = [_SIe, _SSe, _XIe, _XSe, _XBHe, _XBAe, _XPe, _SOe, _SNOe, _SNHe, _SNDe, _XNDe, _SALKe]


      return effluent_concentrations



   def derivatives(self, t, y):

      # control step for the internal recycle
      self._cont_int_rec.y_M = self.Q_inf
      self._Q_int_rec = self._cont_int_rec.step()


      # control step for the return activated sludge
      self._cont_ras.y_M = self.Q_inf
      self._Q_ras = self._cont_ras.step()


      # control step for the PID controller of aeration, active in closed-loop condition
      if self.open_loop == False:
         self._cont_aer.t_step = self._dt
         self._cont_aer.y_M = y[59]
         self._aerobic3.kLa = self._cont_aer.step()


      self._Q_tot = self.Q_inf + self._Q_int_rec + self._Q_ras
      _dy = [0 for _ in range(145)]


      _X_f = 0.75 * (y[54] + y[55] + y[56] + y[57] + y[58])
      _gamma = y[65] / _X_f
      _underflow = [y[75], y[85], y[54] * _gamma, y[55] * _gamma, y[56] * _gamma, y[57] * _gamma, y[58] * _gamma, y[95], y[105], y[115], y[125], y[63] * _gamma, y[135]]

      self._combiner = Combiner_3()
      feed, _Q_tot = self._combiner.output([self.influent, y[52:65], _underflow], [self.Q_inf, self._Q_int_rec, self._Q_ras])


      _dy[0:13] = self._anoxic1.derivatives(t, y[0:13], feed, self._Q_tot,  self.asm.reaction_rates(t, y[0:13]))
      _dy[13:26] = self._anoxic2.derivatives(t, y[13:26], y[0:13], self._Q_tot,  self.asm.reaction_rates(t, y[13:26]))
      _dy[26:39] = self._aerobic1.derivatives(t, y[26:39], y[13:26], self._Q_tot,  self.asm.reaction_rates(t, y[26:39]))
      _dy[39:52] = self._aerobic2.derivatives(t, y[39:52], y[26:39], self._Q_tot,  self.asm.reaction_rates(t, y[39:52]))
      _dy[52:65] = self._aerobic3.derivatives(t, y[52:65], y[39:52], self._Q_tot,  self.asm.reaction_rates(t, y[52:65]))

      _dy[65:145] = self._settler.derivatives(t, y[65:145], y[52:65], self._Q_tot-self._Q_int_rec, self._Q_ras)


      return _dy


   def calculate_eqi(self):

      try:
         self.dyn_solution
      except AttributeError:
         raise AttributeError('No dynamic solution data is available to calculate the EQI!')


      effluent = self.get_effluent()

      self.eqi, self.eqi_integral = effluent_quality_index(effluent)

      # cod_eff = effluent['SSe'] + effluent['SIe'] + effluent['XSe'] + effluent['XIe'] + effluent['XBHe'] + effluent['XBAe'] + effluent['XPe']
      # bod_eff = 0.25 * (effluent['SSe'] + effluent['XSe'] + (1 - self.asm.f_p) * (effluent['XBHe'] + effluent['XBAe']))
      # tss_eff = 0.75 * (effluent['XSe'] + effluent['XIe'] + effluent['XBHe'] + effluent['XBAe'] + effluent['XPe'])
      # snjk_eff = effluent['SNHe'] + effluent['SNDe'] + effluent['XNDe'] + self.asm.i_xb*(effluent['XBHe'] + effluent['XBAe']) + self.asm.i_xp * (effluent['XPe'] + effluent['XIe'])

      # eqi = (2*tss_eff + cod_eff + 30*snjk_eff + 10*effluent['SNOe'] + 2*bod_eff)*effluent['Qe']/1000


      # EQI integration is calculated by effluent_quality_index().



      return self.eqi, self.eqi_integral


   # def get_ss_effluent(self):
   #    try:
   #       (self.ss_solution)
   #    except AttributeError:
   #       raise AttributeError('No simulation data is available! First run a steady-state simulation.')

   def get_ss_last_tank(self):
      try:
         (self.ss_solution)
      except AttributeError:
         raise AttributeError('No simulation data is available! First run a steady-state simulation.')

      last_tank_vec = self.ss_solution[["t", "SI5", "SS5", "XI5", "XS5", "XBH5", "XBA5",
                                          "XP5", "SO5", "SNO5", "SNH5", "SND5", "XND5", "SALK5"]]

      return last_tank_vec

   def get_last_tank(self):
      try:
         (self.dyn_solution)
      except AttributeError:
         raise AttributeError('No simulation data is available! First run a dynamic simulation.')

      # _dyn_sol_vec = self.dyn_solution.drop('t', axis=1).to_numpy()

      last_tank_vec = self.dyn_solution[["t", "SI5", "SS5", "XI5", "XS5", "XBH5", "XBA5",
                                          "XP5", "SO5", "SNO5", "SNH5", "SND5", "XND5", "SALK5"]]

      return last_tank_vec

   def get_effluent(self):

      try:
         (self.dyn_solution)
      except AttributeError:
         raise AttributeError('No simulation data is available! First run a dynamic simulation.')

      _dyn_sol_vec = self.dyn_solution.drop('t', axis=1).to_numpy()

      _eff_vec = np.zeros((np.shape(_dyn_sol_vec)[0],13))
      for i in range(np.shape(_dyn_sol_vec)[0]):
         _eff_vec[i] = self._get_effluent_step(_dyn_sol_vec[i])

      eff_df = pd.DataFrame(_eff_vec, columns=['SIe', 'SSe', 'XIe', 'XSe', 'XBHe', 'XBAe', 'XPe', 'SOe', 'SNOe', 'SNHe', 'SNDe', 'XNDe', 'SALKe'])
      eff_df.insert(loc=0, column='t', value=self.dyn_solution['t'])

      eff_df['Q'] = self._effluent_flow


      return eff_df
########################
# Help functions
########################

def standardize_stream(frame, *, allow_zero_flow=True):
    """Validate an ASM1 stream and canonicalise its column ordering."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('Stream must be a pandas DataFrame')
    # Accept both BSM1 effluent (SIe/S_Ie) and ASM1 (SI/S_I) naming.
    # Never silently overwrite an existing canonical column.
    frame = frame.copy()
    aliases = {}
    for canonical in ASM1_COMPONENTS:
        underscored = canonical[0] + '_' + canonical[1:]
        for alias in (underscored, canonical + 'e', underscored + 'e'):
            if alias in frame.columns and canonical not in frame.columns:
                aliases[alias] = canonical
                break
    if 'Q' not in frame.columns and 'Qe' in frame.columns:
        aliases['Qe'] = 'Q'
    frame = frame.rename(columns=aliases)
    required = ['t', *ASM1_COMPONENTS, 'Q']
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f'Missing stream columns: {missing}')
    out = frame[required].copy().reset_index(drop=True)
    if not np.isfinite(out.to_numpy(float)).all():
        raise ValueError('Stream contains NaN or infinite values')
    if len(out) < 2 or not np.all(np.diff(out.t.to_numpy(float)) > 0):
        raise ValueError('Stream time values must be strictly increasing')
    if np.any(out.Q.to_numpy(float) < (0 if allow_zero_flow else 1e-12)):
        raise ValueError('Stream contains negative or zero flow')
    return out


def align_streams(first, second, *, atol=1e-8):
    """Require identical timestamps and component names; never silently truncate."""
    a, b = standardize_stream(first), standardize_stream(second)
    if len(a) != len(b) or not np.allclose(a.t, b.t, rtol=0, atol=atol):
        raise ValueError('Streams have different time grids; explicitly resample before mixing')
    return a, b


def as_effluent_stream(effluent):
    """Convert effluent column names (SIe, ...) to ASM1 stream names."""
    # standardize_stream handles SIe, S_Ie, SI and S_I conventions.
    return standardize_stream(effluent)


def stream_quality(stream, *, f_p=0.08, i_xb=0.08, i_xp=0.06):
    """Calculate concentration and weighted load metrics for an ASM1 stream."""
    d = standardize_stream(stream)
    out = d[['t', 'Q']].copy()
    out['COD'] = d[['SI','SS','XI','XS','XBH','XBA','XP']].sum(axis=1)
    out['BOD5'] = .25 * (d.SS + d.XS + (1-f_p)*(d.XBH+d.XBA))
    out['TSS'] = .75 * d[['XI','XS','XBH','XBA','XP']].sum(axis=1)
    out['TKN'] = d.SNH + d.SND + d.XND + i_xb*(d.XBH+d.XBA) + i_xp*(d.XP+d.XI)
    out['TN'] = out.TKN + d.SNO
    out['NH4_N'] = d.SNH
    out['NOx_N'] = d.SNO
    out['EQI_rate'] = (2*out.TSS + out.COD + 30*out.TKN + 10*d.SNO + 2*out.BOD5)*d.Q/1000
    return out


def summarize_stream(stream, *, limits=None, exclude_initial_days=0):
    """Time-weighted metrics and exceedance fractions; flow-weighted means for quality."""
    q = stream_quality(stream)
    q = q.loc[q.t >= q.t.iloc[0] + exclude_initial_days].reset_index(drop=True)
    if len(q) < 2:
        raise ValueError('Not enough observations in evaluation window')
    t = q.t.to_numpy(float)
    duration = t[-1]-t[0]
    result = {'mean_flow_m3_d': float(np.trapezoid(q.Q, x=t)/duration),
              'EQI_kg_pollution_units_d': float(np.trapezoid(q.EQI_rate, x=t)/duration)}
    for col in ('COD','BOD5','TSS','TKN','TN','NH4_N','NOx_N'):
        result[f'{col}_flow_weighted_mg_L'] = float(
            np.trapezoid(q[col]*q.Q, x=t)/np.trapezoid(q.Q, x=t))
    for col, limit in (limits or {}).items():
        if col not in q:
            raise ValueError(f'Unknown limit variable: {col}')
        if limit < 0:
            raise ValueError('Limits must be nonnegative')
        exceed = (q[col].to_numpy(float) > limit).astype(float)
        result[f'{col}_exceedance_fraction'] = float(np.trapezoid(exceed, x=t)/duration)
    return result


def mix_effluent_and_bypass(effluent, bypass, *, treated_influent=None):
    """Mix effluent and untreated bypass using end-of-interval flows.

    BSM1 outputs are at interval END times; bypass input at interval START.
    The bypass flow/concentrations are therefore shifted by one row.
    """
    treated = as_effluent_stream(effluent)
    raw = standardize_stream(bypass)
    if len(raw) != len(treated)+1 or not np.allclose(raw.t.iloc[1:], treated.t, atol=1e-8, rtol=0):
        raise ValueError('Bypass input must include the N+1 interval boundaries for N effluent rows')
    aligned = raw.iloc[:-1].copy().reset_index(drop=True)
    aligned['t'] = treated['t'].to_numpy()
    if treated_influent is not None:
        inlet = standardize_stream(treated_influent)
        if len(inlet) != len(raw):
            raise ValueError('Treated influent and bypass have different lengths')
        if not np.allclose(treated.Q.to_numpy(float),
                           inlet.Q.to_numpy(float)[:-1] - 385.0, atol=1e-5):
            raise ValueError('Plant effluent flow inconsistent with treated influent (check waste flow)')
    return Combiner_2().output(treated, aligned)


def compare_scenarios(results, *, limits=None, exclude_initial_days=0):
    """Return a KPI comparison table from dict[name] = stream or scenario dict."""
    rows = {}
    for name, value in results.items():
        if isinstance(value, dict):
            stream = value.get('discharge', value.get('effluent'))
        else:
            stream = value
        if stream is None:
            raise ValueError(f'No effluent/discharge for scenario {name}')
        if 'SIe' in stream:
            stream = as_effluent_stream(stream)
        rows[name] = summarize_stream(stream, limits=limits,
                                      exclude_initial_days=exclude_initial_days)
    return pd.DataFrame.from_dict(rows, orient='index').rename_axis('scenario')



PLOT_COLORS = ('#0a64c8', '#328c83', '#d77565', '#d2a13f', '#775ca8', '#516476')


def _style_axes(ax, *, title=None, ylabel=None):
    ax.set_facecolor('#fcfaf6')
    ax.figure.set_facecolor('white')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#d8d0c3')
    ax.tick_params(colors='#4a4742')
    ax.grid(axis='y', alpha=0.24, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('Time (days)', color='#292721')
    if ylabel is not None:
        ax.set_ylabel(ylabel, color='#292721')
    if title:
        ax.set_title(title, loc='left', fontsize=13, weight='bold', pad=15, color='#292721')


def plot_scenario_comparison(results, variable='SNH', *, title=None, figsize=(9, 4.4)):
    """Plot any number of scenario effluent/discharge time series."""
    fig, ax = plt.subplots(figsize=figsize)
    for i, (name, value) in enumerate(results.items()):
        stream = value.get('discharge', value.get('effluent')) if isinstance(value, dict) else value
        if 'SIe' in stream:
            stream = as_effluent_stream(stream)
        df = stream if variable in stream.columns else stream_quality(stream)
        if variable not in df.columns:
            raise ValueError(f'Unknown variable {variable!r}')
        ax.plot(df['t'], df[variable], label=str(name), color=PLOT_COLORS[i % len(PLOT_COLORS)], lw=2)
    unit = 'm³/d' if variable == 'Q' else ('index units/d' if variable == 'EQI_rate' else 'mg/L')
    _style_axes(ax, title=title or f'{variable} — scenario comparison', ylabel=f'{variable} ({unit})')
    ax.legend(frameon=False, fontsize=9, ncol=min(3, len(results)), loc='upper center', bbox_to_anchor=(0.5, -0.19))
    fig.tight_layout()
    return ax


def plot_kpi_comparison(results, metric='SNH', *, title=None, figsize=(9, 4.5)):
    """Compare scenario summary metrics with horizontal bars."""
    summary = compare_scenarios(results)
    if metric not in summary:
        raise KeyError(f'Unknown KPI {metric!r}. Available: {list(summary.columns)}')
    values = summary[metric].astype(float)
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(values.index.astype(str), values.to_numpy(), color=[PLOT_COLORS[i % len(PLOT_COLORS)] for i in range(len(values))], height=0.6)
    ax.invert_yaxis()
    _style_axes(ax, title=title or f'{metric} — scenario comparison')
    ax.set_xlabel(metric)
    ax.set_ylabel('')
    ax.grid(axis='x', alpha=0.2)
    ax.grid(axis='y', visible=False)
    ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
    fig.tight_layout()
    return ax


def load_influent(filename, data_dir='data'):
    """Load a BSM1 Excel influent (t, 13 ASM1 components, Q).

    Accepts named columns or the original positional Excel format.
    Times are in days, flows in m3/d, concentrations in g/m3.
    """
    path = Path(filename)
    if not path.exists():
        path = Path(data_dir) / filename
    if not path.is_file():
        raise FileNotFoundError(f'Influent file not found: {path}. Put the Excel files in {data_dir}/.')
    frame = pd.read_excel(path)
    expected = ['t', *ASM1_COMPONENTS, 'Q']
    if not set(expected).issubset(frame.columns):
        if frame.shape[1] != len(expected):
            raise ValueError(f'{path}: expected {len(expected)} columns (t, 13 ASM1 components, Q)')
        frame.columns = expected
    return standardize_stream(frame[expected], allow_zero_flow=False)


def load_river(filename='RiverFlow.xlsx', data_dir='data'):
    """Read river Excel data without assuming a component mapping.

    A river file needs an explicit conversion to an ASM1 stream before mixing.
    """
    path = Path(filename)
    if not path.exists():
        path = Path(data_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f'River file not found: {path}')
    return pd.read_excel(path)


def run_experiment(influent, configurations, *, initial_state=None, progress=True, verbose=False, **kwargs):
    """Run a dictionary of named scenario configurations from a common state."""
    scenarios = {}
    items = configurations.items()
    if progress:
        items = tqdm(items, total=len(configurations), desc='Scenario experiments', unit='scenario')
    for name, config in items:
        scenarios[name] = run_scenario(influent, config=config, initial_state=initial_state,
                                       progress=False, verbose=verbose, **kwargs)
    return scenarios


def scenario_widget(influent, *, initial_state=None, parameter='internal_recycle_ratio',
                    minimum=1., maximum=5., step=.5, initial=3.,
                    fixed_config=None, variable='SNH', **simulation_options):
    """Interactive parameter experiment. Click Run; slider movement does not trigger ODE solves."""
    if widgets is None:
        raise ImportError('Install ipywidgets to use the scenario widget')
    from IPython.display import display
    allowed = {'internal_recycle_ratio', 'ras_ratio', 'do_setpoint', 'kla_last', 'waste_flow'}
    if parameter not in allowed:
        raise ValueError(f'parameter must be one of {sorted(allowed)}')
    slider = widgets.FloatSlider(value=initial, min=minimum, max=maximum, step=step,
                                 description=parameter.replace('_', ' '),
                                 style={'description_width': 'initial'}, layout=widgets.Layout(width='500px'), continuous_update=False)
    button = widgets.Button(description='Run simulation', button_style='primary', icon='play')
    output = widgets.Output()
    history = {}
    def on_click(_):
        with output:
            output.clear_output(wait=True)
            config = dict(fixed_config or {})
            config[parameter] = slider.value
            if parameter == 'do_setpoint':
                config['closed_loop'] = True
            label = f'{parameter}={slider.value:g}'
            print(f'Running {label} ...')
            try:
                history[label] = run_scenario(influent, config=config, initial_state=initial_state,
                                               progress=True, verbose=True, **simulation_options)
                plot_scenario_comparison(history, variable=variable)
                plt.show()
                display(compare_scenarios(history).round(2))
            except Exception as exc:
                print(f'Simulation failed: {exc}')
                raise
    button.on_click(on_click)
    display(widgets.VBox([slider, button, output]))
    return history


def effluent_quality_index(effluent, f_p=0.08, i_xb=0.08, i_xp=0.06):

   cod_eff = effluent['SSe'] + effluent['SIe'] + effluent['XSe'] + effluent['XIe'] + effluent['XBHe'] + effluent['XBAe'] + effluent['XPe']
   bod_eff = 0.25 * (effluent['SSe'] + effluent['XSe'] + (1 - f_p) * (effluent['XBHe'] + effluent['XBAe']))
   tss_eff = 0.75 * (effluent['XSe'] + effluent['XIe'] + effluent['XBHe'] + effluent['XBAe'] + effluent['XPe'])
   snjk_eff = effluent['SNHe'] + effluent['SNDe'] + effluent['XNDe'] + i_xb*(effluent['XBHe'] + effluent['XBAe']) + i_xp * (effluent['XPe'] + effluent['XIe'])

   eqi = (2*tss_eff + cod_eff + 30*snjk_eff + 10*effluent['SNOe'] + 2*bod_eff)*effluent['Q']/1000


   eqi_integral = simpson(eqi)/1000

   eqi_df = pd.DataFrame(eqi, columns=['EQI'])
   eqi_df['t'] = effluent['t']

   return eqi_df, eqi_integral

def generate_influent(y, ss=0, gwr=0):
   """

   Contributions of different components in urine:
   "SI", "SS", "XI", "XS" "XBH": 0.2462
   "SNH", 0.8598
   "XBA1", "XP1", "SO1", "SNO1", "SND1", "XND1", "SALK1" : 0

   """
   names = ['SI','SS','XI','XS','XBH','XBA','XP','SO','SNO','SNH','SND','XND', 'SALK']
   percentages_ss = [0.2462, 0.2462, 0.2462, 0.2462, 0.2462, 0, 0, 0, 0, 0.8598, 0, 0, 0]

   flows = y['Q'].values.tolist()
   concentrations = y.drop(['t', 'Q'], axis=1).values.tolist()
   loads = []
   for f , c in zip(flows, concentrations):
      loads.append([a*f for a in c])


   new_flows = []
   new_loads = []
   new_concentrations = []

   for q in flows:
      new_flows.append(q - (ss*0.24*0.8*q))

   for l in loads:
      l_1 = [a*b for a,b in zip(l, percentages_ss)]
      l_2 = [ss*a for a in l_1]
      l_3 = [a-b for a,b in zip(l, l_2)]
      new_loads.append(l_3)

   for f, l in zip(new_flows, new_loads):
      new_concentrations.append([a/f for a in l])

   df = pd.DataFrame(new_concentrations, columns=names)
   df.insert(0, 'Q', new_flows)
   df.insert(0, 't', y['t'])

   return df


def interactive_plot(df, exp_data=None):
   def update_plot(var):
        fig, ax = plt.subplots(figsize=(6,3))
        ax.clear()

        ax.plot(df['t'], df[var], color='black')
        if (exp_data is not None) and (var != 't'):
            ax.hlines(exp_data[var], df['t'].iloc[0], df['t'].iloc[-1], linestyles='dashed', color='red', label='exp_data')
            ax.legend(loc='upper right', fontsize=12)
        ax.set_xlabel("Time [$d$]", fontsize=14)
        if var.startswith('Q'):
            ax.set_ylabel(var + ' [$m^3/d$]', fontsize=14)
        else:
            ax.set_ylabel(var + ' [$mg/L$]', fontsize=14)
        ax.tick_params(labelsize=14)
        fig.tight_layout(pad=0.4, w_pad=1, h_pad=1.0)

   _opts = [var for var in df.columns.to_list() if var != 't']

   dropdown = widgets.Dropdown(
   options=_opts,
   value=_opts[0],
   description='Variable:',
   disabled=False,
   layout=widgets.Layout(width='200px'),

   )

   widgets.interact(update_plot, var=dropdown)


def interactive_plot_scenarios(df1, df2, overlap=True):

    def update_plot_overlap(var1, var2):
        fig, (ax1,ax2) = plt.subplots(1, 2, figsize=(12, 3))
        ax1.clear()
        ax1.plot(df1['t'], df1[var1], color='dimgrey', label='Scen 1')
        ax1.plot(df2['t'], df2[var1], ':', color='black', label='Scen 2')
        ax1.set_xlabel("Time [$d$]", fontsize=12)
        ax1.set_title(var1, fontsize=13)
        if var1.startswith('Q'):
            ax1.set_ylabel(var1 + ' [$m^3/d$]', fontsize=12)
        else:
            ax1.set_ylabel(var1 + ' [$mg/L$]', fontsize=12)
        ax1.tick_params(labelsize=12)
        ax1.legend(loc='upper right')

        # fig, ax = plt.subplots(figsize=(5,2))
        ax2.clear()
        ax2.plot(df1['t'], df1[var2], color='dimgrey', label='Scen 1')
        ax2.plot(df2['t'], df2[var2], ':', color='black', label='Scen 2')
        ax2.set_xlabel("Time [$d$]", fontsize=12)
        ax2.set_title(var2, fontsize=13)
        if var2 == 'Q':
            ax2.set_ylabel(var2 + ' [$m^3/d$]', fontsize=12)
        else:
            ax2.set_ylabel(var2 + ' [$mg/L$]', fontsize=12)
        ax2.tick_params(labelsize=12)
        ax2.legend(loc='upper right')

        fig.tight_layout(pad=0.4, w_pad=1, h_pad=1.0)

    def update_plot(var1, var2):
        fig, (ax1,ax2) = plt.subplots(1, 2, figsize=(12, 3))
        ax1.clear()
        ax1.plot(df1['t'], df1[var1], color='black')
        ax1.set_xlabel("Time [$d$]", fontsize=12)
        ax1.set_title('Scenario 1', fontsize=13)
        if var1.startswith('Q'):
            ax1.set_ylabel(var1 + ' [$m^3/d$]', fontsize=12)
        else:
            ax1.set_ylabel(var1 + ' [$mg/L$]', fontsize=12)
        ax1.tick_params(labelsize=12)


        # fig, ax = plt.subplots(figsize=(5,2))
        ax2.clear()
        ax2.plot(df2['t'], df2[var2], color='black')
        ax2.set_xlabel("Time [$d$]", fontsize=12)
        ax2.set_title('Scenario 2', fontsize=13)
        if var2.startswith('Q'):
            ax2.set_ylabel(var2 + ' [$m^3/d$]', fontsize=12)
        else:
            ax2.set_ylabel(var2 + ' [$mg/L$]', fontsize=12)
        ax2.tick_params(labelsize=12)

        fig.tight_layout(pad=0.4, w_pad=1, h_pad=1.0)

    _opts1 = [var for var in df1.columns.to_list() if var != 't']
    _opts2 = [var for var in df2.columns.to_list() if var != 't']

    dropdown1 = widgets.Dropdown(
    options=_opts1,
    value=_opts1[0],
    description='Variable 1:',
    disabled=False,
    layout=widgets.Layout(width='200px'),

    )

    dropdown2 = widgets.Dropdown(
    options=_opts2,
    value=_opts2[0],
    description='Variable 2:',
    disabled=False,
    layout=widgets.Layout(width='200px'),

    )

    if overlap:
        widgets.interact(update_plot_overlap, var1=dropdown1, var2=dropdown2)
    else:
        widgets.interact(update_plot, var1=dropdown1, var2=dropdown2)
    clear_output(wait=True)


    # def update(var1, var2, overlap=True):
    #     if overlap:
    #         update_plot_overlap(var1, var2)
    #     else:
    #         update_plot(var1, var2)
    #     clear_output(wait=True)
    #     display(widgets.HBox([dropdown1, dropdown2]))
    #     plt.show()


    # out = widgets.interactive_output(update, {'var1': dropdown1, 'var2': dropdown2, 'overlap': overlap})

    # display(out)


def plot_results(df, exp_data=None):

   # create figure
   fig = go.Figure()

   columns_to_plot = [var for var in df.columns.to_list() if var != 't']

   # Add surface trace
   for var in columns_to_plot:
      fig.add_trace(go.Scatter(x=df['t'], y=df[var], mode='lines', line={'dash': 'solid', 'color': 'black'}, name=var, visible=False))
      if (exp_data is not None) and (var in exp_data.columns.to_list()):
         fig.add_trace(go.Scatter(x=[df['t'].iloc[0], df['t'].iloc[-1]], y=[exp_data[var][0], exp_data[var][0]], mode='lines', line={'dash': 'dash', 'color': 'red'}, name=var, visible=False))


   # fig.df['t'].visible = True

   default_button = dict(
      label="Select a variable",
      method="update",
      args=[
            {"visible": [False] * len(fig.data)},  # Hide all traces
            {
                "title": "Select a variable to plot",
                "yaxis": {"title": "Values"},
            },
        ],
   )

   dropdown_buttons = [default_button]
   for var in columns_to_plot:
      dropdown_buttons.append(
         dict(
               label=var,
               method="update",
               args=[
                    {"visible": [var == trace.name for trace in fig.data]},  # Show the selected column
                    {"title": f"Plot: {var}", "yaxis": {"title" : [var + " [m3/h]" if var == "Q" else var + " [mg/L]"][0]}},
                ],
            )

      )


   fig.update_layout(
      updatemenus=[
         dict(
               buttons=dropdown_buttons,
               direction="down",
               showactive=True,
               active=0
            )
        ],
        title="Select a variable from the dropdown menu to plot.",
        xaxis_title="Time [days]",
        yaxis_title="Values",
   )
   fig.show()


def plot_results_scenarios(df1, df2):
   # create figure
   fig = go.Figure()

   columns_to_plot = [var for var in df1.columns.to_list() if var != 't']

    # Add surface trace
   for var in columns_to_plot:
      fig.add_trace(go.Scatter(x=df1['t'], y=df1[var], mode='lines', line={'dash': 'solid', 'color': 'dimgray'}, name=f'Scen_1_{var}', visible=False))
      fig.add_trace(go.Scatter(x=df2['t'], y=df2[var], mode='lines', line={'dash': 'dot', 'color': 'black'}, name=f'Scen_2_{var}', visible=False))


   default_button = dict(
      label="Select a variable",
      method="update",
      args=[
            {"visible": [False] * len(fig.data)},  # Hide all traces
            {
                "title": "Select a variable to plot",
                "yaxis": {"title": "Values"},
            },
        ],
   )

   dropdown_buttons = [default_button]
   for i, var in enumerate(columns_to_plot):
      visible_array = [False] * len(fig.data)
      visible_array[i * 2] = True
      visible_array[i * 2 + 1] = True
      dropdown_buttons.append(
         dict(
                label=var,
                method="update",
                args=[
                    {"visible": visible_array},  # Update visibility
                    {"title": f"Plot: {var}", "yaxis": {"title" : [var + " [m3/h]" if var == "Q" else var + " [mg/L]"][0]}},
                ],
            )
      )


   fig.update_layout(
      updatemenus=[
         dict(
               buttons=dropdown_buttons,
               direction="down",
               showactive=True,
               active=0
            )
        ],
      title="Select a variable from the dropdown menu to plot.",
      xaxis_title="Time [days]",
      yaxis_title="Values",
   )
   fig.show()


def run_scenario(influent, *, config=None, initial_state=None,
                 steady_state_influent=None, steady_state_days=150,
                 bypass_max_flow=None, bypass_fraction=None,
                 method='BDF', progress=False, limits=None,
                 exclude_initial_days=0, verbose=False, **solver_options):
    """Independent, reproducible scenario with optional plant bypass.

    The first row defines the initial influent interval, the last row the
    final boundary. If a steady-state influent is provided, equilibrate under
    the chosen configuration; otherwise start from the built-in initial state.
    """
    raw = standardize_stream(influent, allow_zero_flow=False)
    model = BSM1(open_loop=True)
    config = dict(config or {})
    closed_loop = bool(config.pop('closed_loop', False))
    model.configure(**config)
    if bypass_max_flow is not None and bypass_fraction is not None:
        raise ValueError('Choose only one bypass mode')
    if bypass_max_flow is not None:
        treated, bypass = Splitter_2('absolute').output(raw, max_q=bypass_max_flow)
    elif bypass_fraction is not None:
        treated, bypass = Splitter_2('relative').output(raw, frac=1-bypass_fraction)
    else:
        treated, bypass = raw.copy(), None
    if np.any(treated.Q.to_numpy(float) <= model._settler.Q_w):
        raise ValueError('Plant flow must exceed sludge wastage flow in every interval')
    if initial_state is not None and steady_state_influent is not None:
        raise ValueError('Provide initial_state OR steady_state_influent, not both')
    if steady_state_influent is not None:
        ss = steady_state_influent.copy()
        if isinstance(ss, dict):
            ss = pd.DataFrame([ss])
        model.steady_state_sim(0, steady_state_days, ss, method=method, **solver_options)
    model.open_loop = not closed_loop
    if verbose:
        mode = f'closed loop (DO setpoint {model._cont_aer.y_s:g} mg/L)' if closed_loop else f'open loop (fixed last-tank kLa {model._aerobic3.kLa:g} d⁻¹)'
        print(f'BSM1 | {mode} | internal recycle {model._cont_int_rec.k:g}×Qin | RAS {model._cont_ras.k:g}×Qin')
    if closed_loop:
        model._cont_aer._integral_accumulator = 0.0
        model._cont_aer._previous_error = 0.0
    times = treated.t.to_numpy(float)
    states = model.dynamic_sim(float(times[0]), float(times[-1]), treated,
                               initial_state=initial_state, method=method,
                               progress=progress, **solver_options)
    effluent = model.get_effluent()
    discharge = mix_effluent_and_bypass(effluent, bypass) if bypass is not None else as_effluent_stream(effluent)
    if verbose:
        print(f'Completed {len(states)} intervals, t={times[0]:g}–{times[-1]:g} d; mean effluent flow {float(np.mean(effluent.Q)):.1f} m³/d')
    return {'model': model, 'states': states, 'effluent': effluent,
            'discharge': discharge, 'bypass': bypass,
            'kpis': model.get_kpis(limits=limits, exclude_initial_days=exclude_initial_days),
            'discharge_kpis': summarize_stream(discharge, limits=limits,
                                               exclude_initial_days=exclude_initial_days)}


import pickle
import hashlib


def save_scenarios(results, filename):
    """Store lightweight scenario results (no model instances) for fast reuse.

    Only load pickle files you trust. The file is a Python-specific cache,
    not a portable or secure data-exchange format.
    """
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for name, item in results.items():
        if isinstance(item, dict):
            payload[name] = {key: val for key, val in item.items()
                             if key in ('states', 'effluent', 'discharge', 'bypass',
                                        'kpis', 'discharge_kpis', 'config')}
        else:
            payload[name] = item
    with path.open('wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_scenarios(filename):
    """Load a previously saved, trusted scenario cache."""
    with Path(filename).open('rb') as f:
        return pickle.load(f)


def cached_experiment(influent, configurations, *, cache_file,
                      initial_state=None, rebuild=False, progress=True, **kwargs):
    """Compute once; subsequent calls reuse results when inputs/configuration match.

    Fingerprint includes influent data, configurations, initial state and options.
    Cache is intended for the same module version; rebuild after model edits.
    """
    frame = standardize_stream(influent, allow_zero_flow=False)
    fingerprint = hashlib.sha256(pickle.dumps((frame, configurations, initial_state, kwargs),
                                               protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()
    path = Path(cache_file)
    meta = path.with_suffix(path.suffix + '.sha256')
    if not rebuild and path.exists() and meta.exists() and meta.read_text() == fingerprint:
        print(f'Loaded {len(configurations)} scenarios from {path} (no simulation).')
        return load_scenarios(path)
    print(f'Computing {len(configurations)} scenarios; saving results to {path} ...')
    results = run_experiment(frame, configurations, initial_state=initial_state,
                             progress=progress, **kwargs)
    save_scenarios(results, path)
    meta.write_text(fingerprint)
    return load_scenarios(path)


def explore_scenarios(results, *, default_variable='NH4_N'):
    """Instant dropdown-based comparison of already computed effluent time series."""
    if widgets is None:
        raise ImportError('Install ipywidgets to explore scenarios interactively')
    names = list(results)
    if not names:
        raise ValueError('No scenarios available')
    variables = ['Q', 'COD', 'BOD5', 'TSS', 'NH4_N', 'NOx_N', 'TN', 'EQI_rate']
    left = widgets.Dropdown(options=names, value=names[0], description='Scenario A')
    right = widgets.Dropdown(options=names, value=names[min(1, len(names)-1)], description='Scenario B')
    var = widgets.Dropdown(options=variables, value=default_variable, description='Indicator')
    output = widgets.Output()
    def update(*_):
        with output:
            output.clear_output(wait=True)
            plot_scenario_comparison({left.value: results[left.value],
                                      right.value: results[right.value]}, variable=var.value)
            plt.show()
    for control in (left, right, var):
        control.observe(update, names='value')
    display(widgets.VBox([widgets.HBox([left, right, var]), output]))
    update()


def peak_response_delay(influent, effluent, *, input_variable='SNH',
                        output_variable='NH4_N'):
    """Time between input and output maxima; descriptive, not causal residence time."""
    source = standardize_stream(influent)
    outlet = as_effluent_stream(effluent) if 'SIe' in effluent else effluent
    if output_variable not in outlet:
        outlet = stream_quality(outlet)
    if input_variable not in source or output_variable not in outlet:
        raise KeyError('Requested input/output variable not found')
    t_in = float(source.loc[source[input_variable].idxmax(), 't'])
    t_out = float(outlet.loc[outlet[output_variable].idxmax(), 't'])
    return {'input_peak_day': t_in, 'output_peak_day': t_out,
            'peak_delay_days': t_out-t_in}


def decision_table(results, *, quality='NH4_N_flow_weighted_mg_L',
                   energy=None, limits=None):
    """Build a decision table from stream KPIs and optional external energy values.

    energy: mapping scenario name --> daily energy; omit when not validated.
    """
    summary = compare_scenarios(results, limits=limits)
    if quality not in summary:
        raise KeyError(f'Unknown quality metric {quality}')
    table = summary[[quality]].rename(columns={quality: 'quality'}).copy()
    if energy is not None:
        table['energy'] = pd.Series(energy, dtype=float).reindex(table.index)
        if table.energy.isna().any():
            raise ValueError('Missing energy values for one or more scenarios')
    return table


def weighted_decision(table, *, quality_weight=0.5,
                      quality_reference=None, energy_reference=None):
    """Rank precomputed scenarios using dimensionless quality/energy costs."""
    if 'energy' not in table or 'quality' not in table:
        raise ValueError('Table requires quality and energy columns')
    if not 0 <= quality_weight <= 1:
        raise ValueError('quality_weight must be in [0, 1]')
    q_ref = float(quality_reference or table.quality.max())
    e_ref = float(energy_reference or table.energy.max())
    if q_ref <= 0 or e_ref <= 0:
        raise ValueError('Reference values must be positive')
    out = table.copy()
    out['score'] = (quality_weight*out.quality/q_ref +
                    (1-quality_weight)*out.energy/e_ref)
    return out.sort_values('score')


def decision_widget(table):
    """Fast interactive decision-weight slider, with no model execution."""
    if widgets is None:
        raise ImportError('Install ipywidgets for interactive decision analysis')
    slider = widgets.FloatSlider(value=0.5, min=0, max=1, step=0.05,
                                 description='Quality weight',
                                 style={'description_width': 'initial'},
                                 continuous_update=False)
    output = widgets.Output()
    def update(*_):
        with output:
            output.clear_output(wait=True)
            ranking = weighted_decision(table, quality_weight=slider.value)
            display(ranking.round(3))
            print('Preferred scenario:', ranking.index[0])
    slider.observe(update, names='value')
    display(widgets.VBox([slider, output]))
    update()


def normalized_sensitivity(baseline, perturbed, *, parameter_baseline,
                           parameter_perturbed):
    """Finite-difference relative sensitivity of scalar or pandas Series outputs."""
    dp = (parameter_perturbed-parameter_baseline)/parameter_baseline
    if parameter_baseline == 0 or dp == 0:
        raise ValueError('Nonzero baseline and parameter perturbation required')
    baseline = pd.Series(baseline, dtype=float)
    perturbed = pd.Series(perturbed, dtype=float).reindex(baseline.index)
    return ((perturbed-baseline)/baseline.replace(0, np.nan))/dp


def sensitivity_heatmap(matrix, *, title='Normalised parameter sensitivity'):
    """Display a compact sensitivity matrix; NaNs indicate undefined sensitivity."""
    data = pd.DataFrame(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(max(6, 1.3*len(data.columns)+2),
                                    max(3, 0.65*len(data)+1.6)))
    vmax = np.nanmax(np.abs(data.to_numpy())) if np.isfinite(data.to_numpy()).any() else 1
    vmax = max(float(vmax), 1e-12)
    im = ax.imshow(data.to_numpy(), cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=30, ha='right')
    ax.set_yticks(range(len(data.index)), data.index)
    for i in range(len(data.index)):
        for j in range(len(data.columns)):
            value = data.iloc[i, j]
            ax.text(j, i, f'{value:.2f}' if np.isfinite(value) else '—',
                    ha='center', va='center', fontsize=9,
                    color='white' if np.isfinite(value) and abs(value) > vmax*.65 else '#292721')
    ax.set_title(title, loc='left', pad=14, weight='bold')
    fig.colorbar(im, ax=ax, label='Relative sensitivity')
    fig.tight_layout()
    return ax


def residual_diagnostics(observed, predicted):
    """Error metrics for aligned numeric observations and model predictions."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.shape != predicted.shape:
        raise ValueError('Observed and predicted arrays must have matching shapes')
    valid = np.isfinite(observed) & np.isfinite(predicted)
    if not valid.any():
        raise ValueError('No finite observation pairs')
    error = observed[valid]-predicted[valid]
    return {'RMSE': float(np.sqrt(np.mean(error**2))),
            'MAE': float(np.mean(np.abs(error))),
            'bias': float(np.mean(error)), 'n': int(valid.sum())}


def make_synthetic_observations(predicted, *, bias=0., noise_std=0.3,
                                seed=42):
    """Reproducible synthetic data; NOT field measurements."""
    rng = np.random.default_rng(seed)
    values = np.asarray(predicted, dtype=float)
    return values + bias + rng.normal(0, noise_std, size=values.shape)


def bypass_mixing_sweep(treated_stream, raw_stream, fractions):
    """Illustrative *mixing-only* bypass exercise at fixed plant response.

    Does not recompute the plant's response to reduced hydraulic loading.
    Use run_scenario(..., bypass_fraction=...) for physically coupled cases.
    """
    treated = as_effluent_stream(treated_stream) if 'SIe' in treated_stream else standardize_stream(treated_stream)
    raw = standardize_stream(raw_stream)
    if len(raw) == len(treated)+1:
        raw = raw.iloc[:-1].copy().reset_index(drop=True)
        raw['t'] = treated.t.to_numpy()
    if len(raw) != len(treated) or not np.allclose(raw.t, treated.t):
        raise ValueError('Streams must be aligned (or raw must have one extra boundary row)')
    out = {}
    for fraction in fractions:
        if not 0 <= fraction <= 1:
            raise ValueError('Bypass fraction must be between 0 and 1')
        # The treated flow is scaled only for the mixing illustration.
        plant = treated.copy()
        bypass = raw.copy()
        plant['Q'] = (1-fraction)*raw['Q'].to_numpy()
        bypass['Q'] = fraction*raw['Q'].to_numpy()
        out[f'{fraction:.0%} bypass'] = Combiner_2().output(plant, bypass)
    return out



def check_widgets():
    """Display a simple interactive test; user verifies it renders and moves."""
    if widgets is None:
        print('ipywidgets is unavailable. Install with: conda install -c conda-forge ipywidgets')
        return False
    from IPython.display import display as _display
    print(f'ipywidgets {widgets.__version__} detected. Move the slider to verify frontend support.')
    _display(widgets.IntSlider(value=5, min=0, max=10,
                               description='Widget test', continuous_update=False))
    return True


def simulate(influent, config=None, *, initial_state=None, progress=True,
             verbose=True, rtol=1e-5, atol=1e-7, **kwargs):
    """single-scenario runner with reproducible defaults."""
    return run_scenario(influent, config=config or {}, initial_state=initial_state,
                        progress=progress, verbose=verbose, rtol=rtol, atol=atol,
                        **kwargs)


def prepare_library(*, dry=None, rain=None, storm=None, extended=None,
                    initial_state=None, cache_dir='data', rebuild=False,
                    progress=True, scenarios=None):
    """Generate or load selected scenario groups; by default prepare all groups.

    scenarios: None (all), a group name, or iterable of group names.
    Groups: weather, recycle, aeration, kinetic, bypass, source.
    Only inputs required by selected groups need to be supplied.
    rebuild=True forces regeneration of selected groups only.
    Returned dictionary contains only the selected groups.
    """
    available = ('weather', 'recycle', 'aeration', 'kinetic', 'bypass', 'source')
    if scenarios is None:
        selected = set(available)
    elif isinstance(scenarios, str):
        selected = {scenarios}
    else:
        selected = set(scenarios)
    invalid = selected.difference(available)
    if invalid:
        raise ValueError(f'Unknown scenario groups: {sorted(invalid)}. '
                         f'Choose from {available}')
    if not selected:
        return {}
    required = {}
    for group in selected:
        for arg in ({'weather': ('dry', 'rain', 'storm'),
                     'bypass': ('extended',)}.get(group, ('dry',))):
            required[arg] = {'dry': dry, 'rain': rain, 'storm': storm,
                             'extended': extended}[arg]
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f'Missing inputs for selected scenario groups: {missing}')
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    opts = dict(initial_state=initial_state, progress=progress,
                rtol=1e-5, atol=1e-7, rebuild=rebuild)
    groups = {}
    if 'weather' in selected:
        groups['weather'] = {
            'Dry': cached_experiment(dry, {'Dry': {}}, cache_file=root/'p3_weather_dry.pkl', **opts)['Dry'],
            'Rain': cached_experiment(rain, {'Rain': {}}, cache_file=root/'p3_weather_rain.pkl', **opts)['Rain'],
            'Storm': cached_experiment(storm, {'Storm': {}}, cache_file=root/'p3_weather_storm.pkl', **opts)['Storm'],
        }
    if 'recycle' in selected:
        groups['recycle'] = cached_experiment(
            dry, {f'Qint/Qin={r:g}': {'internal_recycle_ratio': r, 'ras_ratio': 1.0}
                  for r in [1., 2., 3., 4., 5.]}, cache_file=root/'p3_recycle.pkl', **opts)
    if 'aeration' in selected:
        groups['aeration'] = cached_experiment(
            dry, {'Fixed kLa=84': {'kla_last': 84.0},
                  **{f'DO setpoint {s:.1f}': {'closed_loop': True, 'do_setpoint': s}
                     for s in [1.5, 2., 3.]}}, cache_file=root/'p3_aeration.pkl', **opts)
    if 'kinetic' in selected:
        # Three one-at-a-time kinetic parameter sweeps; keep the original mu_a
        # labels and cache file to preserve the existing practical's references.
        kinetic_configs = {
            **{f'mu_a={v:.2f}': {'asm_params': {'mu_a': v}}
               for v in [0.35, 0.50, 0.65]},
            # Maximum heterotrophic growth rate (nominal 4.0 d^-1).
            **{f'mu_h={v:.2f}': {'asm_params': {'mu_h': v}}
               for v in [3.0, 4.0, 5.0]},
            # Ammonium half-saturation constant (nominal 1.0 mg N/L).
            **{f'k_nh={v:.2f}': {'asm_params': {'k_nh': v}}
               for v in [0.5, 1.0, 2.0]},
        }
        groups['kinetic'] = cached_experiment(
            dry, kinetic_configs, cache_file=root/'p3_kinetic.pkl', **opts)
    if 'bypass' in selected:
        groups['bypass'] = {}
        for capacity in [None, 25000., 40000., 50000.]:
            label = 'No bypass' if capacity is None else f'{capacity:,.0f} m3/d'
            name = 'none' if capacity is None else str(int(capacity))
            groups['bypass'][label] = cached_experiment(
                extended, {label: {}}, cache_file=root/f'p3_bypass_{name}.pkl',
                bypass_max_flow=capacity, **opts)[label]
    if 'source' in selected:
        groups['source'] = {}
        for fraction in [0., .25, .50, .75]:
            label = f'{fraction:.0%}'
            modified = dry if fraction == 0 else standardize_stream(
                generate_influent(dry, ss=fraction), allow_zero_flow=False)
            groups['source'][label] = cached_experiment(
                modified, {label: {}}, cache_file=root/f'p3_source_{int(fraction*100)}.pkl',
                **opts)[label]
    return groups


def load_library(cache_dir='data'):
    """Load precomputed instructor-generated results; never run simulations."""
    root = Path(cache_dir)
    filenames = {
        'weather': [('Dry','p3_weather_dry.pkl'), ('Rain','p3_weather_rain.pkl'),
                    ('Storm','p3_weather_storm.pkl')],
        'recycle': [('all','p3_recycle.pkl')],
        'aeration': [('all','p3_aeration.pkl')],
        'kinetic': [('all','p3_kinetic.pkl')],
        'bypass': [('No bypass','p3_bypass_none.pkl'),
                   ('25,000 m3/d','p3_bypass_25000.pkl'),
                   ('40,000 m3/d','p3_bypass_40000.pkl'),
                   ('50,000 m3/d','p3_bypass_50000.pkl')],
        'source': [('0%','p3_source_0.pkl'), ('25%','p3_source_25.pkl'),
                   ('50%','p3_source_50.pkl'), ('75%','p3_source_75.pkl')],
    }
    missing = [str(root / filename) for entries in filenames.values()
               for _, filename in entries if not (root / filename).exists()]
    if missing:
        raise FileNotFoundError('Missing precomputed scenario files. Instructor: run '
                                'prepare_library(...) and distribute the data files.\n'
                                + '\n'.join(missing))
    result = {}
    for group, entries in filenames.items():
        result[group] = {}
        for label, filename in entries:
            loaded = load_scenarios(root / filename)
            if label == 'all':
                result[group].update(loaded)
            else:
                result[group][label] = loaded[label]
    print('Loaded all scenario libraries (no numerical simulations).')
    return result



def prepare_ml_dataset(influent, scenario_result, *, scenario='Dry'):
    """Align influent predictors with cached BSM1 effluent output by timestamp.

    Influent values describe the beginning of each solver interval. Returned
    target is the BSM1 effluent NH4-N concentration (NOT field observations).
    """
    raw = standardize_stream(influent, allow_zero_flow=False)
    eff = scenario_result['effluent']
    quality = stream_quality(as_effluent_stream(eff))
    t_out = quality['t'].to_numpy(dtype=float)
    t_in = raw['t'].to_numpy(dtype=float)
    # Solver output is sampled at interval starts; enforce matching time grids.
    idx = np.searchsorted(t_in, t_out)
    if np.any(idx >= len(t_in)) or not np.allclose(t_in[idx], t_out, atol=1e-7, rtol=0):
        raise ValueError('Influent and effluent time grids differ; resample explicitly')
    selected = raw.iloc[idx].reset_index(drop=True)
    out = pd.DataFrame({
        't': t_out,
        'scenario': str(scenario),
        'Q_in': selected['Q'].to_numpy(float),
        'SNH_in': selected['SNH'].to_numpy(float),
        'COD_in': selected[['SI','SS','XI','XS','XBH','XBA','XP']].sum(axis=1).to_numpy(float),
        'SNH_BSM1': quality['NH4_N'].to_numpy(float),
    })
    return out


def add_time_lags(data, columns=('Q_in', 'SNH_in'), lags=(1, 2)):
    """Add past-observation features without crossing scenario boundaries.

    Lag counts are *sample intervals*, not days. Rows lacking history are
    dropped, so all feature columns are usable by scikit-learn.
    """
    df = data.copy()
    if 'scenario' not in df:
        raise ValueError('Dataset must include scenario labels')
    for col in columns:
        if col not in df:
            raise KeyError(col)
        for lag in lags:
            if not isinstance(lag, int) or lag < 1:
                raise ValueError('Lag must be a positive integer')
            df[f'{col}_lag{lag}'] = df.groupby('scenario', sort=False)[col].shift(lag)
    return df.dropna(subset=[f'{col}_lag{lag}' for col in columns for lag in lags]).reset_index(drop=True)


def make_ml_datasets(weather_scenarios, influents, *, seed=42):
    """Build reproducible synthetic-reference datasets from cached trajectories.

    The nominal BSM1 prediction is perturbed by a smooth loading-dependent
    discrepancy and measurement noise. These are *synthetic* targets, never
    independent measurements or evidence of real-world model validity.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for name in ('Dry', 'Rain', 'Storm'):
        if name not in weather_scenarios or name not in influents:
            raise KeyError(f'Missing scenario/influent: {name}')
        frames.append(prepare_ml_dataset(influents[name], weather_scenarios[name], scenario=name))
    ref_flow = float(np.median(frames[0]['Q_in']))
    ref_nh = float(np.median(frames[0]['SNH_in']))
    if ref_flow <= 0 or ref_nh <= 0:
        raise ValueError('Positive reference influent flow and ammonium required')
    for frame in frames:
        flow_ratio = frame['Q_in'].to_numpy(float) / ref_flow
        nh_ratio = frame['SNH_in'].to_numpy(float) / ref_nh
        # The deliberately nonlinear discrepancy is larger outside dry conditions.
        mismatch = 0.35 + 0.55 * (flow_ratio - 1) + 0.28 * (nh_ratio - 1)**2
        noise = rng.normal(0, 0.12, size=len(frame))
        frame['SNH_observed_synthetic'] = np.maximum(
            0., frame['SNH_BSM1'].to_numpy(float) + mismatch + noise)
    return {frame['scenario'].iloc[0]: frame for frame in frames}


def split_ml_datasets(datasets, *, train_fraction=0.6):
    """Chronological dry-weather train/test split; rain/storm are held out."""
    if not 0 < train_fraction < 1:
        raise ValueError('train_fraction must lie strictly between 0 and 1')
    dry = datasets['Dry'].sort_values('t').reset_index(drop=True)
    cut = int(len(dry) * train_fraction)
    if cut < 5 or len(dry)-cut < 3:
        raise ValueError('Not enough dry-weather samples for chronological split')
    return dry.iloc[:cut].copy(), {
        'Dry (held out)': dry.iloc[cut:].copy(),
        'Rain': datasets['Rain'].copy(),
        'Storm': datasets['Storm'].copy(),
    }


def train_data_driven_model(train, *, features=('Q_in','SNH_in','COD_in'),
                            target='SNH_observed_synthetic', method='random_forest'):
    """Fit a supervised model to training rows only; no random time shuffling."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    features = list(features)
    if not features or target in features or 'SNH_BSM1' in features:
        raise ValueError('Purely data-driven features cannot include the target or BSM1 output')
    if method == 'random_forest':
        estimator = RandomForestRegressor(n_estimators=60, min_samples_leaf=3,
                                          random_state=42, n_jobs=-1)
    elif method == 'ridge':
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    elif method == 'neural_network':
        from sklearn.neural_network import MLPRegressor
        # Chronological split is performed by the notebook; do not use the
        # MLP's random early-stopping validation split for time-series data.
        estimator = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(16, 8), activation='relu',
                         solver='adam', max_iter=1200, random_state=42))
    else:
        raise ValueError('method must be random_forest, ridge or neural_network')
    estimator.fit(train[features], train[target])
    return estimator


def train_hybrid_model(train, *, features=('Q_in','SNH_in','COD_in'),
                       target='SNH_observed_synthetic', method='ridge'):
    """Learn the difference between synthetic reference and nominal BSM1."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    features = list(features)
    if target in features:
        raise ValueError('Target leakage: do not include observed values as predictors')
    residual = train[target] - train['SNH_BSM1']
    if method == 'ridge':
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    elif method == 'random_forest':
        estimator = RandomForestRegressor(n_estimators=60, min_samples_leaf=3,
                                          random_state=42, n_jobs=-1)
    else:
        raise ValueError('method must be ridge or random_forest')
    estimator.fit(train[features], residual)
    return estimator


def evaluate_predictions(data, data_driven, hybrid, *,
                         features=('Q_in','SNH_in','COD_in'),
                         hybrid_features=None, target='SNH_observed_synthetic'):
    """Return aligned predictions and RMSE/MAE/bias on a supplied test set."""
    df = data.copy()
    y = df[target].to_numpy(float)
    df['Mechanistic'] = df['SNH_BSM1'].to_numpy(float)
    df['Data-driven'] = np.maximum(0., data_driven.predict(df[list(features)]))
    hf = list(features if hybrid_features is None else hybrid_features)
    df['Hybrid'] = np.maximum(0., df['Mechanistic'] + hybrid.predict(df[hf]))
    rows = []
    for model in ('Mechanistic', 'Data-driven', 'Hybrid'):
        rows.append({'Model': model, **residual_diagnostics(y, df[model].to_numpy(float))})
    return df, pd.DataFrame(rows).set_index('Model')


def plot_model_comparison(predictions, *, title='Model comparison',
                          target='SNH_observed_synthetic'):
    """Compare synthetic observations with three modelling approaches."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    styles = [('Mechanistic', '#0a64c8'), ('Data-driven', '#d77565'),
              ('Hybrid', '#328c83')]
    ax.plot(predictions['t'], predictions[target], color='#292721',
            linewidth=1.3, alpha=.7, label='Synthetic observations')
    for name, color in styles:
        ax.plot(predictions['t'], predictions[name], color=color,
                linewidth=1.7, label=name)
    _style_axes(ax, title=title, ylabel='Effluent NH₄-N (mg N/L)')
    ax.set_xlabel('Time (days)')
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    return ax


def feature_set_widget(prediction_sets, *, scenario='Dry (held out)'):
    """Instantly compare precomputed feature-set predictions, without refitting."""
    if widgets is None:
        raise ImportError('ipywidgets is required')
    options = list(prediction_sets)
    dropdown = widgets.Dropdown(options=options, description='Features')
    output = widgets.Output()
    def update(*_):
        with output:
            output.clear_output(wait=True)
            frame, scores = prediction_sets[dropdown.value][scenario]
            plot_model_comparison(frame, title=f'{scenario}: {dropdown.value}')
            plt.show()
            display(scores.round(3))
    dropdown.observe(update, names='value')
    display(widgets.VBox([dropdown, output]))
    update()


def evaluate_models(data, models, *, features=('Q_in', 'SNH_in', 'COD_in'),
                    hybrid=None, hybrid_features=None,
                    target='SNH_observed_synthetic'):
    """Evaluate BSM1, any named data-driven estimators and optional hybrid.

    models is a mapping such as {'Random Forest': rf, 'Neural Network': nn}.
    All estimators must already be trained on the dry-weather training subset.
    Returns (prediction_dataframe, score_dataframe), without fitting anything.
    """
    df = data.copy()
    y = df[target].to_numpy(float)
    df['Mechanistic'] = df['SNH_BSM1'].to_numpy(float)
    for name, model in models.items():
        if name in df.columns or name in ('Hybrid', 'Mechanistic'):
            raise ValueError(f'Conflicting model name: {name}')
        df[name] = np.maximum(0., model.predict(df[list(features)]))
    if hybrid is not None:
        hf = list(features if hybrid_features is None else hybrid_features)
        df['Hybrid'] = np.maximum(0., df['Mechanistic'] + hybrid.predict(df[hf]))
    names = ['Mechanistic', *models.keys()]
    if hybrid is not None:
        names.append('Hybrid')
    rows = [{'Model': name, **residual_diagnostics(y, df[name].to_numpy(float))}
            for name in names]
    return df, pd.DataFrame(rows).set_index('Model')


def plot_ml_model_comparison(predictions, *, title='Model comparison',
                             target='SNH_observed_synthetic'):
    """Plot BSM1, Random Forest, neural network and hybrid predictions."""
    palette = {'Mechanistic': '#0a64c8', 'Random Forest': '#d77565',
               'Neural Network': '#9271bc', 'Hybrid': '#328c83'}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(predictions['t'], predictions[target], color='#292721',
            linewidth=1.3, alpha=.75, label='Synthetic observations')
    for name in ('Mechanistic', 'Random Forest', 'Neural Network', 'Hybrid'):
        if name in predictions:
            ax.plot(predictions['t'], predictions[name], color=palette[name],
                    linewidth=1.5, label=name)
    _style_axes(ax, title=title, ylabel='Effluent NH₄-N (mg N/L)')
    ax.set_xlabel('Time (days)')
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    return ax


def train_nn_architectures(train, test, *,
                           architectures=((8,), (16, 8), (32, 16, 8)),
                           features=('Q_in', 'SNH_in', 'COD_in'),
                           target='SNH_observed_synthetic'):
    """Compare network sizes on chronologically separated training/test data.

    Test scores are for illustration only; choose architecture using a
    separate chronological validation set in a real modelling study.
    """
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    rows = []
    fitted = {}
    for layers in architectures:
        model = make_pipeline(StandardScaler(),
                              MLPRegressor(hidden_layer_sizes=tuple(layers),
                                           solver='adam', max_iter=1200,
                                           random_state=42))
        model.fit(train[list(features)], train[target])
        y_train = model.predict(train[list(features)])
        y_test = model.predict(test[list(features)])
        rows.append({'Architecture': str(tuple(layers)),
                     'Train RMSE': float(np.sqrt(np.mean((train[target].to_numpy() - y_train)**2))),
                     'Test RMSE': float(np.sqrt(np.mean((test[target].to_numpy() - y_test)**2)))})
        fitted[str(tuple(layers))] = model
    return pd.DataFrame(rows).set_index('Architecture'), fitted


def mix_scenarios_with_river(capacity_scenarios, river):
    """Mix WWTP discharge scenarios with a river background stream."""

    river = standardize_stream(river)
    components = list(ASM1_COMPONENTS)

    mixed_scenarios = {}
    comparison = {}

    for name, scenario in capacity_scenarios.items():

        discharge = standardize_stream(scenario["discharge"])

        # Align river data with discharge time grid
        river_aligned = pd.DataFrame({"t": discharge["t"]})

        for col in components + ["Q"]:
            river_aligned[col] = np.interp(
                discharge["t"].to_numpy(),
                river["t"].to_numpy(),
                river[col].to_numpy()
            )

        # Flow-weighted mixing
        Q_wwtp = discharge["Q"].to_numpy()
        Q_river = river_aligned["Q"].to_numpy()
        Q_total = Q_wwtp + Q_river

        if np.any(Q_total <= 0):
            raise ValueError(
                f"Non-positive total flow in scenario '{name}'."
            )

        mixed = pd.DataFrame({
            "t": discharge["t"],
            "Q": Q_total
        })

        for col in components:
            mixed[col] = (
                Q_wwtp * discharge[col].to_numpy()
                + Q_river * river_aligned[col].to_numpy()
            ) / Q_total

        quality = stream_quality(mixed)

        mixed_scenarios[name] = quality

        comparison[name] = {
            var: quality[var].mean()
            for var in ("COD", "NH4_N", "TN")
        }

    comparison_df = pd.DataFrame(comparison).T

    return mixed_scenarios, comparison_df

def plot_river_scenarios(
    mixed_scenarios,
    variables=("COD", "NH4_N", "TN"),
    figsize=(9, 8),
    title="River water quality — bypass scenarios"
):
    """Plot downstream river quality for multiple bypass scenarios."""

    fig, axes = plt.subplots(
        len(variables), 1,
        figsize=figsize,
        sharex=True,
        squeeze=False
    )

    axes = axes[:, 0]

    for ax, variable in zip(axes, variables):

        for i, (name, quality) in enumerate(mixed_scenarios.items()):
            ax.plot(
                quality["t"],
                quality[variable],
                label=str(name),
                color=PLOT_COLORS[i % len(PLOT_COLORS)],
                lw=2
            )

        _style_axes(
            ax,
            ylabel=f"{variable} (mg/L)"
        )

    axes[0].set_title(
        title,
        loc="left",
        fontsize=13,
        weight="bold",
        pad=15,
        color="#292721"
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=min(3, len(labels)),
        frameon=False,
        fontsize=9
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))

    return fig, axes

def pollutant_metrics(influent, effluent, variable="NH4_N"):
    """Calculate and display concentration, load and removal metrics."""

    # Standardize streams and calculate quality indicators
    influent = stream_quality(standardize_stream(influent))
    effluent = stream_quality(standardize_stream(effluent))

    def calculate(stream):
        t = stream["t"].to_numpy()
        Q = stream["Q"].to_numpy()
        C = stream[variable].to_numpy()

        volume = np.trapezoid(Q, t)
        mass = 1e-3 * np.trapezoid(Q * C, t)

        return {
            "mean": np.trapezoid(C, t) / (t[-1] - t[0]),
            "max": np.max(C),
            "flow_weighted": 1000 * mass / volume if volume > 0 else np.nan,
            "volume": volume,
            "mass": mass,
        }

    m_in = calculate(influent)
    m_out = calculate(effluent)

    efficiency = (
        100 * (1 - m_out["mass"] / m_in["mass"])
        if m_in["mass"] > 0 else np.nan
    )

    print(f"\n{'=' * 65}")
    print(f" POLLUTANT METRICS — {variable}")
    print(f"{'=' * 65}")
    print(f"{'Indicator':<38} {'Influent':>12} {'Effluent':>12}")
    print("-" * 65)

    indicators = [
        ("Mean concentration (mg/L)", "mean"),
        ("Maximum concentration (mg/L)", "max"),
        ("Flow-weighted concentration (mg/L)", "flow_weighted"),
        ("Total volume (m³)", "volume"),
        ("Total pollutant mass (kg)", "mass"),
    ]

    for label, key in indicators:
        print(
            f"{label:<38} "
            f"{m_in[key]:>12,.2f} "
            f"{m_out[key]:>12,.2f}"
        )

    print("-" * 65)
    print(f"{'Mass removal efficiency (%)':<38} {efficiency:>25.2f}")
    print(f"{'=' * 65}\n")

def bypass_metrics(scenario, influent):
    """Calculate bypass volume, fraction and duration."""

    bypass = standardize_stream(scenario["bypass"])
    influent = standardize_stream(influent)

    t = bypass["t"].to_numpy()
    Q_bypass = bypass["Q"].to_numpy()

    Q_in = np.interp(
        t,
        influent["t"].to_numpy(),
        influent["Q"].to_numpy()
    )

    bypass_volume = np.trapezoid(Q_bypass, t)
    influent_volume = np.trapezoid(Q_in, t)

    bypass_fraction = (
        100 * bypass_volume / influent_volume
        if influent_volume > 0 else np.nan
    )

    bypass_duration = 24 * np.trapezoid(
        (Q_bypass > 0).astype(float), t
    )

    return {
        "Bypass volume (m3)": bypass_volume,
        "Bypass fraction (%)": bypass_fraction,
        "Bypass duration (h)": bypass_duration
    }

def discharge_metrics(scenario, variable="COD"):
    """Calculate pollutant discharge metrics for a bypass scenario."""

    discharge = standardize_stream(scenario["discharge"])
    quality = stream_quality(discharge)

    t = quality["t"].to_numpy()
    Q = quality["Q"].to_numpy()
    C = quality[variable].to_numpy()

    load = 1e-3 * Q * C

    return {
        f"Total {variable} (kg)": np.trapezoid(load, t),
        f"Maximum {variable} (mg/L)": np.max(C),
        f"Maximum {variable} load (kg/day)": np.max(load)
    }

def capacity_benefit(
    metrics,
    scenario_a,
    scenario_b,
    capacity_a,
    capacity_b,
    variable="COD"
):
    """Compare pollutant discharge between two capacity settings."""

    column = f"Total {variable} (kg)"

    mass_a = metrics.loc[scenario_a, column]
    mass_b = metrics.loc[scenario_b, column]

    reduction = mass_a - mass_b

    return {
        f"{variable} reduction (kg)": reduction,
        "Relative reduction (%)": (
            100 * reduction / mass_a
            if mass_a > 0 else np.nan
        ),
        "Reduction per capacity increment": (
            reduction / (capacity_b - capacity_a)
            if capacity_b > capacity_a else np.nan
        )
    }

def integrate_load(t, load):
    """Integrate a pollutant load (kg/day) over time (days)."""
    return np.trapezoid(load, t)
