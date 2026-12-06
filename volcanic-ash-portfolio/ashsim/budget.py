"""Boundary-integrated mass budget; kg, not concentrations or thickness."""
import numpy as np

RATE_NAMES = ('top_in', 'top_out', 'side_in', 'side_out', 'ground', 'roof',
              'top_adv_in', 'top_adv_out', 'top_diff_in', 'top_diff_out')


class Budget:
    def __init__(self, initial_mass):
        self.initial_mass = np.array(initial_mass, dtype=float)
        self.cumulative = {key:np.zeros_like(self.initial_mass) for key in RATE_NAMES}
        self.max_relative_error = 0.

    def add(self, rates, dt):
        for key in RATE_NAMES:
            self.cumulative[key] += rates[key]*dt

    def rows(self, time_s, air_mass, ground_mass, roof_mass, particles, dt_s=0.):
        c = self.cumulative
        error = (c['top_in']+c['side_in']-c['top_out']-c['side_out']
               -ground_mass-roof_mass)-(air_mass-self.initial_mass)
        scale = self.initial_mass+c['top_in']+c['side_in']
        relative = np.zeros_like(error)
        np.divide(error, scale, out=relative, where=scale > 0)
        if np.any((scale == 0)&(error != 0)):
            raise FloatingPointError('Nonzero mass error with zero initial/incoming mass')
        self.max_relative_error = max(self.max_relative_error, float(np.max(np.abs(relative))))
        result = []
        for k, p in enumerate(particles):
            row = {'time_s':float(time_s), 'class_index':k, 'diameter_um':p.diameter_um,
                 'dt_s':float(dt_s), 'initial_mass_kg':float(self.initial_mass[k]),
                 'air_mass_kg':float(air_mass[k]), 'ground_mass_kg':float(ground_mass[k]),
                 'roof_mass_kg':float(roof_mass[k]), 'error_kg':float(error[k]),
                 'relative_error':float(relative[k]),
                 'relative_error_scale':'initial_mass + cumulative_incoming_mass'}
            row.update({name+'_kg':float(c[name][k]) for name in RATE_NAMES
                        if name not in ['ground', 'roof']})
            result.append(row)
        return result
