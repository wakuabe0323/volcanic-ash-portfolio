"""Conservative finite-volume advection/diffusion, absorbing horizontal surfaces.

All external budget rates and deposition maps come from the very same face
fluxes used in the concentration update. No divergence projection or global
mass renormalization is performed.
"""
import numpy as np
from .budget import Budget
from .grid import face_masks


def positive(a):
    return np.maximum(a, 0.)


def vanleer(a, b):
    result = np.zeros_like(a)
    same = (a*b) > 0
    np.divide(2*a*b, a+b, out=result, where=same)
    return result


class Solver:
    def __init__(self, grid, wind, particles, cfg, initial=None):
        self.grid, self.wind, self.particles, self.cfg = grid, wind, particles, cfg
        self.periodic = cfg['boundary']['lateral'] == 'periodic'
        self.second_order = cfg['advection_scheme'] == 'muscl_vanleer'
        self.mx, self.my, self.mz = face_masks(grid, self.periodic)
        self.vx, self.vy, self.wz = wind.faces(self.periodic)
        self.vx = np.where(self.mx, self.vx, 0.)
        self.vy = np.where(self.my, self.vy, 0.)
        self.ws = np.array([p.settling_ms for p in particles])
        # Vertical ash velocity = air velocity minus settling velocity.
        self.az = self.wz[None, :, :, :]-self.ws[:, None, None, None]
        self.flux = np.broadcast_to(np.asarray(cfg['boundary']['top_flux_kgm2s'], float), self.ws.shape).copy()
        if np.any((self.ws == 0)&(self.flux > 0)):
            raise ValueError('Positive top flux cannot be converted to C_top when settling speed is zero')
        self.ctop = np.zeros_like(self.ws)
        np.divide(self.flux, self.ws, out=self.ctop, where=self.ws > 0)
        self.Kh, self.Kv = cfg['diffusion']['K_h'], cfg['diffusion']['K_v']
        self.time = 0.; self.steps = 0; self.dt_history = []
        shape = (len(particles),)+grid.shape
        if initial is not None:
            c = np.array(initial, dtype=float)
            if c.shape != shape:raise ValueError('Initial concentration shape mismatch')
        elif cfg['initial'] == 'zero':c = np.zeros(shape)
        elif cfg['initial'] == 'top_value':c = np.broadcast_to(self.ctop[:, None, None, None], shape).copy()
        else:
            settings = cfg['initial_gaussian']
            cx, cy, cz = settings['center_m']; sx, sy, sz = settings['sigma_m']
            exponent = ((grid.x[None, None, :]-cx)/sx)**2+((grid.y[None, :, None]-cy)/sy)**2+((grid.z[:, None, None]-cz)/sz)**2
            blob = settings['amplitude_kgm3']*np.exp(-.5*exponent)
            c = np.broadcast_to(blob, shape).copy()
        c[:, ~grid.fluid] = 0.
        self._check(c)
        self.concentration = c
        self.ground_deposition = np.zeros((len(particles), len(grid.y), len(grid.x)))
        self.roof_deposition = np.zeros_like(self.ground_deposition)
        self.budget = Budget(grid.mass(c))
        self.stable_dt = self._stable_dt()

    def _check(self, c):
        if not np.all(np.isfinite(c)) or np.min(c) < 0:
            raise FloatingPointError('Concentration became nonfinite or negative; no clipping/renormalization applied')
        if np.any(c[:, ~self.grid.fluid] != 0):
            raise FloatingPointError('Concentration inside a solid is nonzero')

    def _stable_dt(self):
        g = self.grid
        xrate = (positive(self.vx[:, :, 1:])+positive(-self.vx[:, :, :-1]))/g.dx
        yrate = (positive(self.vy[:, 1:, :])+positive(-self.vy[:, :-1, :]))/g.dy
        active = self.mz.copy()
        active[0] = g.fluid[0]
        active[1:-1] |= (~g.fluid[:-1])&g.fluid[1:]
        zvelocity = np.where(active[None, :, :, :], self.az, 0.)
        zrate = (positive(zvelocity[:, 1:])+positive(-zvelocity[:, :-1]))/g.dz[None, :, None, None]
        adv = xrate[None, :, :, :]+yrate[None, :, :, :]+zrate
        dxmask = self.mx.copy(); dymask = self.my.copy()
        if not self.periodic:
            dxmask[:, :, 0] = dxmask[:, :, -1] = False
            dymask[:, 0, :] = dymask[:, -1, :] = False
        diff = self.Kh*(dxmask[:, :, 1:].astype(float)+dxmask[:, :, :-1])/g.dx**2
        diff+=self.Kh*(dymask[:, 1:, :].astype(float)+dymask[:, :-1, :])/g.dy**2
        if len(g.z) > 1:
            distance = np.diff(g.z)
            coeff = self.Kv*self.mz[1:-1]/distance[:, None, None]
            diff[:-1]+=coeff/g.dz[:-1, None, None]
            diff[1:]+=coeff/g.dz[1:, None, None]
        if self.cfg['boundary']['top_diffusion'] == 'dirichlet':
            diff[-1]+=2*self.Kv/g.dz[-1]**2
        # Limit the time step using both advection and diffusion.
        combined = (2. if self.second_order else 1.)*adv+diff[None, :, :, :]
        maximum = float(np.max(combined[:, g.fluid]))
        combined_dt = self.cfg['cfl']/maximum if maximum > 0 else np.inf
        directional = []
        for width, velocity in [(g.dx, self.vx), (g.dy, self.vy)]:
            speed = float(np.max(np.abs(velocity)))
            if speed:directional.append(self.cfg['cfl']*width/speed)
        speed = np.max(np.abs(zvelocity), axis=(0, 2, 3))
        for k in range(len(g.z)):
            v = max(speed[k], speed[k+1])
            if v:directional.append(self.cfg['cfl']*g.dz[k]/v)
        K = max(self.Kh, self.Kv)
        diffusion_dt = .9*min(g.dx, g.dy, float(g.dz.min()))**2/(6*K) if K else np.inf
        value = min([self.cfg['dt_max_s'], combined_dt, diffusion_dt]+directional)
        if not np.isfinite(value) or value <= 0:raise ValueError('Invalid stable time step')
        return float(value)

    def _slope(self, c, axis, width, periodic):
        if not self.second_order:return None
        left = c-np.roll(c, 1, axis=axis)
        right = np.roll(c, -1, axis=axis)-c
        if axis == 1:
            distances = np.diff(self.grid.z)
            dl = np.r_[self.grid.dz[0], distances][None, :, None, None]
            dr = np.r_[distances, self.grid.dz[-1]][None, :, None, None]
            widths = self.grid.dz[None, :, None, None]
        else:dl = dr = widths = width
        result = vanleer(left/dl, right/dr)
        cap = 2*np.minimum(np.minimum(np.abs(left), np.abs(right)), c)/widths
        result = np.clip(result, -cap, cap)
        fluid = self.grid.fluid
        ok = fluid&np.roll(fluid, 1, axis=axis-1)&np.roll(fluid, -1, axis=axis-1)
        if not periodic:
            index = [slice(None)]*3
            index[axis-1] = 0; ok[tuple(index)] = False
            index[axis-1] = -1; ok[tuple(index)] = False
        result*=ok[None, :, :, :]
        return result

    def rhs(self, c):
        g = self.grid
        nc, nz, ny, nx = c.shape
        sx = self._slope(c, 3, g.dx, self.periodic)
        sy = self._slope(c, 2, g.dy, self.periodic)
        sz = self._slope(c, 1, None, False)
        fx = np.zeros((nc, nz, ny, nx+1)); fy = np.zeros((nc, nz, ny+1, nx)); fz = np.zeros((nc, nz+1, ny, nx))
        left = c[:, :, :, :-1] if sx is None else c[:, :, :, :-1]+.5*g.dx*sx[:, :, :, :-1]
        right = c[:, :, :, 1:] if sx is None else c[:, :, :, 1:]-.5*g.dx*sx[:, :, :, 1:]
        a = self.vx[None, :, :, 1:-1]
        fx[:, :, :, 1:-1] = (a*np.where(a >= 0, left, right)-self.Kh*np.diff(c, axis=3)/g.dx)*self.mx[None, :, :, 1:-1]
        lower = c[:, :, :-1, :] if sy is None else c[:, :, :-1, :]+.5*g.dy*sy[:, :, :-1, :]
        upper = c[:, :, 1:, :] if sy is None else c[:, :, 1:, :]-.5*g.dy*sy[:, :, 1:, :]
        a = self.vy[None, :, 1:-1, :]
        fy[:, :, 1:-1, :] = (a*np.where(a >= 0, lower, upper)-self.Kh*np.diff(c, axis=2)/g.dy)*self.my[None, :, 1:-1, :]
        if self.periodic:
            left = c[:, :, :, -1] if sx is None else c[:, :, :, -1]+.5*g.dx*sx[:, :, :, -1]
            right = c[:, :, :, 0] if sx is None else c[:, :, :, 0]-.5*g.dx*sx[:, :, :, 0]
            a = self.vx[None, :, :, 0]
            face = (a*np.where(a >= 0, left, right)-self.Kh*(c[:, :, :, 0]-c[:, :, :, -1])/g.dx)*self.mx[None, :, :, 0]
            fx[:, :, :, 0] = fx[:, :, :, -1] = face
            lower = c[:, :, -1, :] if sy is None else c[:, :, -1, :]+.5*g.dy*sy[:, :, -1, :]
            upper = c[:, :, 0, :] if sy is None else c[:, :, 0, :]-.5*g.dy*sy[:, :, 0, :]
            a = self.vy[None, :, 0, :]
            face = (a*np.where(a >= 0, lower, upper)-self.Kh*(c[:, :, 0, :]-c[:, :, -1, :])/g.dy)*self.my[None, :, 0, :]
            fy[:, :, 0, :] = fy[:, :, -1, :] = face
        else:
            a = self.vx[None, :, :, 0]
            fx[:, :, :, 0] = a*np.where(a >= 0, self.ctop[:, None, None], c[:, :, :, 0])
            a = self.vx[None, :, :, -1]
            fx[:, :, :, -1] = a*np.where(a >= 0, c[:, :, :, -1], self.ctop[:, None, None])
            a = self.vy[None, :, 0, :]
            fy[:, :, 0, :] = a*np.where(a >= 0, self.ctop[:, None, None], c[:, :, 0, :])
            a = self.vy[None, :, -1, :]
            fy[:, :, -1, :] = a*np.where(a >= 0, c[:, :, -1, :], self.ctop[:, None, None])
            fx[:, :, :, 0]*=self.mx[None, :, :, 0]; fx[:, :, :, -1]*=self.mx[None, :, :, -1]
            fy[:, :, 0, :]*=self.my[None, :, 0, :]; fy[:, :, -1, :]*=self.my[None, :, -1, :]
        lower = c[:, :-1] if sz is None else c[:, :-1]+.5*g.dz[None, :-1, None, None]*sz[:, :-1]
        upper = c[:, 1:] if sz is None else c[:, 1:]-.5*g.dz[None, 1:, None, None]*sz[:, 1:]
        a = self.az[:, 1:-1]
        if nz > 1:
            fz[:, 1:-1] = (a*np.where(a >= 0, lower, upper)-self.Kv*np.diff(c, axis=1)/np.diff(g.z)[None, :, None, None])*self.mz[None, 1:-1]
            surface = (~g.fluid[:-1])&g.fluid[1:]
            fz[:, 1:-1] = np.where(surface[None, :, :, :], np.minimum(a, 0.)*c[:, 1:], fz[:, 1:-1])
        fz[:, 0] = np.minimum(self.az[:, 0], 0.)*c[:, 0]*g.fluid[None, 0]
        a = self.az[:, -1]
        top_adv = a*np.where(a >= 0, c[:, -1], self.ctop[:, None, None])
        top_diff = np.zeros_like(top_adv)
        if self.cfg['boundary']['top_diffusion'] == 'dirichlet':
            top_diff = -self.Kv*(self.ctop[:, None, None]-c[:, -1])/(.5*g.dz[-1])
        fz[:, -1] = top_adv+top_diff
        derivative = -(np.diff(fx, axis=3)/g.dx+np.diff(fy, axis=2)/g.dy+
                     np.diff(fz, axis=1)/g.dz[None, :, None, None])
        derivative[:, ~g.fluid] = 0.
        # Use the same face flux for concentration loss and surface deposition.
        bottom_flux = np.take_along_axis(fz[:, :-1], g.surface_k[None, None, :, :], axis=1)[:, 0]
        deposition = -bottom_flux
        if np.min(deposition) < 0:raise FloatingPointError('Surface emitted ash')
        ground = deposition*(~g.footprint)[None, :, :]
        roof = deposition*g.footprint[None, :, :]
        area = g.dx*g.dy
        sums = lambda x:np.sum(x, axis=(1, 2))*area
        rates = {'top_adv_in':sums(positive(-top_adv)), 'top_adv_out':sums(positive(top_adv)),
               'top_diff_in':sums(positive(-top_diff)), 'top_diff_out':sums(positive(top_diff)),
               'ground':sums(ground), 'roof':sums(roof)}
        rates['top_in'] = rates['top_adv_in']+rates['top_diff_in']
        rates['top_out'] = rates['top_adv_out']+rates['top_diff_out']
        rates['side_in'] = np.zeros(nc); rates['side_out'] = np.zeros(nc)
        if not self.periodic:
            ax = g.dy*g.dz[None, :, None]; ay = g.dx*g.dz[None, :, None]
            rates['side_in'] = np.sum((positive(fx[:, :, :, 0])+positive(-fx[:, :, :, -1]))*ax, axis=(1, 2))
            rates['side_in']+=np.sum((positive(fy[:, :, 0, :])+positive(-fy[:, :, -1, :]))*ay, axis=(1, 2))
            rates['side_out'] = np.sum((positive(-fx[:, :, :, 0])+positive(fx[:, :, :, -1]))*ax, axis=(1, 2))
            rates['side_out']+=np.sum((positive(-fy[:, :, 0, :])+positive(fy[:, :, -1, :]))*ay, axis=(1, 2))
        return derivative, rates, ground, roof

    def advance(self, dt):
        if not np.isfinite(dt) or dt <= 0 or dt > self.stable_dt*(1+1e-10):
            raise ValueError('Time step exceeds the conservative positivity bound')
        c = self.concentration
        derivative, rates, ground, roof = self.rhs(c)
        trial = c+dt*derivative
        self._check(trial)
        if self.second_order:
            d2, r2, g2, roof2 = self.rhs(trial)
            trial = .5*c+.5*(trial+dt*d2)
            rates = {name:.5*(rates[name]+r2[name]) for name in rates}
            ground = .5*(ground+g2); roof = .5*(roof+roof2)
            self._check(trial)
        self.concentration = trial
        self.ground_deposition+=dt*ground
        self.roof_deposition+=dt*roof
        self.budget.add(rates, dt)
        self.time+=dt; self.steps+=1; self.dt_history.append(dt)
        return self.budget_rows(dt)

    def budget_rows(self, dt=0.):
        g = self.grid
        return self.budget.rows(self.time, g.mass(self.concentration),
            np.sum(self.ground_deposition, axis=(1, 2))*g.dx*g.dy,
            np.sum(self.roof_deposition, axis=(1, 2))*g.dx*g.dy, self.particles, dt)

    def run_until(self, end_time):
        while self.time < end_time-1e-11:
            if self.steps >= self.cfg['max_steps']:raise RuntimeError('max_steps exceeded')
            self.advance(min(self.stable_dt, end_time-self.time))
        return self.concentration
