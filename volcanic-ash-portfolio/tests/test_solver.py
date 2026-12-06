import unittest
import numpy as np
from ashsim.config import validated
from ashsim.grid import make_box
from ashsim.wind import load_grid_and_wind, Wind
from ashsim.particles import make_particles
from ashsim.solver import Solver


def model(overrides, initial=None, vertical_wind=None):
    cfg = validated(overrides)
    grid, wind, _ = load_grid_and_wind(cfg)
    if vertical_wind is not None:wind.w[:] = vertical_wind
    return Solver(grid, wind, make_particles(cfg['particles']), cfg, initial)


def moments(solver):
    g = solver.grid
    mass = solver.concentration[0]*g.volume
    total = mass.sum()
    mean_x = (mass*g.x[None, None, :]).sum()/total
    mean_z = (mass*g.z[:, None, None]).sum()/total
    var_x = (mass*(g.x[None, None, :]-mean_x)**2).sum()/total
    var_z = (mass*(g.z[:, None, None]-mean_z)**2).sum()/total
    return np.array([mean_x, mean_z, var_x, var_z])


class TransportTests(unittest.TestCase):
    def assert_budget(self, solver):
        for row in solver.budget_rows():
            self.assertLess(abs(row['relative_error']), 1e-11)
        self.assertGreaterEqual(solver.concentration.min(), 0.)

    def test_T1_settling_front_and_steady_flux(self):
        s = model({'domain':{'nx':1, 'ny':1, 'nz':60}, 'diffusion':{'K_h':0., 'K_v':0.}, 'dt_max_s':10.})
        s.run_until(100.)
        fraction = s.concentration[0, :, 0, 0]/s.ctop[0]
        front = np.interp(.5, fraction, s.grid.z)
        self.assertLess(abs(front-(300-s.ws[0]*100)), 5.)
        self.assert_budget(s)
        s.run_until(900.)
        np.testing.assert_allclose(s.concentration, s.ctop[0], rtol=1e-5)
        _, _, ground, roof = s.rhs(s.concentration)
        np.testing.assert_allclose(ground, 1., rtol=1e-5)
        self.assertEqual(roof.sum(), 0.)
        self.assert_budget(s)

    def test_T2_horizontal_uniformity_and_steady_deposition(self):
        s = model({'domain':{'nx':4, 'ny':2, 'nz':60}, 'wind':{'mode':'uniform', 'u_ms':4.},
                 'diffusion':{'K_h':0., 'K_v':0.}, 'dt_max_s':10.})
        s.run_until(900.)
        np.testing.assert_allclose(s.concentration, s.ctop[0], rtol=1e-5)
        self.assertLess(np.ptp(s.concentration, axis=3).max(), 1e-12)
        self.assert_budget(s)

    def test_T3_blob_centroid_and_diffusion_variance(self):
        cfg = {'domain':{'nx':120, 'ny':1, 'nz':140, 'dx_m':.5, 'dy_m':.5, 'dz_m':.5},
             'wind':{'mode':'uniform', 'u_ms':1.},
             'particles':{'settling':'fixed', 'fixed_speeds_ms':.5},
             'diffusion':{'K_h':.5, 'K_v':.5}, 'boundary':{'top_flux_kgm2s':0.},
             'initial':'gaussian', 'initial_gaussian':{'center_m':[25., .25, 45.],
                'sigma_m':[3., 1., 3.]}, 'advection_scheme':'muscl_vanleer'}
        s = model(cfg)
        before = moments(s)
        s.run_until(4.)
        after = moments(s)
        np.testing.assert_allclose(after[:2]-before[:2], [4., -2.], atol=.003)
        np.testing.assert_allclose(after[2:]-before[2:], [4., 4.], atol=.2)
        self.assert_budget(s)

    def test_T3_diffusion_operator_against_exact_second_moments(self):
        s = model({'domain':{'nx':90, 'ny':1, 'nz':110, 'dx_m':1., 'dy_m':1., 'dz_m':1.},
             'particles':{'settling':'fixed', 'fixed_speeds_ms':0.},
             'diffusion':{'K_h':.7, 'K_v':.3}, 'boundary':{'top_flux_kgm2s':0.},
             'initial':'gaussian', 'initial_gaussian':{'center_m':[35., .5, 65.],
                'sigma_m':[3., 1., 3.]}})
        before = moments(s); s.run_until(6.); after = moments(s)
        np.testing.assert_allclose(after[:2], before[:2], atol=1e-8)
        np.testing.assert_allclose(after[2:]-before[2:], [8.4, 3.6], atol=1e-7)
        self.assert_budget(s)

    def test_second_order_reduces_upwind_numerical_spreading(self):
        errors = {}; centroids = {}
        for dx, scheme in [(dx, s) for dx in [1., .5] for s in ['upwind1', 'muscl_vanleer']]:
            s = model({'domain':{'nx':int(100/dx), 'ny':1, 'nz':int(100/dx), 'dx_m':dx, 'dy_m':1., 'dz_m':dx},
                'wind':{'mode':'uniform', 'u_ms':1.},
                'particles':{'settling':'fixed', 'fixed_speeds_ms':.5},
                'diffusion':{'K_h':0., 'K_v':0.}, 'boundary':{'top_flux_kgm2s':0.},
                'initial':'gaussian', 'initial_gaussian':{'center_m':[35., .5, 65.],
                    'sigma_m':[4., 1., 4.]}, 'advection_scheme':scheme})
            before = moments(s);s.run_until(6.);after = moments(s)
            np.testing.assert_allclose(after[:2]-before[:2], [6., -3.], atol=.01*dx)
            errors[dx, scheme] = np.abs(after[2:]-before[2:]).sum()
            centroids[dx, scheme] = np.abs(after[:2]-before[:2]-[6., -3.]).max()
            self.assert_budget(s)
        for dx in [1., .5]:
            self.assertLess(errors[dx, 'muscl_vanleer'], errors[dx, 'upwind1']*.2)
        self.assertLess(centroids[.5, 'muscl_vanleer'], centroids[1., 'muscl_vanleer']*.5)
        self.assertLess(errors[.5, 'muscl_vanleer'], errors[1., 'muscl_vanleer']*.5)

    def test_T4_nonuniform_grid_open_faces_two_classes_and_positivity(self):
        for scheme in ['upwind1', 'muscl_vanleer']:
            cfg = validated({'domain':{'nx':8, 'ny':6, 'nz':12, 'dx_m':1., 'dy_m':1.,
                'z_faces_m':[0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18],
                'synthetic_buildings':[{'i_range':[2, 4], 'j_range':[2, 4], 'height_m':4.}]},
                'wind':{'mode':'uniform', 'u_ms':1.7, 'v_ms':-.8},
                'particles':{'diameters_um':[125., 500.]},
                'diffusion':{'K_h':.3, 'K_v':.7},
                'boundary':{'lateral':'auto', 'top_flux_kgm2s':[.7, .4]}, 'advection_scheme':scheme})
            g = make_box(cfg['domain'])
            rng = np.random.default_rng(42)
            initial = rng.random((2,)+g.shape)
            initial[initial < .5] = 0.
            _, w, _ = load_grid_and_wind(cfg)
            w.w[:] = 2.
            s = Solver(g, w, make_particles(cfg['particles']), cfg, initial)
            s.run_until(2.)
            self.assert_budget(s)
            self.assertTrue(np.all(s.concentration[:, ~g.fluid] == 0))
            self.assertGreater(s.budget.cumulative['top_out'][0], 0.)
            self.assertGreater(s.budget.cumulative['top_in'][1], 0.)
            self.assertGreater(s.budget.cumulative['side_in'].sum(), 0.)

    def test_nominal_top_flux_and_upward_top_outflow(self):
        base = {'domain':{'nx':2, 'ny':2, 'nz':4, 'dx_m':2., 'dy_m':2., 'dz_m':1.},
              'particles':{'settling':'fixed', 'fixed_speeds_ms':1.},
              'diffusion':{'K_h':0., 'K_v':0.}}
        s = model(base, vertical_wind=.25)
        s.run_until(.1)
        self.assertAlmostEqual(s.budget.cumulative['top_in'][0], .75*16*.1, places=12)
        self.assert_budget(s)
        base['initial'] = 'top_value'
        s = model(base, vertical_wind=2.)
        s.run_until(.2)
        self.assertEqual(s.budget.cumulative['top_in'][0], 0.)
        self.assertGreater(s.budget.cumulative['top_out'][0], 0.)
        self.assertEqual(s.ground_deposition.sum(), 0.)
        self.assert_budget(s)

    def test_top_diffusion_is_separately_conserved(self):
        s = model({'domain':{'nx':2, 'ny':2, 'nz':5, 'dx_m':1., 'dy_m':1., 'dz_m':1.},
                 'particles':{'settling':'fixed', 'fixed_speeds_ms':0.},
                 'boundary':{'top_flux_kgm2s':0., 'top_diffusion':'dirichlet'},
                 'diffusion':{'K_h':0., 'K_v':.5}}, initial=np.ones((1, 5, 2, 2)))
        s.run_until(.5)
        self.assertGreater(s.budget.cumulative['top_diff_out'][0], 0.)
        self.assert_budget(s)

    def test_T5_synthetic_roof_and_ground(self):
        s = model({'domain':{'nx':6, 'ny':5, 'nz':15, 'dx_m':1., 'dy_m':1., 'dz_m':2.,
                          'synthetic_ground_m':2.,
                          'synthetic_buildings':[{'i_range':[2, 4], 'j_range':[1, 4], 'height_m':8.}]},
                 'diffusion':{'K_h':0., 'K_v':0.}, 'dt_max_s':10.})
        s.run_until(150.)
        _, _, ground, roof = s.rhs(s.concentration)
        footprint = s.grid.footprint
        np.testing.assert_allclose(roof[:, footprint], 1., rtol=2e-5)
        np.testing.assert_allclose(ground[:, ~footprint], 1., rtol=2e-5)
        self.assertEqual(ground[:, footprint].sum(), 0.)
        self.assertEqual(roof[:, ~footprint].sum(), 0.)
        self.assert_budget(s)

    def test_unit_flux_scaling_and_no_zero_speed_division(self):
        runs = []
        for flux in [1., 2.]:
            s = model({'domain':{'nx':3, 'ny':2, 'nz':8, 'dz_m':2.},
                     'boundary':{'top_flux_kgm2s':flux}, 'advection_scheme':'muscl_vanleer'})
            s.run_until(3.);runs.append(s)
        np.testing.assert_allclose(runs[1].concentration, 2*runs[0].concentration, rtol=2e-14)
        with self.assertRaises(ValueError):
            model({'particles':{'settling':'fixed', 'fixed_speeds_ms':0.}})

    def test_too_large_dt_fails(self):
        s = model({})
        with self.assertRaises(ValueError):s.advance(s.stable_dt*1.1)
