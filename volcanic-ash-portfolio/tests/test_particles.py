import unittest
from ashsim.particles import terminal_velocity, drag_coefficient


class SettlingTests(unittest.TestCase):
    def test_T0_six_sizes(self):
        for size, reference in [(62.5, .265), (125, .794), (250, 1.89), (500, 3.80), (1000, 7.01)]:
            with self.subTest(diameter_um=size):
                p = terminal_velocity(size)
                self.assertLess(abs(p.settling_ms/reference-1), .03)
        p = terminal_velocity(2000)
        self.assertGreater(p.reynolds, 1000)
        self.assertAlmostEqual(p.settling_ms, 11.34719028097825, places=9)
        self.assertEqual(drag_coefficient(p.reynolds), .44)

    def test_T0_stokes_limit(self):
        sn, st = terminal_velocity(62.5), terminal_velocity(62.5, method='stokes')
        self.assertLess(abs(sn.settling_ms/st.settling_ms-1), .20)
        tiny_sn, tiny_st = terminal_velocity(1.), terminal_velocity(1., method='stokes')
        self.assertLess(abs(tiny_sn.settling_ms/tiny_st.settling_ms-1), .002)

    def test_force_balance_and_monotonicity(self):
        speeds = []
        for size in [1, 10, 62.5, 125, 250, 500, 1000, 2000]:
            p = terminal_velocity(size)
            lhs = drag_coefficient(p.reynolds)*p.settling_ms**2
            rhs = 4*9.81*(size*1e-6)*(2600-1.2)/(3*1.2)
            self.assertAlmostEqual(lhs/rhs, 1., places=11)
            speeds.append(p.settling_ms)
        self.assertTrue(all(a < b for a, b in zip(speeds, speeds[1:])))

    def test_fixed_and_invalid_values(self):
        self.assertEqual(terminal_velocity(125, method='fixed', fixed_ms=.5).settling_ms, .5)
        self.assertEqual(terminal_velocity(125, method='fixed', fixed_ms=0.).settling_ms, 0.)
        for size in [0, -1, float('nan')]:
            with self.assertRaises(ValueError):terminal_velocity(size)
        with self.assertRaises(ValueError):terminal_velocity(125, method='invalid')
