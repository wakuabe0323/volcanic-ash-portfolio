from pathlib import Path
import tempfile
import unittest
import numpy as np
from ashsim.grid import Grid, make_box, faces_from_centers
from ashsim.wind import GradsField, Wind, load_grid_and_wind, compare_building_layers
from ashsim.config import validated


def write_fixture(root, name='vl', nt=2, nx=5, ny=4, z=None, values=None):
    z = np.array([-2.5, 2.5, 7.5, 12.5, 17.5] if z is None else z)
    values = np.arange(nt*len(z)*ny*nx, dtype=float).reshape(nt, len(z), ny, nx) if values is None else values
    data = root/(name+'.grd')
    np.asarray(values, dtype='>f4').tofile(str(data))
    ctl = root/('atmos_0n_'+name+'.ctl')
    ctl.write_text('DSET ^'+data.name+'\nUNDEF -9.99E+33\nOPTIONS BIG_ENDIAN\n'
       'XDEF '+str(nx)+' LINEAR 139.0 .001\nYDEF '+str(ny)+' LINEAR 35.0 .001\n'
       'ZDEF '+str(len(z))+' LEVELS '+' '.join(map(str, z))+'\n'
       'TDEF '+str(nt)+' LINEAR 04:01Z08JUL2021 1mn\nVARS 1\n'+name+' '+str(len(z))+' 0 wind m/s\nENDVARS\n')
    return ctl, np.asarray(values)


class GridWindTests(unittest.TestCase):
    def test_big_endian_shapes_crop_and_times(self):
        with tempfile.TemporaryDirectory(prefix='ashsim-test-') as tmp:
            path, data = write_fixture(Path(tmp))
            field = GradsField(path)
            subset, invalid = field.frame(1, [1, 2, 3], [1, 4], [2, 5])
            np.testing.assert_array_equal(subset, data[1, 1:4, 1:4, 2:5])
            self.assertFalse(invalid.any())
            self.assertEqual(field.timestamp(1), '2021-07-08T04:02:00+00:00')
            self.assertEqual(field.values.mode, 'r')
            with self.assertRaises(ValueError):field.values[0, 0, 0, 0] = 1.
            path.with_name('vl.grd').write_bytes(b'bad')
            with self.assertRaises(ValueError):GradsField(path)

    def test_mssg_fixture_geometry_mask_and_undefined_handling(self):
        with tempfile.TemporaryDirectory(prefix='ashsim-test-') as tmp:
            root = Path(tmp); buildings = root/'buildings.txt'
            rows = []
            for j in range(4):
                for i in range(5):rows.append([i+1, j+1, 0., 10. if i == 2 and j == 2 else 0.])
            np.savetxt(str(buildings), rows)
            for name in ['vl', 'vp', 'vr']:
                data = np.ones((2, 5, 4, 5))
                data[:, :3, 2, 2] = -9.99e33
                write_fixture(root, name, values=data)
            counts = np.zeros((2, 1, 4, 5));counts[:, :, 2, 2] = 3.
            write_fixture(root, 'k_bldg', z=[1.], values=counts)
            cfg = validated({'domain':{'source':'mssg', 'i_range':[1, 4], 'j_range':[1, 4],
                         'z_top_m':20., 'buildings_file':str(buildings)},
                         'wind':{'mode':'mssg_frozen', 'grads_dir':str(root), 'time_index':1},
                         'boundary':{'lateral':'auto'}})
            grid, wind, fields = load_grid_and_wind(cfg)
            self.assertEqual(grid.shape, (4, 3, 3))
            np.testing.assert_array_equal(grid.z_faces, [0, 5, 10, 15, 20])
            self.assertEqual(grid.provenance['dropped_negative_z_levels'], 1)
            self.assertTrue(np.all(wind.u[~grid.fluid] == 0))
            self.assertTrue(np.all(wind.u[grid.fluid] == 1))
            comparison = compare_building_layers(grid, cfg)
            self.assertTrue(comparison['available'])
            cfg['domain']['z_top_m'] = 10.
            with self.assertRaises(ValueError):load_grid_and_wind(cfg)

    def test_nonuniform_faces_and_domain_rejection(self):
        z = np.array([2.5, 7.5, 13., 20.])
        faces = faces_from_centers(z)
        np.testing.assert_allclose((faces[:-1]+faces[1:])/2, z)
        with self.assertRaises(ValueError):faces_from_centers([2.5, 3.])
        with self.assertRaises(ValueError):make_box(validated({'domain':{'nx':0}})['domain'])

    def test_face_averages_divergence_and_periodicity(self):
        g = make_box(validated({'domain':{'nx':4, 'ny':3, 'nz':5, 'dx_m':1., 'dy_m':1., 'dz_m':1.}})['domain'])
        u = np.broadcast_to(g.x[None, None, :], g.shape).copy()
        w = Wind(u, np.zeros_like(u), np.zeros_like(u))
        faces = w.faces(False)
        np.testing.assert_allclose(faces[0][0, 0, 1:-1], [1., 2., 3.])
        np.testing.assert_allclose(w.divergence(g, False)[:, :, 1:-1], 1.)
        periodic = w.faces(True)[0]
        np.testing.assert_array_equal(periodic[:, :, 0], periodic[:, :, -1])
