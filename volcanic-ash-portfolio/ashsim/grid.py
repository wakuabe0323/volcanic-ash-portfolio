"""Orthogonal finite-volume grid and height-map solid masks."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    z_faces: np.ndarray
    dx: float
    dy: float
    ground: np.ndarray
    roof: np.ndarray
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        self.z_faces = np.asarray(self.z_faces, dtype=float)
        self.ground = np.asarray(self.ground, dtype=float)
        self.roof = np.asarray(self.roof, dtype=float)
        if self.dx <= 0 or self.dy <= 0 or len(self.z_faces) < 2 or np.any(np.diff(self.z_faces) <= 0):
            raise ValueError('Grid widths must be positive')
        if self.ground.shape != (len(self.y), len(self.x)) or self.roof.shape != self.ground.shape:
            raise ValueError('Surface arrays must match the horizontal grid')
        if not all(np.all(np.isfinite(a)) for a in [self.x, self.y, self.z_faces, self.ground, self.roof]):
            raise ValueError('Nonfinite grid/geometry values')
        self.dz = np.diff(self.z_faces)
        self.z = .5*(self.z_faces[:-1]+self.z_faces[1:])
        self.footprint = self.roof-self.ground > .5
        self.surface = np.where(self.footprint, self.roof, self.ground)
        self.fluid = self.z[:, None, None] >= self.surface[None, :, :]
        if not np.all(self.fluid[-1]):
            raise ValueError('Top intersects a discretized solid. Raise z_top_m or change the crop; '
                             'maximum input surface={:.6f} m, top={:.6f} m'.format(
                                 self.surface.max(), self.z_faces[-1]))
        self.surface_k = np.argmax(self.fluid, axis=0)
        self.volume = self.dz[:, None, None]*self.dx*self.dy

    @property
    def shape(self):
        return self.fluid.shape

    def mass(self, concentration):
        return np.sum(concentration*self.volume[None, :, :, :], axis=(1, 2, 3))

    def as_dict(self):
        return {'shape_zyx': list(self.shape), 'dx_m': self.dx, 'dy_m': self.dy,
                'z_bottom_m': float(self.z_faces[0]), 'z_top_m': float(self.z_faces[-1]),
                'dz_min_m': float(self.dz.min()), 'dz_max_m': float(self.dz.max()),
                'fluid_cells': int(self.fluid.sum()), 'solid_cells': int((~self.fluid).sum()),
                'roof_columns': int(self.footprint.sum()),
                'maximum_input_surface_m': float(self.surface.max()),
                'minimum_top_clearance_m': float(self.z_faces[-1]-self.surface.max()),
                'provenance': self.provenance}


def make_box(settings):
    for name in ['nx', 'ny', 'nz']:
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(name+' must be a positive integer')
    nx, ny, nz = [settings[k] for k in ['nx', 'ny', 'nz']]
    dx, dy, dz = [float(settings[k]) for k in ['dx_m', 'dy_m', 'dz_m']]
    if min(dx, dy, dz) <= 0:
        raise ValueError('Grid spacings must be positive')
    faces = np.arange(nz+1)*dz if settings['z_faces_m'] is None else np.array(settings['z_faces_m'], float)
    ground = np.full((ny, nx), float(settings['synthetic_ground_m']))
    roof = ground.copy()
    for building in settings['synthetic_buildings']:
        if set(building) != {'i_range', 'j_range', 'height_m'}:
            raise ValueError('Synthetic building needs i_range,j_range,height_m')
        i0, i1 = building['i_range']; j0, j1 = building['j_range']
        if not (0 <= i0 < i1 <= nx and 0 <= j0 < j1 <= ny) or building['height_m'] < 0:
            raise ValueError('Invalid synthetic building extent or height')
        roof[j0:j1, i0:i1] = ground[j0:j1, i0:i1]+building['height_m']
    return Grid((np.arange(nx)+.5)*dx, (np.arange(ny)+.5)*dy, faces, dx, dy, ground, roof,
                {'source': 'synthetic box', 'indexing': 'zero-based, stop-exclusive'})


def read_buildings(path, nx, ny):
    data = np.loadtxt(str(path), usecols=(0, 1, 2, 3), ndmin=2)
    if data.shape != (nx*ny, 4) or not np.all(np.isfinite(data)):
        raise ValueError('Building input has wrong shape or nonfinite values')
    ii, jj = data[:, 0].astype(int)-1, data[:, 1].astype(int)-1
    if (not np.array_equal(ii+1, data[:, 0]) or not np.array_equal(jj+1, data[:, 1]) or
        ii.min() < 0 or jj.min() < 0 or ii.max() >= nx or jj.max() >= ny or
        np.unique(jj*nx+ii).size != nx*ny):
        raise ValueError('Building indices are incomplete, duplicate or out of bounds')
    ground, roof = np.empty((ny, nx)), np.empty((ny, nx))
    ground[jj, ii], roof[jj, ii] = data[:, 2], data[:, 3]
    return ground, roof


def faces_from_centers(centers, bottom=0.):
    """Use center=(lower face+upper face)/2, anchored at the chosen bottom."""
    centers = np.asarray(centers, float)
    faces = np.empty(len(centers)+1)
    faces[0] = bottom
    for k, z in enumerate(centers):
        faces[k+1] = 2*z-faces[k]
    if np.any(np.diff(faces) <= 0):
        raise ValueError('CTL centers cannot form positive cells from the assumed bottom')
    return faces


def make_mssg_grid(settings, ctl):
    nx, ny = ctl.nx, ctl.ny
    ranges = []
    for name, n in [('i_range', nx), ('j_range', ny)]:
        a = settings[name]
        if (not isinstance(a, list) or len(a) != 2 or any(type(v) is not int for v in a)
            or not 0 <= a[0] < a[1] <= n):
            raise ValueError(name+' must be a zero-based [start,stop) interval')
        ranges.append(a)
    (i0, i1), (j0, j1) = ranges
    positive = np.flatnonzero(ctl.z >= 0)
    if not len(positive) or not np.all(np.diff(positive) == 1):
        raise ValueError('Unsupported non-contiguous MSSG vertical levels')
    faces = faces_from_centers(ctl.z[positive], 0.)
    top = float(settings['z_top_m'])
    matches = np.flatnonzero(np.isclose(faces, top, rtol=0, atol=.001))
    if not len(matches) or matches[0] == 0:
        raise ValueError('z_top_m must coincide with a reconstructed MSSG cell face')
    count = int(matches[0])
    ground, roof = read_buildings(settings['buildings_file'], nx, ny)
    provenance = {'source': 'MSSG height map and CTL', 'buildings_file': settings['buildings_file'],
                  'i_range_zero_based_half_open':[i0, i1], 'j_range_zero_based_half_open':[j0, j1],
                  'source_z_indices':positive[:count].tolist(),
                  'dropped_negative_z_levels':int(np.count_nonzero(ctl.z < 0)),
                  'cell_location_assumption':'CTL levels treated as centers; lower face=0 m',
                  'horizontal_spacing':'5m from documented MSSG setup; angular CTL metadata retained',
                  'source_xdef':ctl.xdef, 'source_ydef':ctl.ydef}
    return Grid(np.arange(i0, i1)*5., np.arange(j0, j1)*5., faces[:count+1], 5., 5.,
                ground[j0:j1, i0:i1], roof[j0:j1, i0:i1], provenance)


def face_masks(grid, periodic):
    fluid = grid.fluid
    nz, ny, nx = grid.shape
    mx = np.zeros((nz, ny, nx+1), bool)
    my = np.zeros((nz, ny+1, nx), bool)
    mz = np.zeros((nz+1, ny, nx), bool)
    mx[:, :, 1:-1] = fluid[:, :, :-1]&fluid[:, :, 1:]
    my[:, 1:-1, :] = fluid[:, :-1, :]&fluid[:, 1:, :]
    mz[1:-1] = fluid[:-1]&fluid[1:]
    if periodic:
        mx[:, :, 0] = mx[:, :, -1] = fluid[:, :, 0]&fluid[:, :, -1]
        my[:, 0, :] = my[:, -1, :] = fluid[:, 0, :]&fluid[:, -1, :]
    else:
        mx[:, :, 0], mx[:, :, -1] = fluid[:, :, 0], fluid[:, :, -1]
        my[:, 0, :], my[:, -1, :] = fluid[:, 0, :], fluid[:, -1, :]
    mz[-1] = fluid[-1]
    return mx, my, mz
