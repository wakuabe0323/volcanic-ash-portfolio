"""Read-only GrADS input and frozen face velocities, with explicit assumptions."""
from dataclasses import dataclass, field
import datetime as dt
from pathlib import Path
import re
import numpy as np
from .grid import Grid, make_box, make_mssg_grid, face_masks


class GradsField:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        rows = [line.split() for line in self.path.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith('*')]
        keys = {row[0].upper():row[1:] for row in rows}
        for name in ['XDEF', 'YDEF']:
            if keys[name][1].upper() != 'LINEAR':
                raise ValueError('Only linear horizontal GrADS coordinates are supported')
        self.xdef, self.ydef = keys['XDEF'], keys['YDEF']
        self.nx, self.ny = int(self.xdef[0]), int(self.ydef[0])
        nz = int(keys['ZDEF'][0])
        i = next(i for i, row in enumerate(rows) if row[0].upper() == 'ZDEF')
        if keys['ZDEF'][1].upper() == 'LEVELS':
            z = list(map(float, rows[i][3:]))
            while len(z) < nz:
                i+=1; z.extend(map(float, rows[i]))
            if len(z) != nz:
                raise ValueError('ZDEF has wrong number of levels')
            self.z = np.array(z)
        else:
            start, step = map(float, keys['ZDEF'][2:4])
            self.z = start+step*np.arange(nz)
        if np.any(np.diff(self.z) <= 0):
            raise ValueError('ZDEF must be increasing')
        if int(keys['VARS'][0]) != 1:
            raise ValueError('This reader requires one variable per CTL/GRD')
        vi = next(i for i, row in enumerate(rows) if row[0].upper() == 'VARS')+1
        self.variable = rows[vi][0]
        if max(1, int(rows[vi][1])) != nz:
            raise ValueError('Variable vertical extent differs from ZDEF')
        options = [x.upper() for x in keys.get('OPTIONS', [])]
        if any(x in options for x in ['TEMPLATE', 'SEQUENTIAL', 'YREV', 'ZREV']):
            raise ValueError('Unsupported GrADS option: '+str(options))
        if 'BIG_ENDIAN' in options:self.dtype = np.dtype('>f4')
        elif 'LITTLE_ENDIAN' in options:self.dtype = np.dtype('<f4')
        else:raise ValueError('Explicit BIG_ENDIAN or LITTLE_ENDIAN is required')
        self.undef = float(keys['UNDEF'][0])
        dataset = keys['DSET'][0]
        self.data_path = (self.path.parent/dataset[1:] if dataset.startswith('^') else Path(dataset)).resolve(strict=True)
        self.nt = int(keys['TDEF'][0])
        self.tdef = keys['TDEF']
        self.shape = (self.nt, nz, self.ny, self.nx)
        if self.data_path.stat().st_size != int(np.prod(self.shape))*4:
            raise ValueError('GRD size does not match CTL: '+str(self.data_path))
        self.values = np.memmap(str(self.data_path), dtype=self.dtype, mode='r', shape=self.shape)

    def frame(self, time_index, z_indices, j_range, i_range):
        if not 0 <= time_index < self.nt:
            raise ValueError('time_index out of range')
        j0, j1 = j_range; i0, i1 = i_range
        # Crop horizontally before indexing z, so no full 3-D frame is copied.
        data = np.array(self.values[time_index, :, j0:j1, i0:i1][z_indices], dtype=float)
        invalid = (~np.isfinite(data)) | (data == np.float32(self.undef)) | (np.abs(data) > 1e30)
        return data, invalid

    def timestamp(self, time_index):
        text = self.tdef[2].upper()
        match = re.fullmatch(r'(\d{1,2})(?::(\d{2}))?Z(\d{2})([A-Z]{3})(\d{4})', text)
        if not match:raise ValueError('Unsupported TDEF time: '+text)
        h, m, d, month, y = match.groups()
        months = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']
        start = dt.datetime(int(y), months.index(month)+1, int(d), int(h), int(m or 0), tzinfo=dt.timezone.utc)
        amount, unit = re.fullmatch(r'(\d+)(mn|hr|dy)', self.tdef[3].lower()).groups()
        seconds = int(amount)*{'mn':60, 'hr':3600, 'dy':86400}[unit]
        return (start+dt.timedelta(seconds=seconds*time_index)).isoformat()

    def as_dict(self):
        return {'ctl_path':str(self.path), 'grd_path':str(self.data_path), 'variable':self.variable,
                'shape_tzyx':list(self.shape), 'dtype':self.dtype.str, 'undef':self.undef,
                'xdef':self.xdef, 'ydef':self.ydef, 'z_first':float(self.z[0]),
                'z_last':float(self.z[-1]), 'tdef':self.tdef, 'read_mode':'r'}


@dataclass
class Wind:
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    metadata: dict = field(default_factory=dict)

    def faces(self, periodic=False):
        nz, ny, nx = self.u.shape
        x = np.empty((nz, ny, nx+1)); y = np.empty((nz, ny+1, nx)); z = np.empty((nz+1, ny, nx))
        x[:, :, 1:-1] = .5*(self.u[:, :, :-1]+self.u[:, :, 1:])
        y[:, 1:-1, :] = .5*(self.v[:, :-1, :]+self.v[:, 1:, :])
        z[1:-1] = .5*(self.w[:-1]+self.w[1:])
        if periodic:
            x[:, :, 0] = x[:, :, -1] = .5*(self.u[:, :, 0]+self.u[:, :, -1])
            y[:, 0, :] = y[:, -1, :] = .5*(self.v[:, 0, :]+self.v[:, -1, :])
        else:
            x[:, :, 0], x[:, :, -1] = self.u[:, :, 0], self.u[:, :, -1]
            y[:, 0, :], y[:, -1, :] = self.v[:, 0, :], self.v[:, -1, :]
        z[0], z[-1] = self.w[0], self.w[-1]
        return x, y, z

    def divergence(self, grid, periodic=False):
        velocities = self.faces(periodic)
        masks = face_masks(grid, periodic)
        x, y, z = [np.where(mask, vel, 0.) for vel, mask in zip(velocities, masks)]
        result = np.diff(x, axis=2)/grid.dx+np.diff(y, axis=1)/grid.dy+np.diff(z, axis=0)/grid.dz[:, None, None]
        return np.where(grid.fluid, result, 0.)


class SeriesWind:
    """Reserved interface; no silent fallback to a frozen frame."""
    def at_time(self, time_s):
        raise NotImplementedError('mssg_series is reserved for a future version')


def load_grid_and_wind(cfg):
    mode = cfg['wind']['mode']
    if mode == 'mssg_series':
        raise NotImplementedError('mssg_series is not implemented in v0.1')
    fields = {}
    if cfg['domain']['source'] == 'mssg':
        root = Path(cfg['wind']['grads_dir'])
        fields = {v:GradsField(root/('atmos_0n_'+v+'.ctl')) for v in ['vl', 'vp', 'vr']}
        ref = fields['vl']
        if any(f.shape != ref.shape or not np.array_equal(f.z, ref.z) or f.xdef != ref.xdef or
               f.ydef != ref.ydef or f.tdef != ref.tdef for f in fields.values()):
            raise ValueError('MSSG wind coordinates/shapes/times disagree')
        grid = make_mssg_grid(cfg['domain'], ref)
    else:
        grid = make_box(cfg['domain'])
    info = {'mode':mode, 'time_dependence':'constant', 'cell_location':'assumed cell centers',
          'face_interpolation':'arithmetic mean; nonperiodic outer faces use one-sided extension',
          'divergence_projection':False}
    if mode in ['zero', 'uniform']:
        u = cfg['wind']['u_ms'] if mode == 'uniform' else 0.
        v = cfg['wind']['v_ms'] if mode == 'uniform' else 0.
        components = [np.full(grid.shape, value, dtype=float) for value in [u, v, 0.]]
    else:
        components = []; invalid_counts = {}
        for name in ['vl', 'vp', 'vr']:
            data, invalid = fields[name].frame(cfg['wind']['time_index'], grid.provenance['source_z_indices'],
                                          cfg['domain']['j_range'], cfg['domain']['i_range'])
            missing_fluid = invalid&grid.fluid
            invalid_counts[name] = {'solid':int((invalid&~grid.fluid).sum()),
                                  'fluid':int(missing_fluid.sum())}
            if missing_fluid.any() and cfg['wind']['invalid_fluid'] == 'error':
                raise ValueError(name+' has '+str(missing_fluid.sum())+' missing fluid values; inspect the mask')
            data[invalid] = 0.
            components.append(data)
        info.update({'time_index':cfg['wind']['time_index'],
                     'source_time_label_utc':fields['vl'].timestamp(cfg['wind']['time_index']),
                     'source_averaging':'one-minute mean vector frozen in time, not an instantaneous LES field',
                     'invalid_values':invalid_counts, 'fields':{k:v.as_dict() for k, v in fields.items()}})
    for a in components:
        a[~grid.fluid] = 0.
        if not np.all(np.isfinite(a)):raise ValueError('Nonfinite wind')
    return grid, Wind(*components, info), fields


def compare_building_layers(grid, cfg):
    if cfg['domain']['source'] != 'mssg':return {'available':False, 'reason':'synthetic geometry'}
    path = Path(cfg['wind']['grads_dir'])/'atmos_0n_k_bldg.ctl'
    if not path.exists():return {'available':False, 'reason':'k_bldg CTL absent'}
    ctl = GradsField(path)
    data, invalid = ctl.frame(cfg['wind']['time_index'], [0], cfg['domain']['j_range'], cfg['domain']['i_range'])
    raw = data[0]; valid = ~invalid[0]
    own = (~grid.fluid).sum(axis=0)
    comparisons = []
    for offset in [-1, 0, 1]:
        match = (own+offset == raw)&valid
        comparisons.append({'offset_added_to_ashsim_solid_count':offset,
                            'matching_columns':int(match.sum()), 'valid_columns':int(valid.sum()),
                            'matching_fraction':float(match.sum()/max(1, valid.sum()))})
    return {'available':True, 'source':str(path), 'raw_range':[float(raw[valid].min()), float(raw[valid].max())] if valid.any() else None,
            'comparisons':comparisons,
            'interpretation':'k_bldg is a 2-D layer-count output. Index/ghost convention is unverified; '
                             'offset comparisons do not prove cell-by-cell identity with MSSG.',
            'source_metadata':ctl.as_dict()}
