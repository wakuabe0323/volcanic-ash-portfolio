"""CLI: inspect/preflight never time-integrate real MSSG data."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
from . import __version__
from .config import PROJECT, load_config, validated, dump_yaml
from .grid import read_buildings, faces_from_centers
from .io import preflight, run, safe_destination, write_json, save_npz
from .particles import make_particles, terminal_velocity
from .wind import GradsField, load_grid_and_wind
from .solver import Solver


def inspect_inputs(cfg):
    root = Path(cfg['wind']['grads_dir'])
    fields = {name:GradsField(root/('atmos_0n_'+name+'.ctl')) for name in ['vl', 'vp', 'vr']}
    ref = fields['vl'];i0, i1 = cfg['domain']['i_range'];j0, j1 = cfg['domain']['j_range']
    if not (0 <= i0 < i1 <= ref.nx and 0 <= j0 < j1 <= ref.ny):raise ValueError('Crop out of bounds')
    ground, roof = read_buildings(cfg['domain']['buildings_file'], ref.nx, ref.ny)
    ground = ground[j0:j1, i0:i1];roof = roof[j0:j1, i0:i1]
    footprint = roof-ground > .5;surface = np.where(footprint, roof, ground)
    indices = np.flatnonzero(ref.z >= 0)
    faces = faces_from_centers(ref.z[indices])
    match = np.flatnonzero(np.isclose(faces, cfg['domain']['z_top_m'], rtol=0, atol=.001))
    if not len(match) or match[0] == 0:raise ValueError('Top must coincide with a reconstructed face')
    indices = indices[:match[0]]
    fluid = ref.z[indices, None, None] >= surface[None, :, :]
    wind_stats = {};arrays = {'fluid_mask':fluid, 'z_m':ref.z[indices],
                         'ground_m':ground, 'roof_m':roof, 'footprint':footprint}
    for name, f in fields.items():
        data, invalid = f.frame(cfg['wind']['time_index'], indices, [j0, j1], [i0, i1])
        good = (~invalid)&fluid
        wind_stats[name] = {'missing_solid_cells':int((invalid&~fluid).sum()),
                          'missing_fluid_cells':int((invalid&fluid).sum()),
                          'fluid_minimum_ms':float(data[good].min()) if good.any() else None,
                          'fluid_maximum_ms':float(data[good].max()) if good.any() else None}
        arrays[name+'_invalid'] = invalid
    kpath = root/'atmos_0n_k_bldg.ctl'
    comparison = {'available':False}
    if kpath.exists():
        kfield = GradsField(kpath)
        raw, invalid = kfield.frame(cfg['wind']['time_index'], [0], [j0, j1], [i0, i1])
        raw, valid = raw[0], ~invalid[0]
        own = (~fluid).sum(axis=0)
        arrays['k_bldg'] = raw
        arrays['ashsim_solid_count'] = own
        comparison = {'available':True, 'raw_range':[float(raw[valid].min()), float(raw[valid].max())] if valid.any() else None,
                    'offsets':[{'offset':offset, 'matching_columns':int(((own+offset == raw)&valid).sum()),
                                'valid_columns':int(valid.sum())} for offset in [-1, 0, 1]],
                    'note':'Counts alone do not establish the MSSG mask/index/ghost convention.'}
    top_blocked = int((~fluid[-1]).sum())
    report = {'fields':{name:f.as_dict() for name, f in fields.items()},
            'time_index':cfg['wind']['time_index'], 'source_time_label_utc':ref.timestamp(cfg['wind']['time_index']),
            'crop_indexing':'zero-based half-open', 'i_range':[i0, i1], 'j_range':[j0, j1],
            'selected_shape_zyx':list(fluid.shape), 'maximum_ground_m':float(ground.max()),
            'maximum_roof_m':float(roof.max()), 'maximum_building_height_m':float((roof-ground).max()),
            'requested_top_m':cfg['domain']['z_top_m'], 'minimum_raw_top_clearance_m':float(cfg['domain']['z_top_m']-surface.max()),
            'blocked_top_columns':top_blocked, 'geometry_top_valid':top_blocked == 0,
            'wind':wind_stats, 'mask_comparison':comparison,
            'wind_location':'No definitive stagger metadata; use the specified cell-center assumption.',
            'source_read_mode':'r; no time integration, no MSSG write'}
    return report, arrays


def benchmark():
    records = []
    for scheme in ['upwind1', 'muscl_vanleer']:
        cfg = validated({'case_name':'benchmark_only', 'domain':{'nx':16, 'ny':16, 'nz':16,
                         'dx_m':5., 'dy_m':5., 'dz_m':5.},
                       'wind':{'mode':'uniform', 'u_ms':4., 'v_ms':1.},
                       'advection_scheme':scheme, 'initial':'top_value'})
        g, w, _ = load_grid_and_wind(cfg);s = Solver(g, w, make_particles(cfg['particles']), cfg)
        for _ in range(3):s.advance(s.stable_dt)
        start = time.perf_counter()
        for _ in range(25):s.advance(s.stable_dt)
        seconds = time.perf_counter()-start
        updates = 25*int(np.prod(g.shape))*(2 if scheme == 'muscl_vanleer' else 1)
        records.append({'scheme':scheme, 'grid_shape_zyx':list(g.shape), 'steps':25,
                        'operator_cell_updates':updates, 'elapsed_s':seconds,
                        'operator_cell_updates_per_second':updates/seconds})
    return {'host':platform.node(), 'python':platform.python_version(), 'numpy':np.__version__,
            'kind':'tiny synthetic benchmark; memory/cache scaling is uncertain', 'results':records}


def calibrate_plan(plan):
    path = PROJECT/'notes'/'benchmark.json'
    if not path.exists():return plan
    bench = json.loads(path.read_text())
    scheme = plan.get('scheme', 'upwind1')
    matches = [r for r in bench['results'] if r['scheme'] == scheme]
    if matches:
        seconds = plan['estimate']['estimated_operator_cell_updates']/matches[0]['operator_cell_updates_per_second']
        plan['estimate']['rough_solve_wall_seconds_range'] = [2*seconds, 12*seconds]
        plan['estimate']['timing_caution'] = 'Synthetic small-grid scaling with 2x to 12x margin; excludes input hashing, output I/O and queue wait.'
    return plan


def sensitivity(cfg, directory):
    directory = safe_destination(directory)
    directory.mkdir(parents=True)
    paths = []
    for diameter in [62.5, 125., 250.]:
        for K in [.1, 1., 10.]:
            for scheme in ['upwind1', 'muscl_vanleer']:
                c = deepcopy(cfg)
                tag = ('d{:g}_k{:g}_'.format(diameter, K)).replace('.', 'p')+scheme
                c['case_name'] = 't7_'+tag
                c['particles']['diameters_um'] = [diameter]
                c['diffusion'] = {'K_h':K, 'K_v':K}
                c['advection_scheme'] = scheme
                c = validated(c)
                p = directory/(tag+'.yaml')
                with p.open('x') as h:h.write(dump_yaml(c))
                paths.append(str(p))
    return {'written_configs':paths, 'count':len(paths), 'jobs_submitted':0}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Offline ash transport; MSSG inputs are read only.')
    parser.add_argument('--version', action='version', version=__version__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['run', 'preflight', 'inspect', 'sensitivity']:
        p = commands.add_parser(name)
        p.add_argument('--config', required=True, type=Path)
        if name in ['inspect', 'preflight']:p.add_argument('--output', type=Path)
        if name == 'sensitivity':p.add_argument('--directory', required=True, type=Path)
    p = commands.add_parser('plot');p.add_argument('--run-dir', required=True, type=Path);p.add_argument('--output-dir', type=Path)
    p.add_argument('--dpi', type=int, default=140, help='PNG resolution in dots per inch (default: 140)')
    p = commands.add_parser('settling');p.add_argument('--diameters', nargs='+', type=float, default=[62.5, 125, 250, 500, 1000, 2000])
    p = commands.add_parser('benchmark');p.add_argument('--output', type=Path)
    p = commands.add_parser('validate');p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--steady-settling', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'settling':result = [terminal_velocity(d).as_dict() for d in args.diameters]
        elif args.command == 'benchmark':
            result = benchmark()
            if args.output:write_json(args.output, result)
        elif args.command == 'validate':
            from .validation import validate_run
            result = validate_run(args.run_dir, args.steady_settling)
        elif args.command == 'plot':
            from .plotting import plot_run
            result = {'figures':plot_run(args.run_dir, args.output_dir, args.dpi)}
        else:
            cfg = load_config(args.config)
            if args.command == 'run':
                path, metadata = run(cfg, args.config)
                result = {'run_dir':str(path), 'status':metadata['status'], 'steps':metadata['steps'],
                        'max_relative_budget_error':metadata['max_relative_budget_error'],
                        'elapsed_seconds':metadata['elapsed_seconds']}
            elif args.command == 'inspect':
                result, arrays = inspect_inputs(cfg)
                if args.output:
                    write_json(args.output, result)
                    save_npz(args.output.with_suffix('.npz'), **arrays)
            elif args.command == 'preflight':
                result = preflight(cfg);result['scheme'] = cfg['advection_scheme'];calibrate_plan(result)
                if args.output:write_json(args.output, result)
            else:result = sensitivity(cfg, args.directory)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, FileExistsError, FileNotFoundError, FloatingPointError) as exc:
        print('ashsim: '+str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
