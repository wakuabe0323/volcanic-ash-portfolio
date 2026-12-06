"""New outputs only under the ashsim project; read-only source fingerprints."""
import csv
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
from . import __version__
from .config import PROJECT, output_path
from .particles import make_particles
from .solver import Solver
from .wind import load_grid_and_wind, compare_building_layers


def safe_destination(path):
    path = Path(path).resolve()
    if PROJECT not in path.parents:
        raise ValueError('Writes are restricted to the new ashsim project: '+str(path))
    return path


def write_json(path, obj):
    path = safe_destination(path)
    with path.open('x') as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def update_json(path, obj):
    """Only update a metadata file in a run this invocation already owns."""
    path = safe_destination(path)
    if path.name != 'metadata.json' or PROJECT/'runs' not in path.parents:
        raise ValueError('Metadata updates must target an owned run directory')
    with path.open('w') as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def save_npz(path, compressed=False, **arrays):
    path = safe_destination(path)
    with path.open('xb') as handle:
        (np.savez_compressed if compressed else np.savez)(handle, **arrays)


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024), b''):h.update(block)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Input changed while hashing: '+str(path))
    return {'path':str(path), 'bytes':before.st_size, 'mtime_ns':before.st_mtime_ns, 'sha256':h.hexdigest()}


def code_provenance():
    def git(*args):
        env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
        try:
            p = subprocess.run(['git', '-C', str(PROJECT), *args], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        except OSError:
            return None
        return p.stdout.strip() if p.returncode == 0 else None
    sources = [fingerprint(path) for path in sorted((PROJECT/'ashsim').glob('*.py'))]
    status = git('status', '--porcelain', '--untracked-files=normal')
    return {'git_commit':git('rev-parse', 'HEAD'), 'working_tree_dirty':bool(status) if status is not None else None,
            'git_status':status, 'python_source_files':sources}


def output_times(duration, interval):
    values = [0.]
    count = int(np.floor(duration/interval+1e-12))
    values.extend(float(i*interval) for i in range(1, count+1))
    if duration > values[-1]+1e-10:values.append(float(duration))
    return values


def estimate(cfg, grid, solver):
    cells = int(np.prod(grid.shape)); horizontal = len(grid.x)*len(grid.y); classes = len(solver.particles)
    snapshots = len(output_times(cfg['duration_s'], cfg['output_interval_s']))
    item = np.dtype(cfg['output']['dtype']).itemsize
    payload = snapshots*classes*item*(cells+4*horizontal)
    fixed = 9*cells+16*horizontal+8*(sum(grid.shape)+1)
    steps = int(np.ceil(cfg['duration_s']/solver.stable_dt))+snapshots
    budget_bytes = steps*classes*650
    disk = int((payload+fixed+budget_bytes)*1.2+1024*1024)
    memory = int(8*cells*(35*classes+10)+64*1024**2)
    return {'cell_count_including_solids':cells, 'particle_classes':classes, 'snapshots_including_initial':snapshots,
            'stable_dt_s':solver.stable_dt, 'estimated_steps_upper_with_output_alignment':steps,
            'estimated_operator_cell_updates':steps*cells*classes*(2 if solver.second_order else 1),
            'uncompressed_snapshot_payload_bytes':int(payload),
            'estimated_disk_upper_bytes':disk, 'estimated_disk_upper_gib':disk/2**30,
            'estimated_memory_upper_bytes':memory, 'estimated_memory_upper_gib':memory/2**30,
            'settling_only_top_to_bottom_time_s':[float(grid.z_faces[-1]/w) if w > 0 else None for w in solver.ws],
            'note':'Conservative estimates, not a memory profiler or guaranteed wall time. '
                   'Compression is not assumed. No real-data time integration was run by preflight.'}


def prepare(cfg):
    particles = make_particles(cfg['particles'])
    grid, wind, fields = load_grid_and_wind(cfg)
    solver = Solver(grid, wind, particles, cfg)
    plan = estimate(cfg, grid, solver)
    if plan['estimated_disk_upper_gib'] > cfg['output']['max_output_gib']:
        raise ValueError('Estimated output exceeds output.max_output_gib')
    divergence = wind.divergence(grid, cfg['boundary']['lateral'] == 'periodic')
    values = divergence[grid.fluid]
    counts, edges = np.histogram(values, bins=12)
    stats = {'minimum_s1':float(values.min()), 'maximum_s1':float(values.max()),
           'maximum_absolute_s1':float(np.abs(values).max()), 'rms_s1':float(np.sqrt(np.mean(values**2))),
           'histogram_counts':counts.tolist(), 'histogram_edges_s1':edges.tolist(),
           'projection_applied':False, 'field_saved_as':'wind_diagnostics.npz:divergence_s1'}
    mask = compare_building_layers(grid, cfg)
    return grid, wind, fields, solver, plan, divergence, stats, mask


def preflight(cfg):
    grid, wind, fields, solver, plan, divergence, stats, mask = prepare(cfg)
    return {'ready_for_explicit_run':True, 'case_name':cfg['case_name'], 'grid':grid.as_dict(),
            'wind':wind.metadata, 'particles':[p.as_dict() for p in solver.particles],
            'C_top_kgm3':solver.ctop.tolist(), 'nominal_top_flux_kgm2s':solver.flux.tolist(),
            'estimate':plan, 'wind_divergence':stats, 'mask_comparison':mask,
            'batch_required':cfg['domain']['source'] == 'mssg' or plan['estimated_operator_cell_updates'] > 20000000,
            'upper_boundary':cfg['boundary'],
            'physical_decisions_not_provided':{'particle_weights':None, 'actual_ashfall_flux':None,
                                              'deposited_bulk_density_kgm3':None}}


def run(cfg, config_path=None):
    # Refuse an existing run before inspecting large input files.
    root = PROJECT/'runs'
    target = output_path(cfg['case_name'])
    if target.exists():raise FileExistsError('Case already exists; choose a new case_name: '+str(target))
    grid, wind, fields, solver, plan, divergence, stats, mask = prepare(cfg)
    batch = bool(os.environ.get('PBS_JOBID'))
    if not batch and (cfg['domain']['source'] == 'mssg' or plan['estimated_operator_cell_updates'] > 20000000):
        raise RuntimeError('Real-data or large calculations must run in an approved CPU batch job; use preflight first')
    root.mkdir(exist_ok=True)
    target.mkdir()  # No exist_ok and no overwrite.
    log = logging.getLogger('ashsim.'+cfg['case_name']);log.setLevel(logging.INFO);log.propagate = False
    handler = logging.FileHandler(target/'run.log', mode='x')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    log.addHandler(handler)
    metadata = {'status':'preparing', 'version':__version__, 'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
              'configuration':cfg, 'grid':grid.as_dict(), 'wind':wind.metadata, 'mask_comparison':mask,
              'particles':[p.as_dict() for p in solver.particles], 'estimate':plan,
              'divergence':stats, 'code':code_provenance(),
              'environment':{'python':platform.python_version(), 'numpy':np.__version__, 'host':platform.node(),
                             'pbs_job_id':os.environ.get('PBS_JOBID'), 'threads':{k:os.environ.get(k) for k in
                                      ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']}},
              'assumptions':{'spherical_particles':True, 'particle_inertia':'neglected',
                   'two_way_coupling':False, 'resuspension':False, 'wall_attachment':False,
                   'wet_deposition':False, 'aggregation':False, 'diffusion':'constant Kh and Kv',
                   'bottom_diffusion':'zero', 'lateral_diffusion':'zero',
                   'particle_weights':None, 'actual_ashfall_flux':None, 'deposited_bulk_density_kgm3':None},
              'normalization':'D/(nominal per-class F_top * elapsed_time), not concentration ratio',
              'units':{'concentration':'kg/m^3', 'deposition':'kg/m^2', 'budget':'kg', 'velocity':'m/s'}}
    write_json(target/'metadata.json', metadata)
    started = time.perf_counter()
    try:
        if config_path is not None:
            with (target/'input_config.yaml').open('x') as handle:
                handle.write(Path(config_path).read_text())
        write_json(target/'resolved_config.json', cfg)
        paths = []
        if config_path is not None:paths.append(Path(config_path))
        for f in fields.values():paths.extend([f.path, f.data_path])
        if cfg['domain']['source'] == 'mssg':
            paths.append(Path(cfg['domain']['buildings_file']))
            if mask['available']:
                m = mask['source_metadata'];paths.extend([Path(m['ctl_path']), Path(m['grd_path'])])
        metadata['input_files'] = [fingerprint(p) for p in sorted(set(paths))]
        save_npz(target/'grid.npz', x_m=grid.x, y_m=grid.y, z_m=grid.z, z_faces_m=grid.z_faces,
                 fluid_mask=grid.fluid, ground_m=grid.ground, roof_m=grid.roof,
                 footprint=grid.footprint, surface_k=grid.surface_k, dx_m=grid.dx, dy_m=grid.dy)
        save_npz(target/'wind_diagnostics.npz', divergence_s1=divergence)
        log.info('GRID %s', json.dumps(grid.as_dict()))
        log.info('WIND %s', json.dumps(wind.metadata))
        log.info('DIVERGENCE %s', json.dumps(stats))
        log.info('MASK COMPARISON %s', json.dumps(mask))
        log.info('ESTIMATE %s', json.dumps(plan))
        for p in solver.particles:
            if p.diameter_um >= 250:log.warning('INERTIA NEGLECTED: diameter=%g um; large-particle results are provisional', p.diameter_um)
        if cfg['wind']['mode'] == 'mssg_frozen':
            log.warning('A single one-minute mean wind vector is frozen; sub-minute turbulence is not resolved')
        log.info('Nominal F_top=%s; C_top=%s. Actual input uses w-ws and may differ.', solver.flux, solver.ctop)
        metadata['status'] = 'running';update_json(target/'metadata.json', metadata)
        times = output_times(cfg['duration_s'], cfg['output_interval_s'])
        snapshots = []
        dtype = np.dtype(cfg['output']['dtype'])
        def snapshot(index):
            normalizer = solver.flux*solver.time
            valid = normalizer > 0
            normalized_ground = np.zeros_like(solver.ground_deposition)
            normalized_roof = np.zeros_like(solver.roof_deposition)
            np.divide(solver.ground_deposition, normalizer[:, None, None], out=normalized_ground, where=valid[:, None, None])
            np.divide(solver.roof_deposition, normalizer[:, None, None], out=normalized_roof, where=valid[:, None, None])
            name = 'snapshot_{:06d}.npz'.format(index)
            save_npz(target/name, compressed=cfg['output']['compressed'], time_s=np.float64(solver.time),
                concentration_kgm3=solver.concentration.astype(dtype),
                deposition_ground_kgm2=solver.ground_deposition.astype(dtype),
                deposition_roof_kgm2=solver.roof_deposition.astype(dtype),
                normalized_ground=normalized_ground.astype(dtype), normalized_roof=normalized_roof.astype(dtype),
                normalization_valid=valid, diameters_um=np.array([p.diameter_um for p in solver.particles]))
            snapshots.append({'file':name, 'time_s':solver.time})
        with (target/'budget.csv').open('x', newline='') as handle:
            rows = solver.budget_rows()
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
            snapshot(0)
            for index, end in enumerate(times[1:], 1):
                while solver.time < end-1e-11:
                    if time.perf_counter()-started > cfg['max_runtime_s']:raise RuntimeError('max_runtime_s exceeded')
                    if solver.steps >= cfg['max_steps']:raise RuntimeError('max_steps exceeded')
                    writer.writerows(solver.advance(min(solver.stable_dt, end-solver.time)))
                    if solver.budget.max_relative_error > .001:raise FloatingPointError('Mass budget error exceeds 0.1%')
                snapshot(index);handle.flush()
                log.info('OUTPUT t=%.8g steps=%d min_C=%.8g max_budget_error=%.4g',
                         solver.time, solver.steps, solver.concentration.min(), solver.budget.max_relative_error)
        dts = np.asarray(solver.dt_history)
        metadata.update({'status':'complete', 'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
                         'elapsed_seconds':time.perf_counter()-started, 'steps':solver.steps,
                         'dt_s':{'minimum':float(dts.min()) if dts.size else None,
                                 'mean':float(dts.mean()) if dts.size else None,
                                 'maximum':float(dts.max()) if dts.size else None},
                         'max_relative_budget_error':solver.budget.max_relative_error, 'snapshots':snapshots,
                         'final_budget':solver.budget_rows()})
        update_json(target/'metadata.json', metadata)
        log.info('COMPLETE dt=%s elapsed_s=%.6g budget_error=%.6g', metadata['dt_s'], metadata['elapsed_seconds'], metadata['max_relative_budget_error'])
        if cfg['output']['plots']:
            try:
                from .plotting import plot_run
                metadata['figures'] = plot_run(target)
                metadata['postprocessing_status'] = 'complete'
            except Exception as exc:
                metadata['postprocessing_status'] = 'failed'
                metadata['postprocessing_error'] = repr(exc)
                log.exception('Simulation complete, figure creation failed')
                update_json(target/'metadata.json', metadata)
                raise
            update_json(target/'metadata.json', metadata)
        return target, metadata
    except Exception as exc:
        if metadata['status'] != 'complete':metadata['status'] = 'failed'
        metadata['error'] = repr(exc);update_json(target/'metadata.json', metadata)
        log.exception('Run stopped; partial outputs retained for diagnosis')
        raise
    finally:
        log.removeHandler(handler);handler.close()
