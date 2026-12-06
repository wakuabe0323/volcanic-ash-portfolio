"""Read back saved arrays and independently audit their mass and settling rates."""
import csv
import json
from pathlib import Path
import numpy as np
from .io import safe_destination, write_json


def validate_run(directory, steady_settling=False, tolerance=.01):
    directory = safe_destination(directory)
    meta = json.loads((directory/'metadata.json').read_text())
    if meta['status'] != 'complete':raise ValueError('Only completed runs can pass validation')
    with np.load(directory/'grid.npz', allow_pickle=False) as data:
        fluid = data['fluid_mask'];footprint = data['footprint'];dz = np.diff(data['z_faces_m'])
        area = float(data['dx_m']*data['dy_m']);volume = dz[:, None, None]*area
    with (directory/'budget.csv').open() as handle:rows = list(csv.DictReader(handle))
    maximum = max(abs(float(row['relative_error'])) for row in rows)
    if maximum > .001:raise ValueError('CSV budget error exceeds 0.1%')
    checks = [];previous = None;last = None
    for entry in meta['snapshots']:
        with np.load(directory/entry['file'], allow_pickle=False) as data:
            C = data['concentration_kgm3'].astype(float)
            ground = data['deposition_ground_kgm2'].astype(float)
            roof = data['deposition_roof_kgm2'].astype(float)
            t = float(data['time_s'])
        if not all(np.isfinite(a).all() and (a >= 0).all() for a in [C, ground, roof]):
            raise ValueError('Nonfinite or negative saved concentration/deposition')
        if np.any(C[:, ~fluid] != 0):raise ValueError('Nonzero concentration in solids')
        if np.any(ground[:, footprint] != 0) or np.any(roof[:, ~footprint] != 0):
            raise ValueError('Deposition assigned to the wrong surface type')
        if last is not None and (np.any(ground < last[1]) or np.any(roof < last[2])):
            raise ValueError('Cumulative deposition decreases')
        masses = [np.sum(C*volume, axis=(1, 2, 3)), ground.sum(axis=(1, 2))*area, roof.sum(axis=(1, 2))*area]
        for k in range(len(C)):
            match = [row for row in rows if int(row['class_index']) == k and abs(float(row['time_s'])-t) < 1e-8]
            if len(match) != 1:raise ValueError('Snapshot has no unique matching CSV row')
            row = match[0];scale = float(row['initial_mass_kg'])+float(row['top_in_kg'])+float(row['side_in_kg'])
            for name, mass in zip(['air_mass_kg', 'ground_mass_kg', 'roof_mass_kg'], masses):
                error = abs(float(mass[k])-float(row[name]))
                if error > max(1e-12, .001*scale):raise ValueError('Saved array mass differs from CSV: '+name)
        checks.append({'file':entry['file'], 'time_s':t, 'minimum_C':float(C.min()), 'arrays_read':True})
        previous, last = last, (t, ground, roof, C)
    # The loop needs only the two final arrays, not the entire saved time series.
    steady = None
    if steady_settling:
        cfg = meta['configuration']
        if cfg['wind']['mode'] not in ['zero', 'uniform'] or any(cfg['diffusion'].values()):
            raise ValueError('Steady settling audit requires zero/uniform wind and K=0')
        if previous is None:raise ValueError('Steady audit requires two saved times')
        from .particles import make_particles
        speeds = np.array([p.settling_ms for p in make_particles(cfg['particles'])])
        F = np.broadcast_to(np.asarray(cfg['boundary']['top_flux_kgm2s'], float), speeds.shape)
        if np.any(F <= 0):raise ValueError('Steady audit requires positive top flux')
        interval = last[0]-previous[0]
        rate = ((last[1]+last[2])-(previous[1]+previous[2]))/interval
        rate_error = float(np.max(np.abs(rate/F[:, None, None]-1)))
        concentration_error = float(np.max(np.abs(last[3][:, fluid]/(F/speeds)[:, None]-1)))
        steady = {'last_interval_s':interval, 'maximum_deposition_rate_relative_error':rate_error,
                'maximum_fluid_concentration_relative_error':concentration_error, 'tolerance':tolerance}
        if max(rate_error, concentration_error) > tolerance:raise ValueError('Steady settling test has not converged: '+str(steady))
    result = {'passed':True, 'domain_source':meta['configuration']['domain']['source'],
            'steady_settling':steady, 'maximum_csv_relative_mass_error':maximum,
            'snapshots_checked':checks, 'mass_tolerance':.001,
            'scope':'Array integrity, nonnegativity, solid/surface masks, saved mass vs CSV; not physical validation of city flow.'}
    write_json(directory/'validation.json', result)
    return result
