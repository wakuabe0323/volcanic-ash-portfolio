"""Scientific figures from saved ash outputs; never read/write through MSSG."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from .config import PROJECT
from .io import safe_destination


def plot_run(run_dir, output_dir=None, dpi=140):
    if type(dpi) is not int or dpi <= 0:raise ValueError('PNG dpi must be a positive integer')
    root = safe_destination(run_dir)
    metadata = json.loads((root/'metadata.json').read_text())
    if metadata['status'] != 'complete':raise ValueError('Plotting requires a complete run')
    output = safe_destination(output_dir or root/'figures')
    output.mkdir(parents=True, exist_ok=True)
    cache = PROJECT/'runs'/'_matplotlib_cache';cache.mkdir(exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g = np.load(root/'grid.npz', allow_pickle=False)
    final = np.load(root/metadata['snapshots'][-1]['file'], allow_pickle=False)
    x, y, z = g['x_m'], g['y_m'], g['z_m']
    dx, dy = float(g['dx_m']), float(g['dy_m'])
    xf = np.r_[x-.5*dx, x[-1]+.5*dx];yf = np.r_[y-.5*dy, y[-1]+.5*dy]
    j = (len(y)-1)//2
    files = []
    def save(fig, name):
        path = safe_destination(output/name)
        try:
            with path.open('xb') as stream:fig.savefig(stream, format='png', dpi=dpi, bbox_inches='tight')
        finally:plt.close(fig)
        files.append(str(path))
    for k, diameter in enumerate(final['diameters_um']):
        suffix = '' if len(final['diameters_um']) == 1 else '_d{:g}um'.format(diameter).replace('.', 'p')
        normalized = bool(final['normalization_valid'][k])
        ground = final['normalized_ground'][k] if normalized else final['deposition_ground_kgm2'][k]
        roof = final['normalized_roof'][k] if normalized else final['deposition_roof_kgm2'][k]
        label = 'D / (nominal F_top * elapsed time)' if normalized else 'Deposited mass (kg/m2)'
        vmax = max(float(np.max(ground)), float(np.max(roof)), 1e-15)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        image = None
        for ax, values, mask, title in [(axes[0], ground, g['footprint'], 'Ground deposition'),
                                    (axes[1], roof, ~g['footprint'], 'Roof deposition')]:
            image = ax.pcolormesh(xf, yf, np.ma.masked_where(mask, values), shading='flat', vmin=0, vmax=vmax, cmap='viridis')
            ax.set(title=title, xlabel='x (m)', ylabel='y (m)', aspect='equal')
        fig.colorbar(image, ax=axes, label=label)
        fig.suptitle('{} | d={:g} um | ash time={:g} s | inertia neglected'.format(
                     metadata['configuration']['case_name'], diameter, float(final['time_s'])))
        save(fig, 'deposition_map'+suffix+'.png')
        concentration = np.ma.masked_where(~g['fluid_mask'][:, j, :], final['concentration_kgm3'][k, :, j, :])
        fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
        image = ax.pcolormesh(xf, g['z_faces_m'], concentration, shading='flat', cmap='magma')
        surface = np.where(g['footprint'][j], g['roof_m'][j], g['ground_m'][j])
        ax.fill_between(x, 0, surface, step='mid', color='0.5')
        ax.set(xlabel='x (m)', ylabel='model z (m)',
               title='Concentration | d={:g} um | local j={} | ash time={:g} s'.format(diameter, j, float(final['time_s'])))
        fig.colorbar(image, ax=ax, label='Ash concentration (kg/m3)')
        save(fig, 'concentration_section'+suffix+'.png')
    with (root/'budget.csv').open() as handle:rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for k, particle in enumerate(metadata['particles']):
        selected = [r for r in rows if int(r['class_index']) == k]
        t = np.array([float(r['time_s']) for r in selected])
        air = np.array([float(r['air_mass_kg']) for r in selected])
        deposit = np.array([float(r['ground_mass_kg'])+float(r['roof_mass_kg']) for r in selected])
        remaining = np.array([float(r['initial_mass_kg'])+float(r['top_in_kg'])+float(r['side_in_kg'])-
                           float(r['top_out_kg'])-float(r['side_out_kg']) for r in selected])
        label = '{:g} um'.format(particle['diameter_um'])
        axes[0].plot(t, air, label=label+' airborne')
        axes[0].plot(t, deposit, label=label+' deposited')
        axes[0].plot(t, remaining, '--', label=label+' initial + in - out')
        axes[1].plot(t, [100*float(r['relative_error']) for r in selected], label=label)
    axes[0].set(ylabel='Mass (kg)', title='Per-class mass budget; particle weights are unspecified')
    axes[1].set(xlabel='Ash simulation time (s)', ylabel='Budget error (%)')
    for ax in axes:ax.legend(fontsize=8, ncol=2);ax.grid(alpha=.25)
    save(fig, 'mass_budget.png')
    return files
