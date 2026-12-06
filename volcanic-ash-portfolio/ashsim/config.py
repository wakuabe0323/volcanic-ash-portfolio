"""Strict config validation and a deliberately small, dependency-free YAML subset."""
import ast
import json
from copy import deepcopy
from pathlib import Path
import math
import re

PROJECT = Path(__file__).resolve().parents[1]
MSSG = PROJECT.parent
DEFAULT_GRADS = str(PROJECT / 'data/mssg/grads')
DEFAULT_BUILDINGS = str(PROJECT / 'data/buildings/EleTopoZ_.txt')

DEFAULTS = {
    'case_name': 'test_case', 'duration_s': 300., 'output_interval_s': 10.,
    'cfl': .5, 'dt_max_s': 1., 'max_steps': 1000000, 'max_runtime_s': 1800.,
    'domain': {'source': 'box', 'nx': 4, 'ny': 4, 'nz': 60,
               'dx_m': 5., 'dy_m': 5., 'dz_m': 5., 'z_faces_m': None,
               'i_range': [117, 217], 'j_range': [62, 162], 'z_top_m': 300.,
               'buildings_file': DEFAULT_BUILDINGS,
               'synthetic_buildings': [], 'synthetic_ground_m': 0.},
    'wind': {'mode': 'zero', 'u_ms': 0., 'v_ms': 0., 'time_index': 4,
             'grads_dir': DEFAULT_GRADS, 'invalid_fluid': 'error'},
    'particles': {'diameters_um': [125.], 'density_kgm3': 2600.,
                  'air_density_kgm3': 1.2, 'viscosity_pas': 1.8e-5,
                  'gravity_ms2': 9.81, 'settling': 'schiller_naumann',
                  'fixed_speeds_ms': None},
    'diffusion': {'K_h': 1., 'K_v': 1.},
    'boundary': {'top_flux_kgm2s': 1., 'lateral': 'periodic',
                 'top_diffusion': 'zero'},
    'initial': 'zero',
    'initial_gaussian': {'center_m': [10., 10., 150.], 'sigma_m': [5., 5., 10.],
                         'amplitude_kgm3': 1.},
    'advection_scheme': 'upwind1',
    'output': {'dtype': 'float32', 'compressed': False, 'plots': True,
               'max_output_gib': 2.},
}


def _without_comment(line):
    quote = None
    escaped = False
    for i, char in enumerate(line):
        if escaped:
            escaped = False
        elif char == '\\' and quote == '"':
            escaped = True
        elif quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == '#':
            return line[:i]
    if quote:
        raise ValueError('Unterminated quoted YAML scalar')
    return line


def _scalar(text):
    low = text.lower()
    if low in ['null', '~']:
        return None
    if low in ['true', 'false']:
        return low == 'true'
    if text.startswith(('"', "'", '[', '{')):
        try:
            try:return json.loads(text)
            except json.JSONDecodeError:return ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ValueError('Unsupported quoted/inline YAML value: '+text) from exc
    if re.fullmatch(r'[-+]?\d+', text):
        return int(text)
    if re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?', text):
        return float(text)
    if text.startswith(('-', '&', '*', '!', '|', '>')) or ': ' in text:
        raise ValueError('Unsupported YAML syntax: '+text)
    return text


def parse_yaml(text):
    """Mappings and inline literal lists; rejects tags, anchors and duplicate keys."""
    result = {}
    stack = [(-2, result)]
    for number, raw in enumerate(text.splitlines(), 1):
        if '\t' in raw:
            raise ValueError('Tabs are not allowed in YAML; line '+str(number))
        line = _without_comment(raw).rstrip()
        if not line.strip() or line.strip() in ['---', '...']:
            continue
        indent = len(line)-len(line.lstrip())
        if indent % 2 or ':' not in line:
            raise ValueError('Use mappings indented by two spaces; line '+str(number))
        key, value = line.strip().split(':', 1)
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key):
            raise ValueError('Invalid YAML key on line '+str(number))
        while indent <= stack[-1][0]:
            stack.pop()
        if indent != stack[-1][0]+2:
            raise ValueError('Unexpected indentation on line '+str(number))
        parent = stack[-1][1]
        if key in parent:
            raise ValueError('Duplicate YAML key: '+key)
        if value.strip():
            parent[key] = _scalar(value.strip())
        else:
            parent[key] = {}
            stack.append((indent, parent[key]))
    return result


def _merge(default, supplied, prefix=''):
    if not isinstance(supplied, dict):
        raise ValueError(prefix+' must be a mapping')
    unknown = set(supplied)-set(default)
    if unknown:
        raise ValueError('Unknown config keys: '+', '.join(prefix+k for k in sorted(unknown)))
    result = deepcopy(default)
    for key, value in supplied.items():
        result[key] = _merge(default[key], value, prefix+key+'.') if isinstance(default[key], dict) else deepcopy(value)
    return result


def number(value, name, minimum=None, strictly_positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name+' must be a finite number')
    if strictly_positive and value <= 0 or minimum is not None and value < minimum:
        raise ValueError(name+' is outside the allowed range')


def validated(supplied):
    cfg = _merge(DEFAULTS, supplied)
    if not isinstance(cfg['case_name'], str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', cfg['case_name']):
        raise ValueError('case_name must be a short path-free identifier')
    for name in ['output_interval_s', 'dt_max_s', 'max_runtime_s']:
        number(cfg[name], name, strictly_positive=True)
    number(cfg['duration_s'], 'duration_s', minimum=0.)
    number(cfg['cfl'], 'cfl', strictly_positive=True)
    if cfg['cfl'] > .5:
        raise ValueError('cfl must be <= 0.5 for the supported positivity bound')
    if type(cfg['max_steps']) is not int or cfg['max_steps'] < 1:
        raise ValueError('max_steps must be a positive integer')
    if cfg['domain']['source'] not in ['box', 'mssg']:
        raise ValueError('domain.source must be box or mssg')
    if cfg['wind']['mode'] not in ['zero', 'uniform', 'mssg_frozen', 'mssg_series']:
        raise ValueError('Unsupported wind mode')
    if cfg['wind']['mode'].startswith('mssg') and cfg['domain']['source'] != 'mssg':
        raise ValueError('MSSG wind requires the MSSG grid')
    if cfg['boundary']['lateral'] not in ['periodic', 'auto']:
        raise ValueError('boundary.lateral must be periodic or auto')
    if cfg['wind']['mode'].startswith('mssg') and cfg['boundary']['lateral'] != 'auto':
        raise ValueError('MSSG frozen wind requires open, per-face lateral boundaries')
    if cfg['boundary']['top_diffusion'] not in ['zero', 'dirichlet']:
        raise ValueError('top_diffusion must be zero or dirichlet')
    if cfg['advection_scheme'] not in ['upwind1', 'muscl_vanleer']:
        raise ValueError('Unsupported advection scheme')
    if cfg['initial'] not in ['zero', 'top_value', 'gaussian']:
        raise ValueError('Unsupported initial condition')
    for name in ['K_h', 'K_v']:
        number(cfg['diffusion'][name], name, minimum=0.)
    flux = cfg['boundary']['top_flux_kgm2s']
    if isinstance(flux, list):
        if len(flux) != len(cfg['particles']['diameters_um']):
            raise ValueError('Per-class top flux must match particle classes')
        for item in flux:
            number(item, 'top_flux_kgm2s', minimum=0.)
    else:
        number(flux, 'top_flux_kgm2s', minimum=0.)
    if cfg['output']['dtype'] not in ['float32', 'float64']:
        raise ValueError('Output dtype must be float32 or float64')
    for name in ['compressed', 'plots']:
        if type(cfg['output'][name]) is not bool:
            raise ValueError('output.'+name+' must be boolean')
    number(cfg['output']['max_output_gib'], 'max_output_gib', strictly_positive=True)
    if not isinstance(cfg['particles']['diameters_um'], list) or not cfg['particles']['diameters_um']:
        raise ValueError('At least one particle diameter is required')
    for value in cfg['particles']['diameters_um']:
        number(value, 'diameter_um', strictly_positive=True)
    for name in ['density_kgm3', 'air_density_kgm3', 'viscosity_pas', 'gravity_ms2']:
        number(cfg['particles'][name], name, strictly_positive=True)
    for name in ['u_ms', 'v_ms']:
        number(cfg['wind'][name], name)
    if cfg['wind']['invalid_fluid'] not in ['error', 'zero']:
        raise ValueError('invalid_fluid must be error or zero')
    if type(cfg['wind']['time_index']) is not int or cfg['wind']['time_index'] < 0:
        raise ValueError('time_index must be a nonnegative integer')
    for field in ['center_m', 'sigma_m']:
        values = cfg['initial_gaussian'][field]
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError('initial_gaussian.'+field+' must contain x,y,z')
        for value in values:
            number(value, field, strictly_positive=(field == 'sigma_m'))
    number(cfg['initial_gaussian']['amplitude_kgm3'], 'gaussian amplitude', minimum=0.)
    return cfg


def load_config(path):
    path = Path(path).resolve(strict=True)
    return validated(parse_yaml(path.read_text(encoding='utf-8')))


def dump_yaml(data):
    lines = []
    def visit(mapping, indent):
        for key, value in mapping.items():
            if isinstance(value, dict):
                lines.append(' '*indent+key+':')
                visit(value, indent+2)
            else:
                lines.append(' '*indent+key+': '+json.dumps(value, ensure_ascii=False))
    visit(data, 0)
    return '\n'.join(lines)+'\n'


def output_path(case_name):
    root = (PROJECT/'runs').resolve()
    target = root/case_name
    if root != PROJECT/'runs' or target.resolve().parent != root:
        raise ValueError('Output path escapes ashsim/runs')
    return target
