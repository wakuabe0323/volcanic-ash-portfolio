"""Terminal velocity for spherical particles; SI units throughout."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Particle:
    diameter_um: float
    density_kgm3: float
    settling_ms: float
    reynolds: float
    method: str

    def as_dict(self):
        return {"diameter_um": self.diameter_um, "density_kgm3": self.density_kgm3,
                "settling_ms": self.settling_ms, "particle_reynolds": self.reynolds,
                "method": self.method, "inertia_model": "neglected"}


def drag_coefficient(reynolds):
    if not math.isfinite(reynolds) or reynolds <= 0:
        raise ValueError("Particle Reynolds number must be finite and positive")
    return 24/reynolds*(1+0.15*reynolds**0.687) if reynolds <= 1000 else 0.44


def terminal_velocity(diameter_um, density_kgm3=2600., air_density_kgm3=1.2,
                      viscosity_pas=1.8e-5, gravity_ms2=9.81, method="schiller_naumann",
                      fixed_ms=None):
    values = [diameter_um, density_kgm3, air_density_kgm3, viscosity_pas, gravity_ms2]
    if any(not math.isfinite(float(x)) or float(x) <= 0 for x in values):
        raise ValueError("Particle size, densities, viscosity and gravity must be positive")
    if density_kgm3 <= air_density_kgm3:
        raise ValueError("This settling model requires particle density above air density")
    d = diameter_um*1e-6
    if method == "fixed":
        if fixed_ms is None or not math.isfinite(fixed_ms) or fixed_ms < 0:
            raise ValueError("fixed settling requires a finite, nonnegative fixed_ms")
        speed = float(fixed_ms)
    elif method == "stokes":
        # The specified optional check formula uses rho_p (without buoyancy).
        speed = density_kgm3*gravity_ms2*d*d/(18*viscosity_pas)
    elif method == "schiller_naumann":
        target = 4*gravity_ms2*d*(density_kgm3-air_density_kgm3)/(3*air_density_kgm3)
        def resistance(speed):
            re = air_density_kgm3*speed*d/viscosity_pas
            return drag_coefficient(re)*speed*speed
        lower, upper = 0., max(1., density_kgm3*gravity_ms2*d*d/(18*viscosity_pas))
        while resistance(upper) < target:
            upper *= 2
        for _ in range(100):
            middle = (lower+upper)/2
            if resistance(middle) < target:
                lower = middle
            else:
                upper = middle
        speed = (lower+upper)/2
    else:
        raise ValueError("Unknown settling method: "+str(method))
    return Particle(float(diameter_um), float(density_kgm3), speed,
                    air_density_kgm3*speed*d/viscosity_pas, method)


def make_particles(settings):
    diameters = settings["diameters_um"]
    fixed = settings.get("fixed_speeds_ms")
    if fixed is not None:
        if isinstance(fixed, (int, float)):
            fixed = [fixed]*len(diameters)
        if len(fixed) != len(diameters):
            raise ValueError("fixed_speeds_ms must match diameters_um")
    return [terminal_velocity(d, settings["density_kgm3"], settings["air_density_kgm3"],
            settings["viscosity_pas"], settings["gravity_ms2"], settings["settling"],
            None if fixed is None else fixed[i]) for i, d in enumerate(diameters)]
