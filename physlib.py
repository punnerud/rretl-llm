"""physlib — fysikklover som rRETL-par. Lovene er DATA (likninger som tekst); motoren er generisk.

Hver lov er én likning, f.eks. "F = m * a". Motoren:
  - sjekker dimensjoner ved innlasting (feil dimensjon -> loven nektes),
  - løser numerisk for HVILKEN SOM HELST variabel (ingen håndskrevne inverser),
  - lager rRETL-par per (lov, eliminert variabel u):
        forward(tilstand)            -> (tilstand uten u, residual)
        residual = (gren, korreksjon): hvilken rot u var (f.eks. fortegn ved v**2) + flyttallsavviket
        revert(redusert, residual)   -> eksakt original tilstand (nekter hvis redusert er redigert)
        putback(redigert, residual)  -> u regnes om fra loven for de redigerte verdiene, samme gren
  - løser kjeder generisk: gjentatt «finn en lov med nøyaktig én ukjent, løs den» (som rulesolve),
  - validerer et svar UTEN fasit: sett svaret inn og sjekk at alle lovene i kjeden holder.

  python physlib.py            # selvtester + 2000 genererte oppgaver -> data/physics_rretl.jsonl
"""
import ast
import json
import math
import os
import random

# ----------------------------------------------------------------------------- enheter og dimensjoner
BASE = ("M", "L", "T", "I", "Th", "N")  # masse, lengde, tid, strøm, temperatur, stoffmengde


def dim(**k):
    return tuple(k.get(b, 0) for b in BASE)


UNITS = {
    "1": dim(), "kg": dim(M=1), "m": dim(L=1), "s": dim(T=1), "A": dim(I=1), "K": dim(Th=1), "mol": dim(N=1),
    "m/s": dim(L=1, T=-1), "m/s^2": dim(L=1, T=-2), "N": dim(M=1, L=1, T=-2), "J": dim(M=1, L=2, T=-2),
    "W": dim(M=1, L=2, T=-3), "C": dim(I=1, T=1), "V": dim(M=1, L=2, T=-3, I=-1), "Ohm": dim(M=1, L=2, T=-3, I=-2),
    "Pa": dim(M=1, L=-1, T=-2), "m^3": dim(L=3), "m^2": dim(L=2), "kg/m^3": dim(M=1, L=-3), "Hz": dim(T=-1),
    "kg*m/s": dim(M=1, L=1, T=-1), "N/m": dim(M=1, T=-2), "J/(kg*K)": dim(L=2, T=-2, Th=-1), "rad": dim(),
    "Fd": dim(M=-1, L=-2, T=4, I=2), "mol/m^3": dim(N=1, L=-3), "kg/mol": dim(M=1, N=-1), "Ohm*m": dim(M=1, L=3, T=-3, I=-2),
    "J/kg": dim(L=2, T=-2), "N*s": dim(M=1, L=1, T=-1),
    "T": dim(M=1, T=-2, I=-1), "Wb": dim(M=1, L=2, T=-2, I=-1), "H": dim(M=1, L=2, T=-2, I=-2),
    "V/m": dim(M=1, L=1, T=-3, I=-1), "kg*m^2": dim(M=1, L=2), "rad/s": dim(T=-1), "rad/s^2": dim(T=-2),
    "N*m": dim(M=1, L=2, T=-2), "J/K": dim(M=1, L=2, T=-2, Th=-1), "W/(m*K)": dim(M=1, L=1, T=-3, Th=-1),
    "1/m": dim(L=-1), "1/K": dim(Th=-1), "kg/m": dim(M=1, L=-1), "m^3/s": dim(L=3, T=-1), "J*s": dim(M=1, L=2, T=-1),
}

# symbol: (beskrivelse, enhet, (lo, hi) for generering og rotsøk)
VARS = {
    "F": ("the force", "N", (0.1, 1e4)), "m": ("the mass", "kg", (0.01, 1e3)), "a": ("the acceleration", "m/s^2", (0.01, 100)),
    "W": ("the weight", "N", (0.1, 1e4)), "K": ("the kinetic energy", "J", (0.01, 1e6)), "v": ("the final speed", "m/s", (0.01, 1e3)),
    "U": ("the potential energy", "J", (0.01, 1e6)), "h": ("the height", "m", (0.01, 1e3)), "p": ("the momentum", "kg*m/s", (0.01, 1e5)),
    "v0": ("the initial speed", "m/s", (0.01, 1e3)), "t": ("the time", "s", (0.01, 1e3)), "d": ("the distance", "m", (0.01, 1e5)),
    "Wk": ("the work done", "J", (0.01, 1e7)), "P": ("the power", "W", (0.01, 1e6)), "Vv": ("the voltage", "V", (0.01, 1e4)),
    "I": ("the current", "A", (0.001, 100)), "R": ("the resistance", "Ohm", (0.1, 1e5)), "Q": ("the charge", "C", (1e-6, 1e3)),
    "q1": ("the first charge", "C", (1e-9, 1e-3)), "q2": ("the second charge", "C", (1e-9, 1e-3)), "r": ("the separation", "m", (0.001, 1e3)),
    "m1": ("the first mass", "kg", (1, 1e25)), "m2": ("the second mass", "kg", (1, 1e25)),
    "pr": ("the pressure", "Pa", (1, 1e7)), "Vol": ("the volume", "m^3", (1e-6, 1e3)), "n": ("the amount of gas", "mol", (0.001, 1e3)),
    "Tk": ("the absolute temperature", "K", (1, 5000)), "rho": ("the density", "kg/m^3", (0.1, 2e4)),
    "Tp": ("the period", "s", (0.01, 1e3)), "Lp": ("the pendulum length", "m", (0.01, 100)), "f": ("the frequency", "Hz", (0.001, 1e6)),
    "cw": ("the wave speed", "m/s", (0.1, 1e8)), "lam": ("the wavelength", "m", (1e-6, 1e4)), "ac": ("the centripetal acceleration", "m/s^2", (0.01, 1e4)),
    "ks": ("the spring constant", "N/m", (0.1, 1e5)), "xs": ("the spring extension", "m", (0.001, 10)), "Es": ("the elastic energy", "J", (1e-4, 1e5)),
    "Ar": ("the area", "m^2", (1e-4, 1e3)), "Qh": ("the heat", "J", (0.1, 1e8)), "ch": ("the specific heat capacity", "J/(kg*K)", (100, 5000)),
    "dT": ("the temperature change", "K", (0.1, 500)),
    # geometri
    "rad_c": ("the radius", "m", (0.01, 100)), "Acirc": ("the circle area", "m^2", (1e-4, 3e4)), "circ": ("the circumference", "m", (0.05, 700)),
    "Vsph": ("the sphere volume", "m^3", (1e-6, 4e6)), "hcyl": ("the cylinder height", "m", (0.01, 100)), "Vcyl": ("the cylinder volume", "m^3", (1e-6, 3e6)),
    # kjemi
    "Mm": ("the molar mass", "kg/mol", (0.001, 0.5)), "conc": ("the concentration", "mol/m^3", (0.01, 2e4)),
    "c1": ("the initial concentration", "mol/m^3", (0.01, 2e4)), "V1": ("the initial volume", "m^3", (1e-6, 10)),
    "c2": ("the final concentration", "mol/m^3", (0.01, 2e4)), "V2": ("the final volume", "m^3", (1e-6, 10)),
    # elektrisitet
    "Cap": ("the capacitance", "Fd", (1e-12, 1)), "Ecap": ("the stored capacitor energy", "J", (1e-9, 1e4)),
    "rho_e": ("the resistivity", "Ohm*m", (1e-8, 1e3)), "Lw": ("the wire length", "m", (0.01, 1e4)), "Aw": ("the wire cross-section area", "m^2", (1e-9, 1e-2)),
    # optikk og bølger
    "n1": ("the first refractive index", "1", (1.0, 2.5)), "n2": ("the second refractive index", "1", (1.0, 2.5)),
    "th1": ("the angle of incidence", "rad", (0.01, 1.5), {"periodic": True}), "th2": ("the angle of refraction", "rad", (0.01, 1.5), {"periodic": True}),
    "fl": ("the focal length", "m", (0.01, 10)), "do": ("the object distance", "m", (0.02, 100)), "di": ("the image distance", "m", (0.02, 100)),
    "Eph": ("the photon energy", "J", (1e-21, 1e-15)), "nu": ("the photon frequency", "Hz", (1e12, 1e19)),
    # mekanikk
    "Rng": ("the horizontal range", "m", (0.1, 1e4)), "th": ("the launch angle", "rad", (0.02, 1.55), {"periodic": True}),
    "Jimp": ("the impulse", "N*s", (0.01, 1e5)), "Fb": ("the buoyant force", "N", (0.01, 1e6)), "hd": ("the depth", "m", (0.01, 1e4)),
    "pdep": ("the pressure from the fluid", "Pa", (1, 1e8)), "Torb": ("the orbital period", "s", (1e3, 1e10)),
    "Rorb": ("the orbital radius", "m", (1e6, 1e13)), "Mc": ("the central mass", "kg", (1e20, 1e31)),
    "vs": ("the velocity (signed)", "m/s", (0.01, 1e3), {"signed": True}),
    # termo
    "Lh": ("the latent heat", "J/kg", (1e4, 3e6)), "Prad": ("the radiated power", "W", (1e-3, 1e12)),
    # rotasjon
    "tau": ("the torque", "N*m", (0.01, 1e4)), "rarm": ("the lever arm", "m", (0.01, 10)),
    "Imom": ("the moment of inertia", "kg*m^2", (1e-4, 1e4)), "alpha": ("the angular acceleration", "rad/s^2", (0.01, 1e3)),
    "Krot": ("the rotational kinetic energy", "J", (0.01, 1e7)), "omega": ("the angular velocity", "rad/s", (0.01, 1e3)),
    "omega0": ("the initial angular velocity", "rad/s", (0.01, 1e3)), "Lang": ("the angular momentum", "J*s", (1e-3, 1e6)),
    "rgyr": ("the radius of gyration", "m", (0.01, 10)), "Amp": ("the amplitude", "m", (1e-4, 10)),
    # støt (bevist i movement-lean)
    "Meff": ("the effective mass", "kg", (0.01, 1e3)), "barm": ("the impact lever arm", "m", (0.01, 10)),
    "ftrans": ("the fraction of energy transferred", "1", (0.01, 1.0)), "u1": ("the incoming speed", "m/s", (0.01, 1e3)),
    "vf2": ("the speed of the struck ball after the collision", "m/s", (0.01, 2e3)),
    "vf1": ("the velocity of the incoming ball after the collision", "m/s", (0.01, 1e3), {"signed": True}),
    # elektromagnetisme
    "Ef": ("the electric field", "V/m", (0.1, 1e7)), "Bf": ("the magnetic field", "T", (1e-6, 10)),
    "nturn": ("the number of turns per meter", "1/m", (10, 1e5)), "Phi": ("the magnetic flux", "Wb", (1e-8, 10)),
    "Nt": ("the number of turns", "1", (1, 1e4)), "emf": ("the induced emf", "V", (1e-4, 1e4)),
    "taurc": ("the RC time constant", "s", (1e-6, 1e3)), "R1": ("the first resistance", "Ohm", (0.1, 1e6)),
    "R2": ("the second resistance", "Ohm", (0.1, 1e6)), "Lind": ("the inductance", "H", (1e-6, 10)),
    "EL": ("the energy stored in the inductor", "J", (1e-9, 1e4)),
    # bølger og optikk
    "fo": ("the observed frequency", "Hz", (1, 1e5)), "vsrc": ("the speed of the source", "m/s", (0.1, 100)),
    "Mag": ("the magnification", "1", (0.01, 100)), "hi": ("the image height", "m", (1e-4, 100)),
    "ho": ("the object height", "m", (1e-4, 100)), "Dpow": ("the lens power", "1/m", (0.1, 100)),
    "dgr": ("the grating spacing", "m", (1e-7, 1e-4)), "mord": ("the diffraction order", "1", (1, 5)),
    "Ften": ("the string tension", "N", (0.1, 1e4)), "mu_l": ("the linear mass density", "kg/m", (1e-4, 1)),
    "Kmax": ("the maximum kinetic energy of the photoelectrons", "J", (1e-21, 1e-17)),
    "Wf": ("the work function", "J", (1e-19, 1e-18)), "lamph": ("the photon wavelength", "m", (1e-12, 1e-3)),
    "pq": ("the particle momentum", "kg*m/s", (1e-30, 1e-20)),
    # termodynamikk
    "eff": ("the efficiency", "1", (0.01, 0.99)), "Tc": ("the cold reservoir temperature", "K", (50, 1000)),
    "Pc": ("the heat flow rate", "W", (0.01, 1e5)), "kcond": ("the thermal conductivity", "W/(m*K)", (0.01, 500)),
    "dL": ("the change in length", "m", (1e-6, 1)), "alphaL": ("the linear expansion coefficient", "1/K", (1e-6, 1e-4)),
    "Kavg": ("the average kinetic energy of a molecule", "J", (1e-22, 1e-19)), "vrms": ("the rms speed", "m/s", (10, 5000)),
    "mmol": ("the mass of one molecule", "kg", (1e-27, 1e-24)), "dS": ("the entropy change", "J/K", (1e-3, 1e5)),
    # gravitasjon og relativitet
    "gs": ("the surface gravity", "m/s^2", (0.1, 300)), "Rp": ("the planet radius", "m", (1e5, 1e8)),
    "vrel": ("the speed of the moving clock", "m/s", (1e6, 2.99e8)), "gam": ("the Lorentz factor", "1", (1.0, 100)),
    "tdil": ("the dilated time", "s", (1e-9, 1e6)), "Erest": ("the rest energy", "J", (1e-14, 1e20)),
    # kjernefysikk og væsker
    "Nrem": ("the remaining number of nuclei", "1", (1, 1e24)), "N0": ("the initial number of nuclei", "1", (1, 1e24)),
    "thalf": ("the half-life", "s", (1e-3, 1e17)),
    "A1": ("the first cross-section area", "m^2", (1e-6, 10)), "A2": ("the second cross-section area", "m^2", (1e-6, 10)),
    "v1f": ("the flow speed in the first section", "m/s", (0.01, 100)), "v2f": ("the flow speed in the second section", "m/s", (0.01, 100)),
    "Qv": ("the volume flow rate", "m^3/s", (1e-7, 100)),
    # mekanikk
    "Ff": ("the friction force", "N", (0.01, 1e5)), "mu": ("the coefficient of friction", "1", (0.01, 1.5)),
    "Fn": ("the normal force", "N", (0.01, 1e5)),
}
CONST = {"g": (9.81, "m/s^2"), "ke": (8.9875517923e9, None), "G": (6.674e-11, None), "Rg": (8.314, None), "pi": (math.pi, "1"),
         "hP": (6.62607015e-34, None), "sigma": (5.670374419e-8, None), "c": (2.99792458e8, None),
         "mu0": (1.25663706212e-6, None), "kB": (1.380649e-23, None)}
CONST_DIM = {"g": UNITS["m/s^2"], "ke": dim(M=1, L=3, T=-4, I=-2), "G": dim(M=-1, L=3, T=-2),
             "Rg": dim(M=1, L=2, T=-2, Th=-1, N=-1), "pi": dim(), "hP": dim(M=1, L=2, T=-1),
             "sigma": dim(M=1, T=-3, Th=-4), "c": dim(L=1, T=-1), "mu0": dim(M=1, L=1, T=-2, I=-2),
             "kB": dim(M=1, L=2, T=-2, Th=-1)}

LAWS = {  # navn: likning — ALT fysikkinnhold ligger her, som data
    "newton2": "F = m * a", "weight": "W = m * g", "kinetic": "K = 0.5 * m * v**2", "potential": "U = m * g * h",
    "momentum": "p = m * v", "vel_acc": "v = v0 + a * t", "displacement": "d = v0 * t + 0.5 * a * t**2",
    "torricelli": "v**2 = v0**2 + 2 * a * d", "work": "Wk = F * d", "power": "P = Wk / t", "ohm": "Vv = I * R",
    "elec_power": "P = Vv * I", "charge": "Q = I * t", "coulomb": "F = ke * q1 * q2 / r**2", "gravity": "F = G * m1 * m2 / r**2",
    "ideal_gas": "pr * Vol = n * Rg * Tk", "density": "rho = m / Vol", "pendulum": "Tp = 2 * pi * sqrt(Lp / g)",
    "frequency": "f = 1 / Tp", "wave": "cw = f * lam", "centripetal": "ac = v**2 / r", "hooke": "F = ks * xs",
    "spring_energy": "Es = 0.5 * ks * xs**2", "pressure": "pr = F / Ar", "heat": "Qh = m * ch * dT",
    # geometri
    "circle_area": "Acirc = pi * rad_c**2", "circumference": "circ = 2 * pi * rad_c", "sphere_volume": "Vsph = 4 / 3 * pi * rad_c**3",
    "cylinder_volume": "Vcyl = pi * rad_c**2 * hcyl",
    # kjemi
    "moles": "n = m / Mm", "concentration": "conc = n / Vol", "dilution": "c1 * V1 = c2 * V2",
    # elektrisitet
    "capacitor": "Q = Cap * Vv", "capacitor_energy": "Ecap = 0.5 * Cap * Vv**2", "resistivity": "R = rho_e * Lw / Aw",
    # optikk
    "snell": "n1 * sin(th1) = n2 * sin(th2)", "thin_lens": "1 / fl = 1 / do + 1 / di", "photon": "Eph = hP * nu",
    # mekanikk
    "projectile_range": "Rng = v0**2 * sin(2 * th) / g", "impulse": "Jimp = F * t", "buoyancy": "Fb = rho * g * Vol",
    "hydrostatic": "pdep = rho * g * hd", "kepler": "Torb**2 = 4 * pi**2 * Rorb**3 / (G * Mc)",
    "signed_motion": "vs**2 = v0**2 + 2 * a * d",
    # termo
    "latent": "Qh = m * Lh", "stefan_boltzmann": "Prad = sigma * Ar * Tk**4",
    # rotasjon og svingninger
    "torque": "tau = F * rarm", "moment_point": "Imom = m * rarm**2", "ang_newton": "tau = Imom * alpha",
    "rot_kinetic": "Krot = 0.5 * Imom * omega**2", "ang_momentum": "Lang = Imom * omega", "omega_freq": "omega = 2 * pi * f",
    "v_omega": "v = omega * rarm", "ang_kin": "omega = omega0 + alpha * t", "radius_gyration": "Imom = m * rgyr**2",
    "shm_vmax": "v = Amp * omega", "spring_period": "Tp = 2 * pi * sqrt(m / ks)",
    # støt: bevist i Lean (movement-lean), se LEAN nedenfor
    "effective_mass": "Meff = m2 * Imom / (Imom + m2 * barm**2)", "energy_transfer": "ftrans = 4 * m1 * m2 / (m1 + m2)**2",
    "elastic_target": "vf2 = 2 * m1 * u1 / (m1 + m2)", "elastic_incoming": "vf1 = (m1 - m2) * u1 / (m1 + m2)",
    # elektromagnetisme
    "efield_point": "Ef = ke * Q / r**2", "force_efield": "F = Q * Ef", "potential_point": "Vv = ke * Q / r",
    "efield_plates": "Ef = Vv / d", "lorentz": "F = Q * v * Bf", "wire_force": "F = Bf * I * Lw",
    "b_wire": "Bf = mu0 * I / (2 * pi * r)", "solenoid": "Bf = mu0 * nturn * I", "flux": "Phi = Bf * Ar",
    "faraday": "emf = Nt * Phi / t", "rc_time": "taurc = R * Cap", "series": "R = R1 + R2",
    "parallel": "1 / R = 1 / R1 + 1 / R2", "inductor_energy": "EL = 0.5 * Lind * I**2", "cyclotron": "r = m * v / (Q * Bf)",
    "joule": "P = I**2 * R",
    # bølger, optikk og moderne fysikk
    "doppler": "fo = f * cw / (cw - vsrc)", "magnification": "Mag = di / do", "image_height": "hi = Mag * ho",
    "lens_power": "Dpow = 1 / fl", "grating": "dgr * sin(th1) = mord * lam", "string_wave": "cw = sqrt(Ften / mu_l)",
    "photon_wavelength": "Eph = hP * c / lamph", "de_broglie": "lamph = hP / pq", "photoelectric": "Kmax = hP * nu - Wf",
    # termodynamikk
    "carnot": "eff = 1 - Tc / Tk", "conduction": "Pc = kcond * Ar * dT / d", "expansion": "dL = alphaL * Lw * dT",
    "molecule_energy": "Kavg = 1.5 * kB * Tk", "rms_speed": "vrms = sqrt(3 * kB * Tk / mmol)", "entropy": "dS = Qh / Tk",
    # gravitasjon og relativitet
    "orbital_speed": "v**2 = G * Mc / Rorb", "escape_speed": "v**2 = 2 * G * Mc / Rorb", "surface_gravity": "gs = G * Mc / Rp**2",
    "lorentz_factor": "gam = 1 / sqrt(1 - vrel**2 / c**2)", "time_dilation": "tdil = gam * t", "rest_energy": "Erest = m * c**2",
    # kjernefysikk og væsker
    "decay": "Nrem = N0 * exp(-0.6931471805599453 * t / thalf)",
    "continuity": "A1 * v1f = A2 * v2f", "flow_rate": "Qv = Ar * v",
    # mekanikk
    "friction": "Ff = mu * Fn", "incline": "F = m * g * sin(th)", "avg_speed": "v = d / t", "free_fall": "h = 0.5 * g * t**2",
    "power_force": "P = F * v",
}

# lover som er formelt bevist i Lean 4 (github.com/punnerud/movement-lean)
LEAN = {"effective_mass": "Movement.rot_formula (effMass)", "energy_transfer": "Movement.energy_transfer_fraction",
        "elastic_target": "Movement.elastic_formulas", "elastic_incoming": "Movement.elastic_formulas"}


# ----------------------------------------------------------------------------- uttrykk: eval og dimensjoner
def _ev(node, env):
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return CONST[node.id][0] if node.id in CONST else env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_ev(node.operand, env)
    if isinstance(node, ast.BinOp):
        a, b = _ev(node.left, env), _ev(node.right, env)
        return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                ast.Div: lambda: a / b, ast.Pow: lambda: a ** b}[type(node.op)]()
    if isinstance(node, ast.Call) and node.func.id in ("sqrt", "sin", "cos", "exp"):
        x = _ev(node.args[0], env)
        if node.func.id == "exp":
            return math.exp(x) if x < 700 else float("inf")
        return {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos}[node.func.id](x) if x >= 0 or node.func.id != "sqrt" else float("nan")
    raise ValueError(f"ikke tillatt i lov: {ast.dump(node)[:60]}")


def _dim(node):
    if isinstance(node, ast.Constant):
        return dim()
    if isinstance(node, ast.Name):
        return CONST_DIM[node.id] if node.id in CONST else UNITS[VARS[node.id][1]]
    if isinstance(node, ast.UnaryOp):
        return _dim(node.operand)
    if isinstance(node, ast.BinOp):
        a, b = _dim(node.left), _dim(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if a != b:
                raise ValueError(f"legger sammen ulike dimensjoner {a} og {b}")
            return a
        if isinstance(node.op, ast.Mult):
            return tuple(x + y for x, y in zip(a, b))
        if isinstance(node.op, ast.Div):
            return tuple(x - y for x, y in zip(a, b))
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            return tuple(x * node.right.value for x in a)
    if isinstance(node, ast.Call):
        a = _dim(node.args[0])
        if node.func.id == "sqrt":
            return tuple(x / 2 for x in a)
        if a != dim():
            raise ValueError("trig-argument må være dimensjonsløst")
        return dim()
    raise ValueError("ukjent node i dimensjonsanalyse")


class Law:
    def __init__(self, name, eq):
        lhs, rhs = eq.split("=")
        self.name, self.eq = name, eq
        self.lhs, self.rhs = ast.parse(lhs.strip(), mode="eval").body, ast.parse(rhs.strip(), mode="eval").body
        if _dim(self.lhs) != _dim(self.rhs):
            raise ValueError(f"{name}: dimensjonsfeil {_dim(self.lhs)} != {_dim(self.rhs)}")
        self.vars = sorted({n.id for side in (self.lhs, self.rhs) for n in ast.walk(side)
                            if isinstance(n, ast.Name) and n.id not in CONST and n.id not in ("sqrt", "sin", "cos", "exp")})

    def resid(self, env):
        l, r = _ev(self.lhs, env), _ev(self.rhs, env)
        return (l - r) / max(abs(l), abs(r), 1e-300)

    def roots(self, u, env, n=4000):
        """Alle røtter for variabel u i dens område: log-gitter, fortegnsskifte, bisection + Newton-polering."""
        lo, hi = VARS[u][2]
        flags = VARS[u][3] if len(VARS[u]) > 3 else {}
        if flags.get("periodic"):
            xs = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        else:
            lo, hi = lo / 100, hi * 100
            xs = [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
        if flags.get("signed"):
            xs = [-x for x in reversed(xs)] + xs

        def g(x):
            e = dict(env); e[u] = x
            try:
                return _ev(self.lhs, e) - _ev(self.rhs, e)
            except (ZeroDivisionError, OverflowError, ValueError):
                return float("nan")

        out, prev = [], (xs[0], g(xs[0]))
        for x in xs[1:]:
            gx = g(x)
            if prev[1] == 0:
                out.append(prev[0])
            elif not (math.isnan(gx) or math.isnan(prev[1])) and (gx > 0) != (prev[1] > 0):
                a, b, ga = prev[0], x, prev[1]
                for _ in range(200):
                    mid = 0.5 * (a + b); gm = g(mid)
                    if (gm > 0) == (ga > 0):
                        a, ga = mid, gm
                    else:
                        b = mid
                    if abs(b - a) <= 1e-15 * max(abs(a), abs(b)):
                        break
                x0 = 0.5 * (a + b)
                # fortegnsskifte over en pol (f.eks. 1/(cw - vsrc)) er ingen rot: krev at sidene faktisk er like
                e0 = dict(env); e0[u] = x0
                try:
                    L0, R0 = _ev(self.lhs, e0), _ev(self.rhs, e0)
                    if abs(L0 - R0) <= 1e-6 * max(abs(L0), abs(R0), 1e-300):
                        out.append(x0)
                except (ZeroDivisionError, OverflowError, ValueError):
                    pass
            prev = (x, gx)
        return sorted(set(out))


LIB = {name: Law(name, eq) for name, eq in LAWS.items()}


# ----------------------------------------------------------------------------- rRETL-paret per (lov, u)
class Refused(Exception):
    pass


def forward(law, u, state):
    rs = law.roots(u, {k: v for k, v in state.items() if k != u})
    if not rs:
        raise Refused(f"{law.name}: ingen rot for {u}")
    branch = min(range(len(rs)), key=lambda i: abs(rs[i] - state[u]))
    if abs(rs[branch] - state[u]) > 1e-6 * abs(state[u]):
        raise Refused(f"{law.name}: tilstanden oppfyller ikke loven")
    reduced = {k: v for k, v in state.items() if k != u}
    return reduced, {"u": u, "branch": branch, "n_roots": len(rs), "corr": state[u] - rs[branch], "reduced": dict(reduced)}


def revert(law, reduced, res):
    if reduced != res["reduced"]:
        raise Refused("redusert tilstand er redigert — bruk putback")
    rs = law.roots(res["u"], reduced)
    return {**reduced, res["u"]: rs[res["branch"]] + res["corr"]}


def putback(law, edited, res):
    rs = law.roots(res["u"], edited)
    if not rs:
        raise Refused("redigeringen gir ingen løsning (utenfor lovens domene)")
    return {**edited, res["u"]: rs[min(res["branch"], len(rs) - 1)]}


# ----------------------------------------------------------------------------- generisk kjede-løser og validator
def solve(known, target, laws=None, branches=None, rng=None):
    """Propagering: bruk en lov med nøyaktig én ukjent til målet er kjent. Flere røtter krever en gren:
    fra `branches` (residualen, gitt i oppgaveteksten), eller trukket med `rng` (generatoren) og lagt i `branches`."""
    laws = laws or list(LIB.values())
    branches = {} if branches is None else branches
    env, steps = dict(known), []
    while target not in env:
        for L in laws:
            unk = [v for v in L.vars if v not in env]
            if len(unk) == 1 and L not in [s[0] for s in steps]:
                u = unk[0]
                rs = L.roots(u, env)
                if len(rs) > 1 and u not in branches and rng is not None:
                    branches[u] = rng.randrange(len(rs))
                if len(rs) == 1 or (rs and u in branches and branches[u] < len(rs)):
                    env[u] = rs[0] if len(rs) == 1 else rs[branches[u]]; steps.append((L, u)); break
        else:
            return None, steps
    return env[target], steps


def validate(known, target, answer, steps, tol=2e-3, branches=None):
    """Uten fasit: kjør stegene med svaret satt inn og sjekk at hver lov holder (relativ toleranse),
    og at svaret ligger på grenen oppgaven ba om (residualen)."""
    branches = branches or {}
    env = dict(known)
    for L, u in steps[:-1]:
        env[u] = solve(env, u, [L], branches)[0]
    L, u = steps[-1]
    if u != target:
        return False
    if target in branches:
        rs = L.roots(u, env)
        if not rs or min(range(len(rs)), key=lambda i: abs(rs[i] - answer)) != branches[target]:
            return False
    env[target] = answer
    return abs(L.resid(env)) <= tol


def branch_text(u, idx, val):
    if len(VARS[u]) > 3 and VARS[u][3].get("signed"):
        return f" {VARS[u][0][0].upper() + VARS[u][0][1:]} is {'negative' if val < 0 else 'positive'}."
    return f" For {VARS[u][0]}, take the {['smallest', 'second smallest', 'third smallest'][idx] if idx < 3 else f'#{idx + 1}'} solution."


# ----------------------------------------------------------------------------- oppgavegenerator
def nice(lo, hi, rng):
    x = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return float(f"{x:.2g}")


def fmt(x):
    return f"{x:.4g}"


def make_problem(rng, max_steps=3):
    """Tilfeldig kjede fra data: hver ny lov deler nøyaktig én variabel (lenken) med kjeden så langt.
    Gitt = alle variabler unntatt målet og lenkene; lenkene og målet regnes ut av den generiske løseren."""
    for _ in range(500):
        chain = [rng.choice(list(LIB.values()))]
        vars_, links = set(chain[0].vars), []
        for _ in range(rng.randint(0, max_steps - 1)):
            nxt = [L for L in LIB.values() if L not in chain and len(set(L.vars) & vars_) == 1]
            if not nxt:
                break
            L = rng.choice(nxt)
            links.append((set(L.vars) & vars_).pop()); chain.append(L); vars_ |= set(L.vars)
        tcands = sorted(set(chain[-1].vars) - set(links) - (set().union(*[set(c.vars) for c in chain[:-1]]) if len(chain) > 1 else set()))
        if not tcands:
            continue
        target = rng.choice(tcands)
        given = {v: nice(*VARS[v][2], rng) for v in sorted(vars_ - {target} - set(links))}
        branches = {}
        val, steps = solve(given, target, chain, branches, rng)
        if val is None or len(steps) != len(chain) or steps[-1][1] != target:
            continue
        env = dict(given)
        for L, u in steps:
            env[u] = solve(env, u, [L], branches)[0]
        if any(not (VARS[u][2][0] <= abs(env[u]) <= VARS[u][2][1]) for _, u in steps):
            continue
        cs = sorted({n.id for L in chain for side in (L.lhs, L.rhs) for n in ast.walk(side)
                     if isinstance(n, ast.Name) and n.id in CONST and n.id != "pi"})
        cs_txt = "".join(f" Use {c} = {CONST[c][0]:g}." for c in cs)
        parts = ", ".join(f"{VARS[k][0]} is {fmt(v)} {VARS[k][1]}" for k, v in given.items())
        br_txt = "".join(branch_text(u, i, env[u]) for u, i in branches.items())
        q = f"In a physics problem, {parts}.{cs_txt}{br_txt} What is {VARS[target][0]} in {VARS[target][1]}?"
        direction = "forward" if target in {n.id for n in ast.walk(chain[-1].lhs) if isinstance(n, ast.Name)} else "inverse"
        return {"q": q, "given": given, "target": target, "answer": val, "unit": VARS[target][1], "direction": direction,
                "laws": [L.name for L, _ in steps], "solve_order": [u for _, u in steps], "branches": branches}
    raise RuntimeError("fant ingen oppgave")


# ----------------------------------------------------------------------------- selvtester
def main():
    rng = random.Random(0)
    print(f"{len(LIB)} lover lastet, alle dimensjonskontrollert.")
    try:
        Law("bad", "F = m * v")
    except ValueError as e:
        print("feil lov nektes:", e)

    # 1) rRETL-rundtur: hver lov x hver variabel x tilfeldige gyldige tilstander
    tot = exact = no_corr_exact = multi = 0
    worst = 0.0
    for L in LIB.values():
        for u in L.vars:
            for _ in range(20):
                st = {v: nice(*VARS[v][2], rng) for v in L.vars if v != u}
                rs = L.roots(u, st)
                if not rs:
                    continue
                st[u] = rng.choice(rs)
                try:
                    red, res = forward(L, u, st)
                except Refused:
                    continue
                back = revert(L, red, res)
                tot += 1; exact += back == st; multi += res["n_roots"] > 1
                no_corr = L.roots(u, red)[res["branch"]]
                no_corr_exact += no_corr == st[u]
                worst = max(worst, abs(no_corr - st[u]) / abs(st[u]))
    print(f"rundtur: {exact}/{tot} bit-eksakte med residual | uten korreksjon {no_corr_exact}/{tot} "
          f"(verste rel. avvik {worst:.1e}) | {multi} tilstander trengte gren-residual (flere røtter)")

    # 2) putback: redigering bæres gjennom loven
    L = LIB["kinetic"]
    st = {"m": 2.0, "v": 3.0, "K": 9.0}
    red, res = forward(L, "K", st)
    print("putback: K=0.5*m*v^2, m 2->4 kg gir", putback(L, {**red, "m": 4.0}, res), "| revert:", revert(L, red, res))
    L = LIB["torricelli"]
    st = {"v0": 1.0, "a": 2.0, "d": 6.0}
    st["v"] = -L.roots("v", st)[0] if L.roots("v", st)[0] > 0 else L.roots("v", st)[0]
    rs = L.roots("v", {k: v for k, v in st.items() if k != "v"})
    print(f"gren-residual (v^2 = v0^2 + 2ad): røtter i domenet {[round(x, 3) for x in rs]}")

    # 3) oppgaver: generer, løs generisk, valider uten fasit, og sjekk at validatoren avviser gale svar
    probs, acc, rej = [], 0, {"x1.05": 0, "x1000": 0, "x0.5": 0, "+1": 0}
    for _ in range(2000):
        p = make_problem(rng)
        steps = [(LIB[n], u) for n, u in zip(p["laws"], p["solve_order"])]
        acc += validate(p["given"], p["target"], p["answer"], steps, branches=p["branches"])
        for k, f in (("x1.05", lambda x: x * 1.05), ("x1000", lambda x: x * 1000), ("x0.5", lambda x: x * 0.5), ("+1", lambda x: x + 1)):
            rej[k] += not validate(p["given"], p["target"], f(p["answer"]), steps, branches=p["branches"])
        probs.append(p)
    hist = {}
    for p in probs:
        hist[len(p["laws"])] = hist.get(len(p["laws"]), 0) + 1
    nb = sum(bool(p["branches"]) for p in probs); ninv = sum(p["direction"] == "inverse" for p in probs)
    wrong_branch = 0
    for p in probs:
        if p["target"] in p["branches"]:
            steps = [(LIB[n], u) for n, u in zip(p["laws"], p["solve_order"])]
            env = dict(p["given"])
            for L, u in steps[:-1]:
                env[u] = solve(env, u, [L], p["branches"])[0]
            rs = steps[-1][0].roots(p["target"], env)
            other = [r for i, r in enumerate(rs) if i != p["branches"][p["target"]]]
            wrong_branch += bool(other) and not validate(p["given"], p["target"], other[0], steps, branches=p["branches"])
    print(f"domener: {len(LIB)} lover; {ninv} inverse oppgaver; {nb} oppgaver med gren-residual i teksten; "
          f"validator avviser svar på feil gren: {wrong_branch}/{sum(p['target'] in p['branches'] for p in probs)}")
    print(f"2000 oppgaver (antall lover i kjeden: {dict(sorted(hist.items()))}); validator godtar fasit {acc}/2000; "
          f"avviser gale svar: " + ", ".join(f"{k} {v}/2000" for k, v in rej.items()))
    for p in probs[:3]:
        print(" -", p["q"], "->", fmt(p["answer"]), p["unit"], p["laws"])
    out = "/mnt/HC_Volume_106406885/modell2/data/physics_rretl.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        for p in probs:
            fh.write(json.dumps(p) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
