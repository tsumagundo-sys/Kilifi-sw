from pathlib import Path

import yaml

ALL_FACES = ["left", "right", "bottom", "top", "front", "back"]
PROBLEMS = ("flow", "transport_1d", "upconing")


class ConfigError(ValueError):
    pass


def _num(value, name, errors, positive=False):
    # float() also accepts the text "1e-3", which YAML reads as a string
    try:
        x = float(value)
    except (TypeError, ValueError):
        errors.append(f"{name}: expected a number, got {value!r}")
        return None
    if positive and x <= 0:
        errors.append(f"{name}: must be positive, got {x}")
        return None
    return x


def _posint(value, name, errors):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        errors.append(f"{name}: expected a positive integer, got {value!r}")
        return None
    return value


def _validate_flow(cfg, out, errors):
    dim = out["mesh"]["dimension"]
    lengths, cells = out["mesh"]["lengths"], out["mesh"]["cells"]
    kc = cfg.get("conductivity") or {}
    ktype = kc.get("type")
    if ktype == "uniform":
        value = _num(kc.get("value"), "conductivity.value", errors, positive=True)
        out["conductivity"] = {"type": "uniform", "value": value}
    elif ktype == "layers_x":
        ifs, vals = kc.get("interfaces"), kc.get("values")
        if not isinstance(ifs, list) or not isinstance(vals, list) or len(vals) != len(ifs) + 1:
            errors.append("conductivity: layers_x needs 'interfaces' (a list) and 'values' (one more entry)")
        else:
            ifs_f = [_num(i, "conductivity.interfaces", errors) for i in ifs]
            vals_f = [_num(v, "conductivity.values", errors, positive=True) for v in vals]
            if None not in ifs_f:
                width = lengths[0] / cells[0]
                if ifs_f != sorted(ifs_f):
                    errors.append("conductivity.interfaces: must be in increasing order")
                for i in ifs_f:
                    if not 0 < i < lengths[0]:
                        errors.append(f"conductivity.interfaces: {i} is outside the domain")
                    elif abs(i / width - round(i / width)) > 1e-9:
                        errors.append(f"conductivity.interfaces: x = {i} must lie on a mesh line "
                                      f"(cell width is {width})")
            out["conductivity"] = {"type": "layers_x", "interfaces": ifs_f, "values": vals_f}
    else:
        errors.append(f"conductivity.type: must be 'uniform' or 'layers_x', got {ktype!r}")

    form = cfg.get("formulation", "galerkin")
    if form not in ("galerkin", "mixed"):
        errors.append(f"formulation: must be 'galerkin' or 'mixed', got {form!r}")
    elif form == "mixed" and dim == 1:
        errors.append("formulation: 'mixed' needs mesh.dimension 2 or 3")
    out["formulation"] = form

    heads = (cfg.get("boundary") or {}).get("head")
    allowed = ALL_FACES[: 2 * dim]
    if not isinstance(heads, dict) or not heads:
        errors.append("boundary.head: need at least one face with a fixed head")
    else:
        bad = [f for f in heads if f not in allowed]
        if bad:
            errors.append(f"boundary.head: faces {bad} do not exist in {dim}D (allowed: {allowed})")
        out["boundary"] = {"head": {f: _num(v, f"boundary.head.{f}", errors) for f, v in heads.items()}}


def _validate_transport(cfg, out, errors):
    if out["mesh"]["dimension"] != 1:
        errors.append("mesh.dimension: transport_1d needs dimension 1")
    t = cfg.get("transport") or {}
    theta = _num(t.get("theta", 0.5), "transport.theta", errors)
    if theta is not None and not 0.0 <= theta <= 1.0:
        errors.append("transport.theta: must be between 0 and 1")
    supg = t.get("supg", True)
    if not isinstance(supg, bool):
        errors.append("transport.supg: must be true or false")
    out["transport"] = {
        "v": _num(t.get("v"), "transport.v", errors, positive=True),
        "D": _num(t.get("D"), "transport.D", errors, positive=True),
        "t_end": _num(t.get("t_end"), "transport.t_end", errors, positive=True),
        "nsteps": _posint(t.get("nsteps"), "transport.nsteps", errors),
        "theta": theta,
        "supg": supg,
        "c_in": _num(t.get("c_in", 1.0), "transport.c_in", errors),
    }


def _validate_upconing(cfg, out, errors):
    """Axisymmetric pumped well (swi.upconing): mesh lengths are [R, b] and cells [nr, nz];
    the upconing section carries the UPCONE parameters (metres, days) plus stepping controls."""
    if out["mesh"]["dimension"] != 2:
        errors.append("mesh.dimension: upconing needs dimension 2")
    lengths = out["mesh"]["lengths"]
    R, b = lengths if len(lengths) == 2 else (None, None)
    u = cfg.get("upconing") or {}
    vals = {
        "K": _num(u.get("K"), "upconing.K", errors, positive=True),
        "por": _num(u.get("por"), "upconing.por", errors, positive=True),
        "D": _num(u.get("D"), "upconing.D", errors, positive=True),
        "eps": _num(u.get("eps"), "upconing.eps", errors),
        "Qw": _num(u.get("Qw"), "upconing.Qw", errors),
        "rw": _num(u.get("rw"), "upconing.rw", errors, positive=True),
        "zi": _num(u.get("zi"), "upconing.zi", errors),
        "z1": _num(u.get("z1"), "upconing.z1", errors),
        "z2": _num(u.get("z2"), "upconing.z2", errors),
        "t_end_days": _num(u.get("t_end_days"), "upconing.t_end_days", errors, positive=True),
        "dt_days": _num(u.get("dt_days"), "upconing.dt_days", errors, positive=True),
    }
    if vals["por"] is not None and vals["por"] > 1:
        errors.append(f"upconing.por: must be at most 1, got {vals['por']}")
    if vals["eps"] is not None and vals["eps"] < 0:
        errors.append(f"upconing.eps: must not be negative, got {vals['eps']}")
    if vals["Qw"] is not None and vals["Qw"] < 0:
        errors.append(f"upconing.Qw: must not be negative, got {vals['Qw']}")
    if vals["rw"] is not None and R is not None and vals["rw"] >= R:
        errors.append("upconing.rw: must be smaller than the outer radius mesh.lengths[0]")
    for name in ("zi", "z1", "z2"):
        if b is not None and vals[name] is not None and not 0.0 <= vals[name] <= b:
            errors.append(f"upconing.{name}: must lie within the aquifer thickness mesh.lengths[1] ({b})")
    if None not in (vals["z1"], vals["z2"]) and vals["z1"] >= vals["z2"]:
        errors.append("upconing: screen interval needs z1 < z2")
    dt = vals["dt_days"]
    vals["dt_max_days"] = _num(u.get("dt_max_days", dt), "upconing.dt_max_days", errors, positive=True)
    if dt is not None and vals["dt_max_days"] is not None and vals["dt_max_days"] < dt:
        errors.append("upconing.dt_max_days: must be at least dt_days")
    vals["growth"] = _num(u.get("growth", 1.4), "upconing.growth", errors)
    if vals["growth"] is not None and vals["growth"] < 1:
        errors.append("upconing.growth: must be at least 1")
    vals["tol"] = _num(u.get("tol", 1e-6), "upconing.tol", errors, positive=True)
    vals["maxit"] = _posint(u.get("maxit", 40), "upconing.maxit", errors)
    vals["omega"] = _num(u.get("omega", 1.0), "upconing.omega", errors)
    if vals["omega"] is not None and not 0.0 < vals["omega"] <= 1.0:
        errors.append("upconing.omega: must be in (0, 1]")
    out["upconing"] = vals


def validate(cfg):
    """Check a config dictionary. Returns a cleaned copy, or raises ConfigError listing every problem."""
    if not isinstance(cfg, dict):
        raise ConfigError("config must be a mapping (key: value pairs)")
    errors = []
    out = {"problem": cfg.get("problem"), "mesh": {}}
    if out["problem"] not in PROBLEMS:
        errors.append(f"problem: must be one of {PROBLEMS}, got {out['problem']!r}")

    m = cfg.get("mesh") or {}
    dim = m.get("dimension")
    if dim not in (1, 2, 3) or isinstance(dim, bool):
        errors.append(f"mesh.dimension: must be 1, 2 or 3, got {dim!r}")
    else:
        out["mesh"]["dimension"] = dim
        lengths, cells = m.get("lengths"), m.get("cells")
        if not isinstance(lengths, list) or len(lengths) != dim:
            errors.append(f"mesh.lengths: need a list of {dim} positive numbers")
        else:
            out["mesh"]["lengths"] = [_num(x, "mesh.lengths", errors, positive=True) for x in lengths]
        if not isinstance(cells, list) or len(cells) != dim:
            errors.append(f"mesh.cells: need a list of {dim} positive integers")
        else:
            out["mesh"]["cells"] = [_posint(c, "mesh.cells", errors) for c in cells]

    if not errors:   # problem-specific checks need a sound mesh section
        if out["problem"] == "flow":
            _validate_flow(cfg, out, errors)
        elif out["problem"] == "upconing":
            _validate_upconing(cfg, out, errors)
        else:
            _validate_transport(cfg, out, errors)

    if errors:
        raise ConfigError("Invalid config:\n  - " + "\n  - ".join(errors))
    return out


def load_config(path):
    text = Path(path).read_text()
    return validate(yaml.safe_load(text))