"""Calculator factory. Universal potentials are imported lazily."""


def get_calculator(cfg, dtype=None):
    c = dict(cfg["calculator"])
    kind = c.get("type", "mace").lower()
    dtype = dtype or c.get("default_dtype", "float32")
    device = c.get("device", "cuda")

    if kind == "mace":
        from mace.calculators import mace_mp
        kw = dict(model=c.get("model", "medium-mpa-0"), device=device, default_dtype=dtype,
                  dispersion=c.get("dispersion", False))
        if c.get("enable_cueq"):
            kw["enable_cueq"] = True
        kw.update(c.get("kwargs", {}))  # e.g. compile_mode, enable_oeq in recent mace-torch
        return mace_mp(**kw)

    if kind == "mace_file":
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=c["path"], device=device, default_dtype=dtype,
                              enable_cueq=bool(c.get("enable_cueq", False)), **c.get("kwargs", {}))

    if kind == "sevennet":
        from sevenn.calculator import SevenNetCalculator
        kw = dict(model=c.get("model", "7net-0"), device=device)
        if c.get("modal"):
            kw["modal"] = c["modal"]
        kw.update(c.get("kwargs", {}))
        return SevenNetCalculator(**kw)

    if kind == "lj":
        # only for smoke tests of the pipeline, not physically meaningful
        from ase.calculators.lj import LennardJones
        return LennardJones(sigma=c.get("sigma", 2.5), epsilon=c.get("epsilon", 0.01),
                            rc=c.get("rc", 6.0), smooth=True)

    raise ValueError(f"unknown calculator type: {kind}")


def describe(cfg):
    c = cfg["calculator"]
    return f'{c.get("type")}:{c.get("model", c.get("path", ""))}'
