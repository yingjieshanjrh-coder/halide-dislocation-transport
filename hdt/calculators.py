"""Calculator factory. Universal potentials are imported lazily."""


def limit_gpu_memory(cfg):
    """Cap PyTorch's cached GPU memory for this process.

    MD changes the neighbour count every step, so the caching allocator keeps
    blocks of many sizes and its reserve grows. On Windows the driver then
    spills to shared system memory instead of failing, and MD slows down
    several-fold. With a cap the allocator releases cached blocks first.
    """
    c = cfg["calculator"]
    if not str(c.get("device", "cuda")).startswith("cuda"):
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(c.get("gpu_memory_fraction", 0.6)))


def set_gpu_fraction(fraction):
    """Change the cap set by limit_gpu_memory (e.g. raise it for a single large calculation)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(float(fraction))
    except ImportError:
        pass


def release_gpu_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def gpu_reserved_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.memory_reserved() / 2 ** 30
    except ImportError:
        pass
    return float("nan")


def get_calculator(cfg, dtype=None, stress=True):
    """stress=False skips the virial for fixed-cell work (less memory, faster)."""
    limit_gpu_memory(cfg)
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
        if not stress:
            kw["compute_stress"] = False
        kw.update(c.get("kwargs", {}))  # e.g. compile_mode, enable_oeq in recent mace-torch
        return mace_mp(**kw)

    if kind == "mace_file":
        from mace.calculators import MACECalculator
        kw = {} if stress else {"compute_stress": False}
        kw.update(c.get("kwargs", {}))
        return MACECalculator(model_paths=c["path"], device=device, default_dtype=dtype,
                              enable_cueq=bool(c.get("enable_cueq", False)), **kw)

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
