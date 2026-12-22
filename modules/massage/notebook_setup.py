"""Refresh the MediaPipe surface pipeline in a running notebook kernel."""
from importlib import invalidate_caches, reload
from inspect import signature
from pathlib import Path


def refresh_surface_modules(root):
    """Load matching localization, weighting and simulation code before capture."""
    invalidate_caches()
    from . import localize, weighted_normal, contact_sim

    directory = (Path(root) / "modules/massage").resolve()
    for module in (localize, weighted_normal, contact_sim):
        if Path(module.__file__).resolve().parent != directory:
            raise RuntimeError(f"加载了其他工程的模块 {module.__file__}，当前工程目录应为 {directory}")
        reload(module)  # weighted_normal imports functions from localize by name.

    if "finger_weights" not in signature(localize.estimate_surface_frame).parameters:
        raise RuntimeError(f"{localize.__file__} 中的 estimate_surface_frame 缺少 finger_weights 参数")
    return localize, weighted_normal.demo_weights
