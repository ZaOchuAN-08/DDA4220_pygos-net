from .density import make_density_targets, points_to_density, sum_pool_density

__all__ = ["PenguinDataset", "density_tier", "make_density_targets", "points_to_density", "sum_pool_density"]


def __getattr__(name):
    if name in {"PenguinDataset", "density_tier"}:
        from . import dataset

        return getattr(dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
