"""The car: single-track model identified on the real UNICORN car, with its parameter files."""
from .single_track import DEFAULT_PARAMS, PARAMS_DIR, SingleTrackModel

TIRE_SETS = ("normal", "slick", "taped")

__all__ = ["SingleTrackModel", "DEFAULT_PARAMS", "PARAMS_DIR", "TIRE_SETS"]
