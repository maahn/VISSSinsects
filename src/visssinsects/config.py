"""Read insect settings on top of a standard VISSSlib site configuration."""

import os

import yaml
from VISSSlib import tools

# relative paths in the insect yaml (e.g. ancillary data) are resolved against the repo root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def readSettings(fname):
    """
    Read an insect settings file.

    The file names a standard VISSSlib site yaml in ``base``, which is read with
    ``VISSSlib.tools.readSettings``. Keys in ``override`` replace top-level VISSSlib
    settings (output paths). The ``insects`` section is attached as ``config.insects``
    and is not passed to VISSSlib, so VISSSlib does not warn about unknown keys.

    Parameters
    ----------
    fname : str
        Path to the insect yaml file.

    Returns
    -------
    addict.Dict
        VISSSlib configuration with an additional ``insects`` section.
    """
    with open(fname) as f:
        settings = yaml.safe_load(f)

    config = tools.readSettings(settings["base"])
    _deepUpdate(config, settings.get("override") or {})

    insects = settings.get("insects") or {}
    for key, path in (insects.get("ancillary") or {}).items():
        if isinstance(path, str) and not os.path.isabs(path):
            insects["ancillary"][key] = os.path.join(REPO_ROOT, path)
    # same dict type as the VISSSlib config, so that config.insects.level0... works
    config["insects"] = type(config)(insects)
    config["insectSettingsFile"] = os.path.abspath(fname)
    if (insects.get("rotation") or {}).get("use", False):
        from .rotation import readEstimates

        # daily camera alignment estimated from the insects (visssinsects.rotation)
        for time, est in readEstimates(config).items():
            config["rotate"][time] = type(config)(est)
    return config


def _deepUpdate(config, override):
    """Update nested settings in place; dicts are merged, everything else replaced."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            _deepUpdate(config[key], value)
        else:
            config[key] = value
