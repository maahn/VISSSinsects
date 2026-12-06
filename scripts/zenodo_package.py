"""
Build the data package for the Zenodo upload.

Usage: ``python scripts/zenodo_package.py config/auwald_insects.yaml OUTDIR``

All input paths come from the settings file. The archives unpack into
``data/zenodo/`` of the repository, where ``auwald_insects_zenodo.yaml`` points to.
The content is described in ``scripts/zenodo_README.md``.
"""

import argparse
import hashlib
import os
import shutil
import tarfile
from pathlib import Path

import yaml

from visssinsects import config as cfgModule, paths, rotation

ROOT = Path(__file__).resolve().parents[1]
TARGET = "data/zenodo"  # where the archives are unpacked, relative to the repository


def _anonymous(info):
    """Do not store the local user and group in the archive."""
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def archive(out, name, members):
    """Write ``name`` with the files ``members`` [(source, name in the archive)]."""
    with tarfile.open(out / name, "w:gz", compresslevel=6) as tar:
        for source, arcname in members:
            tar.add(source, arcname=str(arcname), filter=_anonymous)
    print(f"wrote {name}: {len(members)} files")


def zenodoSettings(settings):
    """Insect settings that point to the unpacked package."""
    out = dict(settings)
    out["base"] = f"{TARGET}/{Path(settings['base']).name}"
    override = dict(settings["override"])
    for key in ("pathOut", "pathTmp", "pathQuicklooks"):
        override[key] = f"{TARGET}/{{level}}"
    out["override"] = override
    insects = dict(settings["insects"])
    insects["ancillary"] = {
        key: f"{TARGET}/{Path(value).name}" if isinstance(value, str) else value
        for key, value in insects["ancillary"].items()
    }
    analysis = dict(insects["analysis"])
    reference = dict(analysis["frameLimitReference"])
    for key in ("insects", "intervals"):
        reference[key] = f"{TARGET}/{Path(reference[key]).name}"
    analysis["frameLimitReference"] = reference
    insects["analysis"] = analysis
    out["insects"] = insects
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="insect settings yaml")
    parser.add_argument("out", help="output directory")
    args = parser.parse_args()
    config = cfgModule.readSettings(args.config)
    with open(args.config) as f:
        settings = yaml.safe_load(f)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    start, end = (str(d) for d in config.insects.period)
    level3 = Path(paths.levelFile(config, "level3insects", "both", start)).parents[3]
    files = sorted(level3.rglob("*.nc"))
    members = [(f, Path("level3insects") / f.relative_to(level3)) for f in files]
    rotDir = Path(rotation.rotationDir(config))
    members += [
        (f, Path("rotation") / f.name)
        for f in sorted(rotDir.glob("rotation_*.yaml"))
        if start <= f.stem.rsplit("_", 1)[-1] <= end
    ]
    archive(out, "insects.tar.gz", members)

    ancillary = config.insects.ancillary
    for name, keys in (
        ("ancillary.tar.gz", ("malaise", "solarTimes")),
        ("weather_station.tar.gz", ("weather",)),
    ):
        archive(
            out, name, [(ancillary[k], os.path.basename(ancillary[k])) for k in keys]
        )

    reference = config.insects.analysis.frameLimitReference
    archive(
        out,
        "frame_limit_reference.tar.gz",
        [
            (reference[k], os.path.basename(reference[k]))
            for k in ("insects", "intervals")
        ],
    )

    zenodoYaml = out / "auwald_insects_zenodo.yaml"
    zenodoYaml.write_text(yaml.safe_dump(zenodoSettings(settings), sort_keys=False))
    archive(
        out,
        "settings.tar.gz",
        [
            (zenodoYaml, zenodoYaml.name),
            (args.config, Path(args.config).name),
            (settings["base"], Path(settings["base"]).name),
        ],
    )
    zenodoYaml.unlink()

    shutil.copyfile(ROOT / "scripts" / "zenodo_README.md", out / "README.md")
    with open(out / "SHA256SUMS", "w") as sums:
        for f in sorted(out.glob("*.tar.gz")) + [out / "README.md"]:
            with open(f, "rb") as data:
                sums.write(
                    f"{hashlib.file_digest(data, 'sha256').hexdigest()}  {f.name}\n"
                )


if __name__ == "__main__":
    main()
