"""Validate release archives before uploading them."""

import argparse
from email.parser import BytesParser
from pathlib import Path
import tarfile
import zipfile


def check_distribution(dist: Path) -> None:
    wheels = list(dist.glob("*.whl"))
    sources = list(dist.glob("*.tar.gz"))
    assert len(wheels) == len(sources) == 1, "Build into a fresh directory with one release"
    config = "cleaning_robots_gym/envs/common/defaults.py"
    with zipfile.ZipFile(wheels[0]) as archive:
        names = archive.namelist()
        assert config in names, "Wheel is missing the environment configuration"
        assert "cleaning_robots_gym/viewer.py" in names, "Wheel is missing the interactive viewer"
        assert "cleaning_robots_gym/utils/layouts.py" in names
        entry_name = next(name for name in names if name.endswith(".dist-info/entry_points.txt"))
        assert "cleaning-robots-viewer = cleaning_robots_gym.viewer:main" in archive.read(entry_name).decode()
        assert any(name.endswith("/licenses/LICENSE") for name in names)
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(archive.read(metadata_name))
        assert metadata["Name"] == "cleaning-robots-gym"
        assert metadata["License-Expression"] == "MIT"
        assert not any(name.startswith(("scripts/", "logs/")) for name in names)
        assert not any("__pycache__" in name or name.endswith(".pyc") for name in names)
    with tarfile.open(sources[0]) as archive:
        names = archive.getnames()
        root = names[0].split("/")[0]
        assert f"{root}/{config}" in names
        assert f"{root}/LICENSE" in names
        assert f"{root}/scripts/train.py" in names
        assert not any("/logs/" in name or "/__pycache__/" in name for name in names)
        assert not any("/docs/paper/" in name or "meeting_followup" in name for name in names)
    print(f"Release archives OK: {metadata['Name']} {metadata['Version']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, nargs="?", default=Path("dist"))
    check_distribution(parser.parse_args().dist)
