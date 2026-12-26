"""Validate a dependency-free Music Core wheel in an empty staging directory."""
import hashlib
import json
import re
import stat
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile


def require(condition):
    if not condition:
        raise ValueError("Unsupported Music Core package")


def unpack(root, version, digest):
    wheel = root / "payload.whl"
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == digest)
    info = f"music_core-{version}.dist-info/"
    with ZipFile(wheel) as archive:
        entries = archive.infolist()
        require(len(entries) <= 4096 and sum(x.file_size for x in entries) <= 32 * 1024**2)
        seen = set()
        for x in entries:
            name = x.filename
            require(name.casefold() not in seen and x.orig_filename == name)
            seen.add(name.casefold())
            require(not stat.S_ISLNK(x.external_attr >> 16))
            if name.startswith(info):
                continue
            require(re.fullmatch(r"music_core/(?:[a-zA-Z_0-9]+\.py|data/(?:[\w-]+/)*[\w.-]+\.(?:json|md))", name, re.ASCII))
            require(all(p.split(".")[0].upper() not in {"CON", "AUX", "PRN", "NUL", *{k + str(i) for k in ("COM","LPT") for i in range(10)}} for p in name.split("/")))
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(archive.read(x))
        meta = BytesParser().parsebytes(archive.read(info + "METADATA"))
        require(meta["Name"].lower().replace("_", "-") == "music-core" and meta["Version"] == version)
        require(not meta.get_all("Requires-Dist") and (root / "music_core/__init__.py").is_file())
        manifest = json.loads((root / "music_core/data/manifest.json").read_text(encoding="utf-8"))
        require(manifest["product"] == "music-core" and manifest["distribution_version"] == version)
    wheel.unlink()


if __name__ == "__main__":
    unpack(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
