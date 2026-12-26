import hashlib
import json
from pathlib import Path
import tarfile

expected = {}
for line in Path("MANIFEST.sha256").read_text().splitlines():
    sha, path = line.split("  ", 1)
    expected["package/" + path] = sha
with tarfile.open("dsh-soundcheck-1.1.1.tgz", "r:gz") as archive:
    members = archive.getmembers()
    if len(members) != len(expected) or set(archive.getnames()) != set(expected):
        raise ValueError("Unexpected package contents")
    for entry in members:
        if not entry.isfile() or hashlib.sha256(archive.extractfile(entry).read()).hexdigest() != expected[entry.name]:
            raise ValueError("Payload mismatch: " + entry.name)
    for path in ("package.json", "dsh-plugin.json", "ASSETS.manifest.json"):
        if json.load(archive.extractfile("package/" + path))["version"] != "1.1.1":
            raise ValueError("Release version mismatch")
    archive.extractall("unpacked", filter="data")
    print("Verified", len(expected), "files")
