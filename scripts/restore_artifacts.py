"""Download, verify and restore the archived Tiny3D research artifacts."""
import argparse
import hashlib
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/donxygo/Tiny3D/releases/download/ubuntu-recovery-v1/"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(name, directory):
    path = directory / name
    partial = path.with_suffix(path.suffix + ".part")
    print("Downloading", name, flush=True)
    urllib.request.urlretrieve(BASE + name, partial)
    partial.replace(path)
    return path


def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    target_root = destination.resolve()
    with tarfile.open(archive, "r:gz") as source:
        members = source.getmembers()
        for member in members:
            target = (target_root / member.name).resolve()
            if not target.is_relative_to(target_root) or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe archive entry: " + member.name)
            if member.isfile() and target.exists():
                # Restoring must not overwrite subsequent research edits.
                archived = source.extractfile(member)
                digest = hashlib.sha256()
                for block in iter(lambda: archived.read(1024 * 1024), b""):
                    digest.update(block)
                if sha256(target) != digest.hexdigest():
                    raise FileExistsError("Refusing to overwrite modified file: " + str(target))
        for member in members:
            target = target_root / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as src, target.open("wb") as dst:
                    for block in iter(lambda: src.read(1024 * 1024), b""):
                        dst.write(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "work/recovery-downloads")
    args = parser.parse_args()
    directory = args.assets_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    sums = ROOT / "docs/release-SHA256SUMS"
    entries = [line.split() for line in sums.read_text().splitlines() if line.strip()]
    archives = []
    for expected, name in entries:
        path = directory / name
        if not path.exists() or sha256(path) != expected:
            path = download(name, directory)
        if sha256(path) != expected:
            raise ValueError("Checksum mismatch: " + name)
        archives.append((name, path))
        print("Verified", name, flush=True)
    # Validate every download before extracting anything.
    for name, path in archives:
        destination = ROOT / "work/original-ubuntu" if "research-snapshot" in name else ROOT
        extract(path, destination)
        print("Restored", name, flush=True)
    print("Artifacts restored. Dataset and environment setup are separate; see docs/RESTORE.md.")


if __name__ == "__main__":
    main()
