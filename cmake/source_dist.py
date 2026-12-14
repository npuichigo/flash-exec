"""Create a self-contained source ZIP from this checkout and the configured stdexec tree."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TREES = ("benchmarks", "cmake", "docs", "examples", "include", "src", "tests", "tools")
FILES = (".clang-format", "CMakeLists.txt", "LICENSE", "README.md")
EXTENSIONS = {".cmake", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".html", ".ids",
              ".in", ".md", ".py", ".svg", ".us"}


def project_files():
    if (ROOT / ".git").exists() and shutil.which("git"):
        # Do not distribute local test inputs or untracked tools from a checkout.
        output = subprocess.check_output(["git", "ls-files", "-z", "--", *FILES, *TREES], cwd=ROOT)
        paths = (ROOT / name for name in output.decode().split("\0") if name)
    else:
        # Also allow repacking a previously extracted source archive.
        paths = [ROOT / name for name in FILES if (ROOT / name).is_file()]
        for tree in TREES:
            paths.extend(p for p in (ROOT / tree).rglob("*") if p.is_file())
    for path in paths:
        if path.name in FILES or path.suffix in EXTENSIONS:
            yield path.relative_to(ROOT).as_posix(), path


def upstream_files(root):
    yield "third_party/stdexec/LICENSE.txt", root / "LICENSE.txt"
    for name in ("stdexec", "exec", "nvexec"):
        headers = root / "include" / name
        if not headers.is_dir():
            raise FileNotFoundError(headers)
        for path in headers.rglob("*"):
            if path.is_file() and path.suffix in EXTENSIONS:
                yield "third_party/stdexec/" + path.relative_to(root).as_posix(), path


def archive(upstream, output):
    files = dict(project_files())
    files.update(upstream_files(upstream))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        with ZipFile(path, "w") as bundle:
            def write(name, data):
                # Fixed times, permissions and ordering. Omit host UID, GID and paths.
                entry = ZipInfo("flash-exec/" + name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                bundle.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)

            manifest = []
            for name, source in sorted(files.items()):
                if source.is_symlink():
                    raise ValueError(f"cannot package symbolic link {name}")
                data = source.read_bytes()
                write(name, data)
                manifest.append(f"{sha256(data).hexdigest()}  {name}\n")
            write("SHA256SUMS", "".join(manifest).encode())
        path.replace(output)
    print(sha256(output.read_bytes()).hexdigest(), output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive(args.upstream, args.output)
