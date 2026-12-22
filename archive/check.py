"""Verify frozen source hashes and optionally replay the repository's numerical checks."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "archive" / "measurements.csv"
SIZES = {8, 16, 32, 64, 128, 256, 512}


def sources():
    seen = set()
    with INDEX.open(newline="") as f:
        for row in csv.DictReader(f):
            digest = row["sha256"]
            size = int(row["n"])
            path = ROOT / row["source"]
            if path.resolve() != path or not path.is_relative_to(ROOT) or path.suffix != ".c":
                raise ValueError(f"Invalid source path {path}")
            content = path.read_bytes()
            if size not in SIZES or digest in seen or hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Invalid or duplicate record for {path}")
            seen.add(digest)
            yield size, path, content
    if len(seen) != 129:
        raise ValueError(f"Expected 129 sources, found {len(seen)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true", help="compile each source and check its output")
    parser.add_argument("--size", type=int, choices=sorted(SIZES), help="restrict compilation to one size")
    parser.add_argument("--target", default="native", help="compiler architecture target")
    args = parser.parse_args()
    if args.size and not args.compile:
        parser.error("--size requires --compile")
    records = list(sources())
    print(f"Verified {len(records)} distinct sources", flush=True)
    if not args.compile:
        return
    sys.path.insert(0, str(ROOT))
    import bench

    for size, path, content in records:
        if args.size and size != args.size:
            continue
        with tempfile.TemporaryDirectory() as temp:
            # Each kernel needs its own library name even if the loader caches handles.
            name = "gemm_" + hashlib.sha256(content).hexdigest()[:16]
            lib = bench.compile_entry(name, content, Path(temp), args.target)
            bench.check(lib, size)
        print(f"PASS {size} {path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
