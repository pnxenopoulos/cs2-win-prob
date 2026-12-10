"""Prepare model inputs for whole-series round-win experiments."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

from cs_win_prob import data_preparation, postplant
from cs_win_prob.data_preparation import demo_metadata, sha256_file
from cs_win_prob.postplant import recording_states


def prepare(path, *, output, extractor, nav_dir, seed, signature, excluded):
    digest = sha256_file(path)
    if digest in excluded:
        print(f"Excluded {path.name} ({digest})", flush=True)
        return
    destination = output / f"{digest}.parquet"
    if (
        destination.is_file()
        and pl.read_parquet_metadata(destination).get("recipe") == signature
    ):
        return
    try:
        states = recording_states(path, digest, extractor, nav_dir, seed)
    except Exception as exc:
        raise RuntimeError(f"Could not prepare {path}: {exc}") from exc
    if states.is_empty():
        raise ValueError(f"no playable states in {path}")
    metadata = {**demo_metadata(path, digest), "recipe": signature}
    with NamedTemporaryFile(dir=output, delete=False) as f:
        tmp = Path(f.name)
    try:
        states.write_parquet(tmp, metadata=metadata)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--extractor", type=Path, required=True)
    p.add_argument("--nav-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--exclude-sha256",
        action="append",
        default=[],
        help="Skip this exact recording",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    paths = sorted(
        {
            demo
            for item in args.inputs
            for demo in (item.rglob("*.dem") if item.is_dir() else [item])
        }
    )
    if not args.nav_dir.is_dir():
        p.error("navigation directory does not exist")
    if not paths:
        p.error("no .dem files found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    components = [
        str(args.seed),
        version("awpy"),
        sha256_file(args.extractor),
        sha256_file(Path(postplant.__file__)),
        sha256_file(Path(data_preparation.__file__)),
    ]
    components.extend(
        f"{nav.name}:{sha256_file(nav)}" for nav in sorted(args.nav_dir.glob("*.nav"))
    )
    job = partial(
        prepare,
        output=args.output_dir,
        excluded=set(args.exclude_sha256),
        extractor=args.extractor.resolve(),
        nav_dir=args.nav_dir,
        seed=args.seed,
        signature=sha256("|".join(components).encode()).hexdigest(),
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(job, paths), 1):
            if i % 10 == 0 or i == len(paths):
                print(f"{i}/{len(paths)} recordings", flush=True)


if __name__ == "__main__":
    main()
