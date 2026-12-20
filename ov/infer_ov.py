"""Local B580 inference with the two supported Unlimited-SVG profiles."""
import argparse
from pathlib import Path
import sys
import time
from time import perf_counter as clock

from decoder_runtime import DEFAULT_LIMIT, ROOT, Engine as Decoder, write_json

PROFILES = ("merged_fp16", "merged_int8")
DEFAULT_PROFILE = "merged_fp16"


class Engine(Decoder):
    def __init__(self, profile: str = DEFAULT_PROFILE):
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile {profile!r}, expected one of {tuple(PROFILES)}")
        super().__init__(profile)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--run", default=time.strftime("ov-%Y%m%d-%H%M%S"))
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE, help="merged_fp16 (default) or merged_int8 with FP16 KV cache")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 30000 or not args.run.replace("-", "").replace("_", "").isalnum():
        parser.error("Invalid limit or run name")
    start = clock()
    engine = Engine(args.profile)
    folder = ROOT / "outputs" / args.run
    if folder.exists():
        parser.error(f"Choose a new run name. Already exists: {folder}")
    first, caches = engine.prefill(args.images, folder, args.debug)
    engine.req = engine.compile("decoder")
    ok = True
    for p in args.images:
        ok &= engine.generate(p, folder / p.stem, first[p], caches[p], args.limit)
    write_json(folder / "timing.json", dict(wall=clock()-start, compilation=engine.compilation))
    assert "torch" not in sys.modules
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
