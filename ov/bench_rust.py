"""Run the Python OpenVINO baseline in a dedicated process."""
import argparse
from pathlib import Path
from time import perf_counter as clock

from arc_memory import Monitor
from decoder_runtime import DEFAULT_LIMIT, ROOT, write_json
from infer_ov import Engine, PROFILES


class MeasuredEngine(Engine):
    def __init__(self, profile, monitor):
        self.monitor = monitor
        super().__init__(profile)

    def compile(self, name):
        self.monitor.stage = "compile_" + name
        req = super().compile(name)
        self.monitor.stage = name
        return req


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("images", nargs="*", type=Path)
    args = parser.parse_intermixed_args()
    paths = args.images or sorted((ROOT / "Data").glob("*.png"), key=lambda p: p.name)
    args.output.mkdir(parents=True, exist_ok=False)
    monitor = Monitor()
    try:
        start = clock()
        engine = MeasuredEngine(args.profile, monitor)
        first, caches = engine.prefill(paths, args.output, False)
        engine.req = engine.compile("decoder")
        for path in paths:
            monitor.stage = "decode_" + path.stem
            monitor.sample()
            engine.generate(path, args.output / path.stem, first[path], caches[path],
                            args.limit, quiet=True)
            monitor.sample()
        write_json(args.output / "timing.json", dict(wall=clock()-start,
                   compilation=engine.compilation, device=engine.card, profile=args.profile))
    finally:
        monitor.close()
        write_json(args.output / "memory.json", monitor.samples)


if __name__ == "__main__":
    main()
