"""Export the two stateful inference graphs and the reference RoPE tables."""
from pathlib import Path
import gc
import shutil

import numpy as np
import openvino as ov

from decoder_runtime import ROOT, make_decoder, rope
from infer_ov import PROFILES


def main():
    dest = ROOT / "artifacts/rust"
    dest.mkdir(parents=True, exist_ok=True)
    for profile in PROFILES:
        core = ov.Core()
        model = make_decoder(core, profile)
        ov.serialize(model, dest / (profile + ".xml"))
        del model, core
        gc.collect()
    for name in ("gate_fp16.xml", "gate_int8.xml", "gate.cl", "routed.cl"):
        shutil.copyfile(Path(__file__).with_name(name), dest / name)
    cos, sin = rope()
    np.save(dest / "cos.npy", cos)
    np.save(dest / "sin.npy", sin)


if __name__ == "__main__":
    main()
