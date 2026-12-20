"""Export the reviewed DeepEncoder with bounded attention workspace."""
import importlib.util
import sys
import tempfile
from pathlib import Path

import openvino as ov
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from infer_hf import MODEL, check_snapshot, patch_encoder

DEST = ROOT / "artifacts/full"


def encoder():
    check_snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "deepencoder.py"
        path.write_text(patch_encoder((MODEL / path.name).read_text(encoding="utf-8")), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("deepencoder", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class ClipProject(torch.nn.Module):
    def __init__(self, clip, w, b):
        super().__init__()
        self.clip = clip
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, sam):
        clip = self.clip(sam, sam)
        merged = torch.cat((clip[:, 1:], sam.flatten(2).transpose(1, 2)), -1)
        return torch.nn.functional.linear(merged, self.weight, self.bias), clip


@torch.no_grad()
def main():
    mod = encoder()
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    with safe_open(next(MODEL.glob("*.safetensors")), framework="pt") as f:
        for name, prefix, shape in (("clip", "model.vision_model.", (1, 1024, 32, 32)),
                                    ("sam", "model.sam_model.", (1, 3, 2048, 2048))):
            if len(sys.argv) > 1 and name not in sys.argv[1:]:
                continue
            module = mod.build_sam_vit_b() if name == "sam" else mod.build_clip_l()
            state = {k[len(prefix):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefix)}
            missing, extra = module.load_state_dict(state, strict=False)
            assert not extra and set(missing) <= {"embeddings.position_ids"}, (missing, extra)
            del state
            if name == "clip":
                module = ClipProject(module, f.get_tensor("model.projector.layers.weight").float(),
                                    f.get_tensor("model.projector.layers.bias").float())
            print("Tracing", name)
            trace = torch.jit.trace(module.eval(), torch.zeros(shape), check_trace=False)
            graph = ov.convert_model(trace, input=[list(shape)])
            print(name, [str(p.partial_shape) for p in graph.outputs])
            ov.save_model(graph, DEST / (name + ".xml"))
            del module, graph, trace


if __name__ == "__main__":
    main()
