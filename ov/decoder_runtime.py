"""Local Unlimited-SVG using OpenVINO only. No torch imports or reference inputs."""

import json
import sys

from dataclasses import asdict
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import openvino as ov
import openvino.passes as passes
from PIL import Image
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from infer_hf import prepare, extract_svg, SNAPSHOT

IR = ROOT / "artifacts/full"
N = 1060
LAYERS = 12
PROFILES = ("fp16", "int8", "q8_0", "int4", "mixed")
DEFAULT_LIMIT = 30000
LONG = ("long_fp16", "long_int8", "control_int8", "time_fp16", "time_int8")
MERGED = ("merged_fp16","merged_int8") + LONG
FAST = ("fast_fp16","fast_int8") + MERGED
GATED = ("gate_fp16", "gate_int8", "gate_xmx") + FAST
FUSED = ("fused_fp16", "fused_int8", "fused_int4") + GATED
ALL_PROFILES = PROFILES + tuple("native_" + p for p in PROFILES[1:]) + ("w8a8",) + FUSED


def rope() -> tuple[np.ndarray, np.ndarray]:
    freqs = np.float32(10000) ** (-np.arange(64, dtype=np.float32) / 64)
    phase = np.arange(32768, dtype=np.float32)[:, None] * np.tile(freqs, 2)
    return np.cos(phase), np.sin(phase)


def layer_path(name: str, profile: str) -> Path:
    if profile not in ALL_PROFILES:
        raise ValueError(f"Unknown profile {profile}")
    if profile in LONG:
        profile = profile.split("_",1)[1]
    profile = profile.removeprefix("fast_").removeprefix("merged_")
    profile = "int8" if profile == "gate_xmx" else profile.removeprefix("fused_").removeprefix("gate_")
    if profile == "w8a8" and name.startswith("prefix"):
        return IR / (name + ".xml")
    if profile != "fp16" and name.startswith(("prefix", "decode")) and name not in ("prefix0", "decode0"):
        native = profile.startswith("native_") and name.startswith("decode")
        profile = profile.removeprefix("native_")
        if profile == "mixed":
            profile = "int8" if name in ("prefix1", "prefix11", "decode1", "decode11") else "int4"
        if native:
            profile = "native_" + profile
        return ROOT / "artifacts" / profile / (name + ".xml")
    return IR / (name + ".xml")


def make_decoder(core: ov.Core, profile: str = "fp16") -> ov.Model:
    # Stitch the explicit KV layer IRs without duplicating weights on disk.
    params, outputs, pairs = [], [], {}
    if profile in FUSED:
        from routed import configure, fuse
        mode = ("gate_" + profile.split("_",1)[1] if profile in GATED
                else profile.removeprefix("fused_"))
        configure(core, mode)
    prefixes = []
    if profile == "long_int8":
        from probe_kv import indirect
        beam = ov.opset16.parameter([1],np.int32,name="beam_idx")
    for i in range(LAYERS):
        m = core.read_model(layer_path(f"decode{i}", profile))
        if i and profile in FUSED:
            fuse(m, mode)
        if profile == "fast_int8":
            from fast_decode import optimize_layer
            optimize_layer(m)
        if profile in MERGED:
            from fast_decode import combine_layer
            combine_layer(m,profile.endswith("_int8"))
        if profile == "long_int8":
            prefixes.extend(indirect(m,beam))
        if profile.startswith("time_"):
            from probe_kv import time_major
            time_major(m)
        if i == 0:
            params.extend(m.get_parameters()[:3])
        else:
            for j, src in enumerate((hidden, params[1].output(0), params[2].output(0))):
                m.input(j).replace(src)
        for j, kind in enumerate(("k", "v")):
            key = kind + str(i)
            param = m.get_parameters()[3+j]
            param.output(0).set_names({key})
            result = m.get_results()[1+j]
            result.input_value(0).set_names({"new_" + key})
            result.output(0).set_names({"new_" + key})
            pairs[key] = "new_" + key
            params.append(param)
            outputs.append(result)
        hidden = m.get_results()[0].input_value(0)
    head = core.read_model(IR / "head.xml")
    head.input(0).replace(hidden)
    results = head.get_results()
    if profile in FAST:
        from fast_decode import greedy_head
        results = greedy_head(head,profile.endswith("_int8"))
    if prefixes:
        params.extend([beam,*prefixes])
    model = ov.Model(results + outputs, params, "UnlimitedSVG")
    manager = passes.Manager()
    manager.register_pass(passes.MakeStateful(pairs))
    manager.run_passes(model)
    return model


def write_json(path: Path, data: dict):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class Engine:
    def __init__(self, profile="fp16"):
        self.profile = profile
        self.core = ov.Core()
        self.device = next(d for d in self.core.available_devices if d.startswith("GPU") and
                           "B580" in self.core.get_property(d, "FULL_DEVICE_NAME"))
        self.card = self.core.get_property(self.device, "FULL_DEVICE_NAME")
        self.embed = np.load(IR / "embed_tokens.weight.npy", mmap_mode="r")
        self.newline = np.load(IR / "image_newline.npy")
        self.sep = np.load(IR / "view_seperator.npy")
        self.cos, self.sin = rope()
        self.tokenizer = Tokenizer.from_file(str(IR / "tokenizer.json"))
        self.prefix = [0] + [128815] * 1057 + self.tokenizer.encode(" SVG:", add_special_tokens=False).ids
        assert len(self.prefix) == N, self.prefix[-5:]
        self.compilation = {}
        print(ov.__version__, self.device, self.card)

    def compile(self, name):
        start = clock()
        source = make_decoder(self.core, self.profile) if name == "decoder" else str(layer_path(name, self.profile))
        cfg = {"INFERENCE_PRECISION_HINT": "f16"}
        if name == "decoder" and self.profile == "long_int8":
            cfg["KV_CACHE_PRECISION"] = "i8"
        model = self.core.compile_model(source, self.device, cfg)
        assert model.get_property("EXECUTION_DEVICES") == [self.device]
        if name == "decoder" and self.profile in FUSED:
            runtime = model.get_runtime_model()
            kernels = [n.get_rt_info()["primitiveType"].value.split("__")[0]
                       for n in runtime.get_ordered_ops()]
            expected = ({"xgate":11, "xdown":11} if self.profile == "gate_xmx" else
                        {"gate":11, "routed":11} if self.profile in GATED else {"routed":33})
            counts = {key:kernels.count(key) for key in expected}
            if counts != expected:
                raise RuntimeError(f"{self.card}: expected {expected}, got {counts}")
            print("Fused kernels", counts)
            if self.profile == "long_int8":
                compressed = [n for n in runtime.get_ordered_ops()
                              if n.get_rt_info()["layerType"].value == "kv_cache"
                              and n.output(0).element_type == ov.Type.i8]
                if len(compressed) != 24:
                    raise RuntimeError(f"Expected 24 compressed KV buffers, found {len(compressed)}")
                print("INT8 KV buffers",len(compressed))
        if name == "decoder" and self.profile in FAST:
            request = model.create_infer_request()
            self.step_inputs = [request.get_input_tensor(i).data for i in range(3)]
            self.compilation[name] = clock() - start
            print("Compiled", name, round(self.compilation[name], 2))
            return request
        self.compilation[name] = clock() - start
        print("Compiled", name, round(self.compilation[name], 2))
        return model.create_infer_request()

    def assemble(self, features):
        grid = features.reshape(32, 32, 1280)
        rows = np.concatenate((grid, np.broadcast_to(self.newline, (32, 1, 1280))), axis=1)
        return np.vstack((self.embed[0], rows.reshape(-1, 1280), self.sep, self.embed[self.prefix[-2:]]))

    def prefill(self, paths: list[Path], folder: Path, debug: bool):
        # Stream prefix weights once across the batch. Keep each initial cache separate.
        values, timings, placements, caches = {}, {}, {}, {}
        for path in paths:
            dst = folder / path.stem
            dst.mkdir(exist_ok=False, parents=True)
            with Image.open(path) as src:
                image, placement = prepare(src)
            image.save(dst / "input.png")
            placements[path] = asdict(placement)
            pixels = np.asarray(image, dtype=np.float32) / 255.0
            values[path] = np.ascontiguousarray((pixels * 2 - 1).transpose(2, 0, 1)[None])
            timings[path], caches[path] = {}, {}
        for name in ["sam", "clip", *[f"prefix{i}" for i in range(LAYERS)], "head"]:
            req = self.compile(name)
            for path in paths:
                x = values[path]
                dst = folder / path.stem
                start = clock()
                if name.startswith("prefix"):
                    idx = name[6:]
                    out = req.infer([x, self.cos[:N], self.sin[:N]])
                    for kind in ("k", "v"):
                        caches[path][kind + idx] = out[kind]
                    y = out["y"]
                elif name == "head":
                    y = req.infer([x[-1:]])[0]
                else:
                    out = req.infer([x])
                    y = self.assemble(out[0]) if name == "clip" else out[0]
                timings[path][name] = clock() - start
                if not np.isfinite(y).all():
                    raise ValueError(f"{path}: nonfinite {name}")
                if debug:
                    if name == "clip":
                        np.save(dst / "clip.npy", out[1])
                        np.save(dst / "vision.npy", out[0])
                    else:
                        np.save(dst / (name + ".npy"), y)
                if name == "head":
                    print(path.name, "first token", y.argmax(), y.max())
                values[path] = y
            del req
        for path in paths:
            dst = folder / path.stem
            write_json(dst / "prefix.json", dict(timings=timings[path], placement=placements[path]))
            if debug:
                np.savez(dst / "cache.npz", **caches[path])
        return values, caches

    def reset(self, cache):
        self.req.reset_state()
        if self.profile == "long_int8":
            self.req.get_input_tensor(3).data[:] = 0
            for idx in range(24):
                key = "kv"[idx%2] + str(idx//2)
                self.req.set_input_tensor(4+idx,ov.Tensor(cache[key]))
            self.pending_prefix = True
            return
        states = self.req.query_state()
        assert len(states) == 24
        for s in states:
            key = s.name.split("new_")[0]
            value = cache[key]
            if self.profile.startswith("time_"):
                value = np.ascontiguousarray(value.transpose(0,2,1,3))
            s.state = ov.Tensor(value)

    def step(self, token: int, pos: int):
        if self.profile in FAST and hasattr(self, "step_inputs"):
            x, cos, sin = self.step_inputs
            x[:] = self.embed[token]
            cos[:] = self.cos[pos]
            sin[:] = self.sin[pos]
            result = self.req.infer(share_outputs=True)
            if self.profile == "long_int8" and self.pending_prefix:
                for idx in range(24):
                    self.req.set_input_tensor(4+idx,ov.Tensor(ov.Type.f16,[1,10,0,128]))
                self.pending_prefix = False
            return np.array([result[0].item(),result[1].item()])
        x = self.embed[token:token+1].astype(np.float32)
        result = self.req.infer([x, self.cos[pos:pos+1], self.sin[pos:pos+1]], share_outputs=True)
        if self.profile in FAST:
            return np.array([result[0].item(),result[1].item()])
        return result[0]

    def pick(self, scores):
        if self.profile in FAST:
            return int(scores[1]), scores[0]
        token = int(scores.argmax())
        return token, scores[0,token]

    def generate(self, path, dst, first, cache, limit, quiet=False):
        info = json.loads((dst / "prefix.json").read_text())
        start = clock()
        self.reset(cache)
        ids = [int(first.argmax())]
        t512 = None
        checkpoints = {}
        begin_decode = clock()
        while ids[-1] != 1 and len(ids) < limit:
            scores = self.step(ids[-1], N + len(ids) - 1)
            token, score = self.pick(scores)
            if not np.isfinite(score):
                raise ValueError(f"Nonfinite logits at {len(ids)}")
            ids.append(token)
            if len(ids) == 513:
                t512 = clock() - begin_decode
            if (len(ids)-1) % 512 == 0:
                checkpoints[len(ids)-1] = clock() - begin_decode
            if not quiet and (len(ids) % 256 == 0 or len(ids) == 16):
                print(path.name, len(ids), round(clock()-start, 2), self.tokenizer.decode(ids[-12:]))
        elapsed = clock() - start
        raw = self.tokenizer.decode(ids, skip_special_tokens=False).removesuffix("<｜end▁of▁sentence｜>").strip()
        (dst / "raw.txt").write_text(raw, encoding="utf-8")
        write_json(dst / "tokens.json", dict(prefix=self.prefix, output=ids))
        info.update(source=path.name, device=self.card, openvino=ov.__version__, revision=SNAPSHOT["revision"],
                    generated=len(ids), stop="eos" if ids[-1] == 1 else "limit",
                    decode_seconds=elapsed, seconds=sum(info["timings"].values()) + elapsed,
                    max_new_tokens=limit, do_sample=False, precision="FP16",
                    expert_weights=self.profile, first512_seconds=t512, checkpoints=checkpoints,
                    kv_precision="i8" if self.profile == "long_int8" else "f16")
        try:
            svg = extract_svg(raw)
        except ValueError as exc:
            info["error"] = str(exc)
        else:
            (dst / "output.svg").write_text(svg, encoding="utf-8")
        write_json(dst / "run.json", info)
        print(path.name, len(ids), info["seconds"], info.get("error", info["stop"]))
        return "error" not in info
