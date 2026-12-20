"""Local Unlimited-SVG reference inference on Intel Arc."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/baidu"
SNAPSHOT = json.loads(Path(__file__).with_name("snapshot.json").read_text())
PROMPT = "<image> SVG:"


@dataclass(frozen=True)
class Placement:
    width: int
    height: int
    x: int
    y: int


def prepare(image: Image.Image) -> tuple[Image.Image, Placement]:
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    fit = ImageOps.contain(rgb, (2048, 2048), Image.Resampling.BICUBIC)
    x, y = (round((2048 - dim) / 2) for dim in fit.size)
    out = Image.new("RGB", (2048, 2048), (127, 127, 127))
    out.paste(fit, (x, y))
    return out, Placement(*fit.size, x, y)


def extract_svg(raw: str) -> str:
    match = re.search(r"<svg\b.*?</svg>", raw, re.S)
    if not match:
        raise ValueError("Incomplete SVG")
    svg = match.group()
    try:
        root = ElementTree.fromstring(svg, forbid_dtd=True)
    except ParseError as exc:
        raise ValueError(f"Malformed SVG: {exc}") from exc
    for node in root.iter():
        if node.tag.split("}")[-1].lower() in {"script", "image", "foreignobject", "style"}:
            raise ValueError(f"Unsupported SVG element {node.tag}")
        for key, value in node.attrib.items():
            name = key.split("}")[-1].lower()
            if name.startswith("on") or (name == "href" and not value.startswith("#")):
                raise ValueError(f"Unsupported attribute {key}")
            if re.search(r"url\((?!#)", value, re.I):
                raise ValueError("External reference")
    return svg


def check_snapshot() -> None:
    for name, expected in SNAPSHOT["sha256"].items():
        with (MODEL / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Snapshot checksum mismatch: {name}")


def patch_encoder(code: str) -> str:
    # Bound the 128x128 global attention bias by slicing query rows.
    a = code.index("            attn_bias = (rel_h + rel_w)")
    b = code.index("        else:", a)
    code = code[:a] + """            chunks = []
            for row in range(0, H, 16):
                span = slice(row*W, (row+16)*W)
                bias = (rel_h[:, :, span] + rel_w[:, :, span]).flatten(3)
                query = q[:, :, span]
                chunks.append(F.scaled_dot_product_attention(query, k, v, attn_mask=bias))
            x = torch.cat(chunks, dim=2)
""" + code[b:]
    return code


def load_model(device: Any, dtype: Any) -> tuple[Any, Any]:
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    check_snapshot()
    # Make a private package for the reviewed source only. Never edit the snapshot.
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "baidu_xpu"
        package.mkdir()
        (package / "__init__.py").touch()
        for name in SNAPSHOT["sha256"]:
            if not name.endswith(".py"):
                continue
            code = (MODEL / name).read_text(encoding="utf-8")
            if name == "deepencoder.py":
                code = patch_encoder(code)
            if name == "modeling_unlimitedsvg.py":
                code = code.replace(".cuda()", ".to(self.device)")
                code = code.replace('torch.autocast("cuda", dtype=torch.bfloat16)',
                                    "torch.autocast(self.device.type, dtype=self.dtype)")
                code = code.replace(".to(torch.bfloat16)", ".to(self.dtype)")
                code = code.replace("self.disable_torch_init()", "pass")
                code = "import ast\n" + code.replace("eval(", "ast.literal_eval(")
                # Only the last logit is consumed in greedy decoding.
                code = code.replace("self.lm_head(hidden_states)",
                                    "self.lm_head(hidden_states[:, -1:, :])")
                code = code.replace("print('NO PATCHES')", "torch.xpu.empty_cache()")
            (package / name).write_text(code, encoding="utf-8")
        sys.path.insert(0, tmp)
        try:
            from baidu_xpu.modeling_unlimitedsvg import UnlimitedSVGForCausalLM
        finally:
            sys.path.pop(0)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        weights = MODEL / "model-00001-of-000001.safetensors"
        with safe_open(weights, framework="pt", device="cpu") as f:
            missing_metadata = f.metadata() is None
        options = {"low_cpu_mem_usage": not missing_metadata}
        if missing_metadata:
            options["state_dict"] = load_file(weights)
        model = UnlimitedSVGForCausalLM.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True,
            torch_dtype=dtype, attn_implementation="eager", **options
        )
        # This non-learned CLIP buffer is absent from the Baidu checkpoint.
        positions = model.model.vision_model.embeddings.position_ids
        if not torch.equal(positions, torch.arange(positions.numel()).view_as(positions)):
            raise RuntimeError("Unexpected CLIP position IDs")
        return model.eval().to(device), tokenizer


def infer(model: Any, tokenizer: Any, source: Path, out: Path, limit: int) -> bool:
    import torch

    out.mkdir(parents=True, exist_ok=False)
    prepared = out / "input.png"
    with Image.open(source) as image:
        canvas, placement = prepare(image)
    canvas.save(prepared)
    generate = model.generate
    tokens = {}

    class Progress:
        count = -1

        def put(self, ids: Any) -> None:
            self.count += 1
            if self.count == 1 or self.count % 128 == 0:
                print(self.count, "tokens", round(time.perf_counter() - start, 2), "s", flush=True)

        def end(self) -> None:
            pass

    params = dict(do_sample=False, no_repeat_ngram_size=0, repetition_penalty=1,
                  use_cache=True, max_new_tokens=limit)

    def capture(ids: Any, **kwargs: Any) -> Any:
        kwargs.pop("temperature", None)
        params["max_new_tokens"] = min(limit, 30000, 32768 - ids.shape[1])
        kwargs.update(params)
        result = generate(ids, **kwargs, streamer=Progress(),
                          attention_mask=torch.ones_like(ids), pad_token_id=tokenizer.pad_token_id)
        tokens["prefix"] = ids[0].tolist()
        tokens["output"] = result[0, ids.shape[1]:].tolist()
        return result

    torch.xpu.synchronize()
    torch.xpu.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), patch.object(model, "generate", capture):
        raw = model.infer(tokenizer, prompt=PROMPT, image_file=str(prepared),
                          output_path=str(out), base_size=2048, image_size=2048,
                          crop_mode=False, eval_mode=True)
    torch.xpu.synchronize()
    elapsed = time.perf_counter() - start
    (out / "raw.txt").write_text(raw, encoding="utf-8")
    (out / "tokens.json").write_text(json.dumps(tokens))
    answer = tokens["output"]
    report = dict(source=source.name, revision=SNAPSHOT["revision"],
                  device=torch.xpu.get_device_name(model.device), dtype=str(model.dtype),
                  placement=asdict(placement), prompt=PROMPT, parameters=params,
                  seconds=elapsed, peak_allocated_bytes=torch.xpu.max_memory_allocated(),
                  prefix_length=len(tokens["prefix"]), generated=len(answer),
                  stop="eos" if answer[-1] == tokenizer.eos_token_id else "limit",
                  versions={p: version(p) for p in ("torch", "torchvision", "transformers",
                                                      "tokenizers", "pillow", "safetensors")})
    try:
        svg = extract_svg(raw)
    except ValueError as exc:
        report["error"] = str(exc)
    else:
        (out / "output.svg").write_text(svg, encoding="utf-8")
    (out / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report, flush=True)
    return "error" not in report


def main() -> int:
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--run", default=time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.limit < 1 or not re.fullmatch(r"[\w-]+", args.run):
        parser.error("Use a positive limit and a simple run name")
    cards = [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())]
    print(torch.__version__, cards, flush=True)
    index = next((i for i, card in enumerate(cards) if "B580" in card), None)
    if index is None:
        raise RuntimeError("Intel Arc B580 unavailable on XPU")
    torch.xpu.set_device(index)
    device = torch.device("xpu", index)
    dtype = torch.bfloat16
    x = torch.ones((32, 32), device=device, dtype=dtype)
    print("BF16 matmul:", (x @ x)[0, 0].item(), flush=True)
    try:
        model, tokenizer = load_model(device, dtype)
    except Exception as exc:
        raise RuntimeError(f"Loading {MODEL} on {device} failed") from exc
    ok = True
    for path in args.images:
        print("Processing", path, flush=True)
        try:
            out = ROOT / "outputs" / args.run / path.stem
            ok &= infer(model, tokenizer, path, out, args.limit)
        except Exception as exc:
            raise RuntimeError(f"Inference failed: {path} on {device}") from exc
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
