"""Compare paired Python and Rust OpenVINO runs over the PNGs in Data."""
import argparse
import csv
from html import escape
from pathlib import Path
from statistics import median
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from compare_full import read, render, rgb, ssim
from decoder_runtime import ROOT, write_json
from infer_ov import PROFILES


def memory(samples, phase=None):
    rows = samples if phase is None else [r for r in samples if phase(r[1])]
    return [max((r[i] for r in rows), default=0) / 2**30 for i in (2, 3)]


def raster(folder, original, box):
    svg = folder / "output.svg"
    if not svg.exists():
        return None, None, None
    render(folder)
    raster = rgb(folder / "render.png", box)
    paths = len(ElementTree.parse(svg).findall(".//{*}path"))
    return ssim(original, raster), raster, paths


def row(profile, image, py, rs):
    a, b = read(py / "run.json"), read(rs / "run.json")
    ta, tb = read(py / "tokens.json"), read(rs / "tokens.json")
    prefix_len = next((i for i, (x, y) in enumerate(zip(ta["output"], tb["output"]))
                       if x != y), min(len(ta["output"]), len(tb["output"])))
    assert a["max_new_tokens"] == b["max_new_tokens"]
    assert a["device"] == b["device"] and a["openvino"] == b["openvino"]
    with Image.open(py / "input.png") as x, Image.open(rs / "input.png") as y:
        px = np.asarray(x).astype(np.int16)
        delta = np.abs(px - np.asarray(y))
    pos = a["placement"]
    x, y = pos["x"], pos["y"]
    box = tuple(round(v / 2) for v in (x, y, x + pos["width"], y + pos["height"]))
    original = rgb(py / "input.png", box)
    qa, ra, paths_a = raster(py, original, box)
    qb, rb, paths_b = raster(rs, original, box)
    pair = ssim(ra, rb) if ra is not None and rb is not None else None
    svg_equal = ((py / "output.svg").read_text(encoding="utf-8") ==
                 (rs / "output.svg").read_text(encoding="utf-8")) if pair is not None else None
    data = dict(profile=profile, image=image.name, same_placement=a["placement"] == b["placement"],
                different_channels=int(np.count_nonzero(delta)), max_channel_delta=int(delta.max()),
                same_prefix=ta["prefix"] == tb["prefix"], same_output=ta["output"] == tb["output"],
                matching_output_tokens=prefix_len, same_svg=svg_equal, pair_ssim=pair)
    historical = ROOT / "outputs/xpu3" / image.stem
    data.update(xpu_ssim=None, rust_xpu_pair_ssim=None)
    if rb is not None and (historical / "output.svg").is_file():
        data["xpu_ssim"], old, _ = raster(historical, original, box)
        data["rust_xpu_pair_ssim"] = ssim(rb, old)
    for label, run, score, paths in (("python", a, qa, paths_a), ("rust", b, qb, paths_b)):
        data.update({f"{label}_{key}": val for key, val in dict(
            prefill_seconds=sum(run["timings"].values()), decode_seconds=run["decode_seconds"],
            total_seconds=run["seconds"], tokens=run["generated"],
            first512_tps=512 / run["first512_seconds"] if run["first512_seconds"] else None,
            stop=run["stop"], ssim=score, paths=paths, error=run.get("error")).items()})
    return data


def gallery(run_dir, rows):
    cards = []
    for r in rows:
        stem = Path(r["image"]).stem
        profile = r["profile"]
        dirs = {lang: f"{lang}-{profile}/{stem}" for lang in ("python", "rust")}
        source = quote(dirs["python"] + "/input.png")
        figures = [f'<figure><img loading="lazy" src="{source}" alt="Подготовленный PNG">'
                   '<figcaption>Подготовленный PNG</figcaption></figure>']
        for lang in ("python", "rust"):
            directory = dirs[lang]
            label = "Python" if lang == "python" else "Rust"
            score = r[f"{lang}_ssim"]
            if score is None:
                reason = escape(r[f"{lang}_error"] or r[f"{lang}_stop"])
                figures.append(f"<figure><figcaption>{label} · {reason}</figcaption></figure>")
            else:
                png, svg = (quote(directory + "/" + n) for n in ("render.png", "output.svg"))
                figures.append(f'<figure><img loading="lazy" src="{png}" alt="{label}">'
                               f'<figcaption><a href="{svg}">{label} SVG</a> · SSIM {score:.4f}'
                               '</figcaption></figure>')
        cards.append(f"<section><h2>{escape(r['image'])} · {profile}</h2><div>"
                     + "".join(figures) + "</div></section>")
    (run_dir / "stage5.html").write_text(
        """<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Unlimited-SVG · Python и Rust на B580</title>
<style>
body{font:16px system-ui;margin:2rem;color:#1c2330;background:#f2f4f7}
section{padding:1rem;margin:1rem 0;background:white;border-radius:.5rem}
section div{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}
figure{margin:0}img{width:100%;height:auto;aspect-ratio:1;object-fit:contain;background:#fff}
h2{font-size:1.05rem;overflow-wrap:anywhere}
</style><h1>Unlimited-SVG · Python и Rust на B580</h1>""" + "".join(cards),
        encoding="utf-8")


def report(run_dir, report_dir):
    rows, summary = [], {}
    images = sorted((ROOT / "Data").glob("*.png"), key=lambda p: p.name)
    for profile in PROFILES:
        folders = {lang: run_dir / f"{lang}-{profile}" for lang in ("python", "rust")}
        paired = [row(profile, image, *(folder / image.stem for folder in folders.values()))
                  for image in images]
        rows.extend(paired)
        common = [r for r in paired if r["pair_ssim"] is not None]
        rates = [r for r in paired if r["python_first512_tps"] and r["rust_first512_tps"]]
        details = dict(images=len(paired), matching_pixels=sum(r["different_channels"] == 0 for r in paired),
                       matching_prefixes=sum(r["same_prefix"] for r in paired),
                       matching_outputs=sum(r["same_output"] for r in paired),
                       matching_svgs=sum(r["same_svg"] is True for r in paired),
                       median_pair_ssim=median(r["pair_ssim"] for r in common) if common else None)
        for lang, folder in folders.items():
            timing = read(folder / "timing.json")
            samples = read(folder / "memory.json")
            decode_vram, decode_shared = memory(samples, lambda phase: phase.startswith("decode_"))
            vram, shared = memory(samples)
            for record in paired:
                marker = "decode_" + Path(record["image"]).stem
                local, nonlocal_ = memory(samples, lambda phase: phase == marker)
                record[f"{lang}_decode_vram_gib"] = local or None
                record[f"{lang}_decode_shared_gib"] = nonlocal_ if local else None
            details[lang] = dict(
                wall_seconds=timing["wall"], compilation_seconds=sum(timing["compilation"].values()),
                decoder_compile_seconds=timing["compilation"]["decoder"],
                prefill_seconds=sum(r[lang + "_prefill_seconds"] for r in paired),
                decode_seconds=sum(r[lang + "_decode_seconds"] for r in paired),
                first512_tps=median(r[lang + "_first512_tps"] for r in rates) if rates else None,
                tokens=sum(r[lang + "_tokens"] for r in paired), vram_gib=vram, shared_gib=shared,
                decode_vram_gib=decode_vram, decode_shared_gib=decode_shared,
                valid=sum(r[lang + "_ssim"] is not None for r in paired),
                median_ssim=median(r[lang + "_ssim"] for r in common) if common else None)
        summary[profile] = details
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "stage5_results.csv").open("w", encoding="utf-8-sig", newline="") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    write_json(report_dir / "stage5_summary.json", summary)
    gallery(run_dir, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/stage5")
    parser.add_argument("--reports", type=Path, default=ROOT / "bench")
    args = parser.parse_args()
    report(args.runs, args.reports)
