"""Generate a local, side by side Inkscape comparison for two timed runs."""
import argparse
import json
import os
import shutil
import subprocess
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from decoder_runtime import ROOT, extract_svg, write_json

OUT = ROOT / "outputs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render(folder: Path) -> None:
    svg = folder / "output.svg"
    extract_svg(svg.read_text(encoding="utf-8"))
    dest = folder / "render.png"
    if dest.exists() and dest.stat().st_mtime >= svg.stat().st_mtime:
        return
    exe = shutil.which("inkscape.com") or r"C:\Program Files\Inkscape\bin\inkscape.com"
    with (folder / "inkscape.log").open("w") as log:
        subprocess.run([exe, str(svg), "--export-width=1024", f"--export-filename={dest}"],
                       stderr=log, check=True)


def rgb(path: Path, box) -> np.ndarray:
    with Image.open(path) as src:
        image = src.convert("RGBA")
        bg = Image.new("RGB", src.size, "white")
        bg.paste(image, mask=image.getchannel("A"))
        return np.asarray(bg.resize((1024, 1024), Image.Resampling.LANCZOS).crop(box))


def ssim(a, b) -> float:
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def compare(xpu: Path, ov: Path):
    rows = []
    results = {}
    wall = [float((f / "wall.txt").read_text()) for f in (xpu, ov)]
    for path in sorted(ov.glob("*/run.json")):
        name = path.parent.name
        a, b = xpu / name, ov / name
        ra, rb = read(a / "run.json"), read(path)
        assert ra["source"] == rb["source"] and ra["placement"] == rb["placement"]
        assert (a / "input.png").read_bytes() == (b / "input.png").read_bytes()
        assert read(a / "tokens.json")["prefix"] == read(b / "tokens.json")["prefix"]
        for folder in (a, b):
            render(folder)
        pos = ra["placement"]
        x, y = pos["x"], pos["y"]
        box = tuple(round(v/2) for v in [x, y, x + pos["width"], y + pos["height"]])
        original = rgb(a / "input.png", box)
        ref, test = (rgb(p / "render.png", box) for p in (a, b))
        sa, sb, pair = ssim(original, ref), ssim(original, test), ssim(ref, test)
        speed = ra["seconds"] / rb["seconds"]
        results[name] = dict(xpu_seconds=ra["seconds"], ov_seconds=rb["seconds"], speedup=speed,
                             xpu_tokens=ra["generated"], ov_tokens=rb["generated"],
                             xpu_ssim=sa, ov_ssim=sb, pair_ssim=pair)
        def link(f):
            return quote(os.path.relpath(f, ov).replace(os.sep, "/"))
        cells = []
        for title, img, target, detail in [
            ("Вход", a/"input.png", ROOT/"Data"/ra["source"], "Оригинал PNG"),
            ("PyTorch XPU", a/"render.png", a/"output.svg", f"{ra['seconds']:.2f} с · SSIM {sa:.4f}"),
            ("OpenVINO", b/"render.png", b/"output.svg", f"{rb['seconds']:.2f} с · SSIM {sb:.4f}")]:
            cells.append(f'<a href="{link(target)}"><b>{title}</b><img src="{link(img)}" alt="{title}">{detail}</a>')
        rows.append(f'<section><h2>{escape(ra["source"])} <span>×{speed:.2f}</span></h2><div>{"".join(cells)}</div>'
                    f'<p>SSIM двух рендеров {pair:.4f} · Токенов {ra["generated"]} / {rb["generated"]}</p></section>')
    if not results:
        raise ValueError("No matching runs")
    write_json(ov/"metrics.json", dict(wall_xpu=wall[0], wall_ov=wall[1], images=results))
    html = """<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Unlimited-SVG · Intel Arc B580</title>
    <style>body{margin:4vw auto;max-width:1480px;padding:0 3vw;background:#f1f4f6;
    color:#14283a;font:16px/1.5 system-ui}section{margin:24px 0;background:white;
    padding:24px;border-radius:16px}div{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
    span{color:#057764;margin-left:12px}h2{margin:0 0 16px}img{width:100%;display:block;
    background:#7f7f7f;margin:6px 0}a{color:#174c89;text-decoration:none}
    @media(max-width:780px){div{grid-template-columns:1fr}}</style>
    <h1>Unlimited-SVG · Intel Arc B580</h1>"""
    html += f"""<p>Полное время пакета с запуском процесса и загрузкой модели · PyTorch {wall[0]:.1f} с
    / OpenVINO {wall[1]:.1f} с · ускорение ×{wall[0]/wall[1]:.2f}</p>
    <p>В карточках указано время вычислений без загрузки и компиляции.
    SSIM рассчитан по содержимому без полей относительно входа. Ближе к 1 означает большее сходство.
    Нажмите на изображение, чтобы открыть исходный PNG или SVG.</p>"""
    (ov/"index.html").write_text(html+"".join(rows)+"</html>", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("xpu", type=Path)
    parser.add_argument("ov", type=Path)
    args = parser.parse_args()
    compare(args.xpu.resolve(), args.ov.resolve())
