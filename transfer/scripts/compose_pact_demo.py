"""Composite 5-robot Isaac Sim PACT v2.3 clips into an HD showcase MP4 + inline GitHub GIF.

Reads per-body clips produced by ``transfer/scripts/render_pact_demo.py`` for both Act I
(seen walking) and Act II (zero-shot held-out sidestep), overlays crisp body specification
badges and a live architecture/metrics panel in a 2x3 1280x720 grid, cross-fades cleanly
between acts, and writes:

* ``media/pact_5robots_demo.mp4``  (1280x720, 25 fps, H.264 faststart)
* ``media/pact_5robots_demo.gif``  (800x450, 12.5 fps, 2-pass palettegen/paletteuse)
* ``media/pact_5robots_hero.png``  (1280x720 still frame)

Usage::

    python transfer/scripts/compose_pact_demo.py --clips-dir <dir> --out-dir media
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BODIES = (
    ("g1", "Unitree G1", "32.2 kg  |  L = 0.65 m  |  37 DoF"),
    ("nao", "SoftBank NAO", "5.3 kg  |  L = 0.25 m  |  19 DoF"),
    ("h1", "Unitree H1", "51.4 kg  |  L = 0.87 m  |  19 DoF"),
    ("cassie", "Agility Cassie", "30.5 kg  |  L = 1.01 m  |  12 DoF"),
    ("digit", "Agility Digit", "69.4 kg  |  L = 0.88 m  |  26 DoF"),
)

TILE_W, TILE_H = 426, 360
GRID_W, GRID_H = 1280, 720
FPS = 25
X_OFFS = (0, 427, 854)
Y_OFFS = (0, 360)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _load_clip(path: Path, target_frames: int) -> list[np.ndarray]:
    reader = imageio.get_reader(str(path))
    frames = []
    for frame in reader:
        if frame.shape[1] != TILE_W or frame.shape[0] != TILE_H:
            frame = np.asarray(Image.fromarray(frame).resize((TILE_W, TILE_H), Image.Resampling.LANCZOS))
        frames.append(frame[..., :3].astype(np.uint8))
    reader.close()
    if not frames:
        raise ValueError(f"Empty video clip: {path}")
    while len(frames) < target_frames:
        frames.append(frames[-1])
    return frames[:target_frames]


def _draw_badge(canvas: Image.Image, x0: int, y0: int, title: str, spec: str, accent: tuple[int, int, int]) -> None:
    overlay = Image.new("RGBA", (TILE_W, TILE_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f_title = _font(17, bold=True)
    f_spec = _font(12, bold=False)
    box_h = 46
    box_w = 278
    bx0, by0 = 10, TILE_H - box_h - 10
    draw.rounded_rectangle([bx0, by0, bx0 + box_w, by0 + box_h], radius=7, fill=(11, 17, 30, 205))
    draw.rounded_rectangle([bx0, by0, bx0 + 5, by0 + box_h], radius=3, fill=(*accent, 255))
    draw.text((bx0 + 13, by0 + 5), title, font=f_title, fill=(248, 250, 252, 255))
    draw.text((bx0 + 13, by0 + 26), spec, font=f_spec, fill=(195, 210, 228, 240))
    canvas.paste(overlay, (x0, y0), overlay)


def _draw_info_panel(
    canvas: Image.Image,
    x0: int,
    y0: int,
    act_tag: str,
    act_desc: str,
    accent: tuple[int, int, int],
    progress: float,
    elapsed_s: float,
) -> None:
    panel = Image.new("RGB", (TILE_W, TILE_H), (12, 18, 32))
    draw = ImageDraw.Draw(panel)

    f_brand = _font(28, bold=True)
    f_sub = _font(14, bold=False)
    f_pill = _font(13, bold=True)
    f_desc = _font(13, bold=False)
    f_k = _font(13, bold=True)
    f_v = _font(13, bold=False)
    f_foot = _font(12, bold=False)

    # Top accent strip
    draw.rectangle([0, 0, TILE_W, 4], fill=accent)

    draw.text((22, 18), "PACT v2.3", font=f_brand, fill=(248, 250, 252))
    draw.text((22, 54), "One Shared Policy  ·  Five Bipedal Humanoids", font=f_sub, fill=(148, 163, 184))
    draw.line([(22, 82), (TILE_W - 22, 82)], fill=(36, 48, 72), width=1)

    # Active act pill
    draw.rounded_rectangle([22, 94, TILE_W - 22, 124], radius=6, fill=(22, 33, 56), outline=accent, width=1)
    draw.ellipse([33, 104, 43, 114], fill=accent)
    draw.text((52, 100), act_tag, font=f_pill, fill=(248, 250, 252))
    draw.text((24, 132), act_desc, font=f_desc, fill=(203, 213, 225))

    # Verified ICML 3-seed metrics
    rows = [
        ("Shared checkpoint:", "11.8M params (exact same weights)"),
        ("Morphology span:", "13.1x mass  ·  4.0x leg length"),
        ("R1 Walking (seen):", "0 falls on 5/5 robots (3 seeds)"),
        ("R2 Zero-Shot task:", "2.1x fewer falls vs URMA (3/3)"),
        ("Cassie zero-shot:", "3x fewer falls than PPO teacher"),
        ("New body (10 s):", "R² +0.693  (beats HPT & URMA)"),
    ]
    y = 162
    for label, value in rows:
        draw.text((22, y), label, font=f_k, fill=accent)
        draw.text((158, y), value, font=f_v, fill=(226, 232, 240))
        y += 24

    # Footer progress bar
    bar_x0, bar_x1, bar_y = 22, TILE_W - 22, TILE_H - 28
    draw.text((22, bar_y - 20), f"Isaac Sim 5.1  ·  Closed-loop physics  ·  {elapsed_s:4.1f} s", font=f_foot, fill=(148, 163, 184))
    draw.rounded_rectangle([bar_x0, bar_y, bar_x1, bar_y + 7], radius=3, fill=(30, 41, 59))
    fill_x = bar_x0 + max(6, int((bar_x1 - bar_x0) * min(max(progress, 0.0), 1.0)))
    draw.rounded_rectangle([bar_x0, bar_y, fill_x, bar_y + 7], radius=3, fill=accent)

    canvas.paste(panel, (x0, y0))


def _render_composite_frame(
    tile_frames: dict[str, np.ndarray],
    act_tag: str,
    act_desc: str,
    accent: tuple[int, int, int],
    progress: float,
    elapsed_s: float,
) -> np.ndarray:
    canvas = Image.new("RGB", (GRID_W, GRID_H), (18, 24, 38))
    slots = [
        ("g1", X_OFFS[0], Y_OFFS[0]),
        ("nao", X_OFFS[1], Y_OFFS[0]),
        ("h1", X_OFFS[2], Y_OFFS[0]),
        ("cassie", X_OFFS[0], Y_OFFS[1]),
        ("digit", X_OFFS[1], Y_OFFS[1]),
    ]
    meta = {k: (title, spec) for k, title, spec in BODIES}
    for key, x0, y0 in slots:
        canvas.paste(Image.fromarray(tile_frames[key]), (x0, y0))
        title, spec = meta[key]
        _draw_badge(canvas, x0, y0, title, spec, accent)
    _draw_info_panel(canvas, X_OFFS[2], Y_OFFS[1], act_tag, act_desc, accent, progress, elapsed_s)
    return np.asarray(canvas, dtype=np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description="Composite 5-robot PACT showcase video and GIF.")
    ap.add_argument("--clips-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("media"))
    ap.add_argument("--frames-per-act", type=int, default=125)
    ap.add_argument("--fade-frames", type=int, default=10)
    args = ap.parse_args()

    n = args.frames_per_act
    fade = args.fade_frames

    walk_clips = {b: _load_clip(args.clips_dir / f"{b}_walk.mp4", n) for b, _, _ in BODIES}
    side_clips = {b: _load_clip(args.clips_dir / f"{b}_sidestep.mp4", n) for b, _, _ in BODIES}

    total_frames = 2 * n - fade
    cyan = (56, 189, 248)
    amber = (245, 158, 11)

    act1_frames = [
        _render_composite_frame(
            {b: walk_clips[b][i] for b, _, _ in BODIES},
            "ACT I  ·  WALKING (SEEN TASK)",
            "Autonomous contract + kinematic estimator",
            cyan,
            i / max(total_frames - 1, 1),
            i / FPS,
        )
        for i in range(n)
    ]
    act2_frames = [
        _render_composite_frame(
            {b: side_clips[b][i] for b, _, _ in BODIES},
            "ACT II  ·  SIDESTEP (ZERO-SHOT UNSEEN)",
            "Held-out lateral task never seen in training",
            amber,
            (n - fade + i) / max(total_frames - 1, 1),
            (n - fade + i) / FPS,
        )
        for i in range(n)
    ]

    out_frames: list[np.ndarray] = list(act1_frames[:-fade])
    for k in range(fade):
        alpha = (k + 1) / (fade + 1)
        blended = ((1.0 - alpha) * act1_frames[n - fade + k] + alpha * act2_frames[k]).astype(np.uint8)
        out_frames.append(blended)
    out_frames.extend(act2_frames[fade:])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mp4_raw = args.out_dir / "_tmp_raw.mp4"
    mp4_out = args.out_dir / "pact_5robots_demo.mp4"
    gif_out = args.out_dir / "pact_5robots_demo.gif"
    hero_out = args.out_dir / "pact_5robots_hero.png"
    palette = args.out_dir / "_tmp_palette.png"

    with imageio.get_writer(str(mp4_raw), fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=2) as w:
        for fr in out_frames:
            w.append_data(fr)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # Re-encode compact web-ready H.264 MP4 with faststart
    subprocess.run(
        [
            ffmpeg, "-y", "-i", str(mp4_raw),
            "-c:v", "libx264", "-preset", "slow", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(mp4_out),
        ],
        check=True,
    )
    # 2-pass compact GIF (< 8 MB so GitHub's Camo proxy renders it inline smoothly)
    vf_scale = "fps=10,scale=640:-1:flags=lanczos"
    subprocess.run(
        [
            ffmpeg, "-y", "-i", str(mp4_out),
            "-vf", f"{vf_scale},palettegen=max_colors=128:stats_mode=diff",
            "-update", "1", "-frames:v", "1",
            str(palette),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg, "-y", "-i", str(mp4_out), "-i", str(palette),
            "-lavfi", f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            str(gif_out),
        ],
        check=True,
    )
    Image.fromarray(act1_frames[n // 2]).save(hero_out, optimize=True)

    mp4_raw.unlink(missing_ok=True)
    palette.unlink(missing_ok=True)
    print(f"Wrote {mp4_out} ({mp4_out.stat().st_size / 1e6:.2f} MB)")
    print(f"Wrote {gif_out} ({gif_out.stat().st_size / 1e6:.2f} MB)")
    print(f"Wrote {hero_out} ({hero_out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
