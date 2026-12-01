"""Generate committed visual evidence, charts, social card, replay, and Pages explorer.

Reads live outputs from docs/metrics.json and docs/experiments/*.json so every
chart, SVG, social card, and interactive HTML view stays synchronized with the
measured benchmark.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXP_DIR = DOCS / "experiments"
CHARTS_DIR = DOCS / "charts"
VIDEO_DIR = DOCS / "video"
ASSETS_DIR = ROOT / "assets"
TMPL_DIR = ROOT / "tools" / "templates"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def write_banner_svg(metrics: dict) -> None:
    tmpl = (TMPL_DIR / "banner.svg.tmpl").read_text(encoding="utf-8")
    rendered = (
        tmpl.replace("__E2E__", str(metrics["baseline_e2e_pass_pct"]))
        .replace("__RAGAS__", str(metrics["baseline_ragas_pass_pct"]))
        .replace("__FP__", str(metrics["baseline_false_passes"]))
        .replace("__NQ__", str(metrics["num_queries"]))
        .replace("__FPP__", str(metrics["baseline_false_pass_pct"]))
        .replace("__TESTS__", str(metrics["tests_total"]))
        .replace("__COV__", str(metrics["coverage_line_pct"]))
    )
    (DOCS / "banner.svg").write_text(rendered, encoding="utf-8")


def write_architecture_svg() -> None:
    svg = (TMPL_DIR / "architecture.svg").read_text(encoding="utf-8")
    (DOCS / "architecture.svg").write_text(svg, encoding="utf-8")


def write_charts(exp1: dict, exp2: dict) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    stages = [
        ("PASS", exp1["stage_counts"]["PASS"], "#16A34A"),
        ("Chunk Boundary", exp1["stage_counts"]["CHUNK_BOUNDARY_LOSS"], "#DC2626"),
        ("Retrieval Rank", exp1["stage_counts"]["RETRIEVAL_RANK_LOSS"], "#EA580C"),
        ("Generator Loss", exp1["stage_counts"]["GENERATOR_FAITHFULNESS_LOSS"], "#9333EA"),
        ("ANN Recall", exp1["stage_counts"]["ANN_RECALL_LOSS"], "#2563EB"),
    ]
    labels = [s[0] for s in stages]
    values = [s[1] for s in stages]
    colors = [s[2] for s in stages]

    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=160)
    bars = ax.bar(labels, values, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    ax.set_ylabel("Queries (out of 200)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Baseline Counterfactual Attribution (fixed 260-char, overlap=0, IVF nprobe=1/32)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylim(0, max(values) + 18)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    for bar, val in zip(bars, values):
        pct = 100.0 * val / exp1["num_queries"]
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "attribution_breakdown.png")
    plt.close(fig)

    sweep = exp2["sweep"]
    nprobes = [row["nprobe"] for row in sweep]
    e2e = [row["e2e_pass_rate_pct"] for row in sweep]
    scans = [row["scan_reduction_ratio"] for row in sweep]

    fig, ax1 = plt.subplots(figsize=(8.5, 4.4), dpi=160)
    color1 = "#1D4ED8"
    ax1.plot(nprobes, e2e, marker="o", linewidth=2.2, color=color1, label="E2E Exact Pass (%)")
    ax1.set_xlabel("IVF nprobe (out of 32 clusters, sentence chunking)", fontsize=10.5)
    ax1.set_ylabel("End-to-End Exact Pass Rate (%)", color=color1, fontsize=10.5, fontweight="bold")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(nprobes)
    ax1.set_xticklabels([str(x) for x in nprobes])
    ax1.set_ylim(45, 76)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    color2 = "#DC2626"
    ax2.plot(
        nprobes,
        scans,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color=color2,
        label="Candidate Scan Reduction (x)",
    )
    ax2.set_ylabel("Candidate Scan Reduction (x vs Flat)", color=color2, fontsize=10.5)
    ax1.set_title(
        "IVF nprobe Frontier: Exact Pass Recovery vs. Candidate-Scan Reduction",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "recall_scan_frontier.png")
    plt.close(fig)


def write_social_preview(metrics: dict) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1280, 640), color=(11, 18, 32))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle((36, 36, 1244, 604), radius=22, outline=(51, 65, 85), width=2)
    draw.rectangle((36, 36, 1244, 46), fill=(56, 189, 248))
    draw.text((84, 88), "rag-chunk-attr", fill=(56, 189, 248), font=_font(64, bold=True))
    draw.text(
        (84, 174),
        "deepikanaiduv  |  Counterfactual RAG Failure Attribution",
        fill=(148, 163, 184),
        font=_font(24),
    )
    draw.text(
        (84, 246),
        "An end-to-end RAG score collapses retrieval and generation into one number,",
        fill=(241, 245, 249),
        font=_font(28, bold=True),
    )
    draw.text(
        (84, 286),
        "so it cannot separate chunk splits, ANN recall loss, rank errors, or hallucinations.",
        fill=(241, 245, 249),
        font=_font(28, bold=True),
    )

    e2e_lbl = f"{metrics['baseline_e2e_pass_pct']}% vs {metrics['baseline_ragas_pass_pct']}%"
    fp_lbl = (
        f"{metrics['baseline_false_passes']}/{metrics['num_queries']} "
        f"({metrics['baseline_false_pass_pct']}%)"
    )
    chk_lbl = f"Chunk Splits: {metrics['baseline_chunk_loss_count']}"
    tst_lbl = f"{metrics['tests_total']} Tests | {metrics['coverage_line_pct']}%"

    cards = [
        ("E2E vs Naive RAGAS", e2e_lbl, (56, 189, 248)),
        ("False Passes Caught", fp_lbl, (248, 113, 113)),
        ("Top Root Cause", chk_lbl, (251, 146, 60)),
        ("Verified Suite", tst_lbl, (52, 211, 153)),
    ]
    x = 84
    for title, val, accent in cards:
        box = (x, 386, x + 262, 536)
        draw.rounded_rectangle(box, radius=14, fill=(19, 34, 56), outline=accent, width=2)
        draw.text((x + 20, 412), title, fill=(148, 163, 184), font=_font(18))
        draw.text((x + 20, 456), val, fill=(248, 250, 252), font=_font(26, bold=True))
        x += 284

    img.save(ASSETS_DIR / "social-preview.png", format="PNG")


def record_terminal_replay() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    commands = [
        (
            "Baseline counterfactual attribution + remediation comparison",
            [sys.executable, "-m", "rag_chunk_attr.cli", "audit", "--compare"],
        ),
        (
            "Verify machine-checked receipts directly against README.md",
            [sys.executable, "tools/check_numbers.py"],
        ),
    ]

    manifest_entries: list[dict] = []
    frames: list[Image.Image] = []
    font = _mono_font(16)
    bold_font = _font(18, bold=True)
    env = {"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": "/usr/bin:/bin:/usr/local/bin"}

    for label, cmd in commands:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 3)
        cmd_str = " ".join(cmd[1:]) if cmd[0] == sys.executable else " ".join(cmd)
        manifest_entries.append(
            {
                "label": label,
                "command": f"python3 {cmd_str}",
                "exit_code": proc.returncode,
                "wall_seconds": elapsed,
            }
        )
        lines = [f"$ python3 {cmd_str}", ""] + (proc.stdout or proc.stderr).splitlines()[:26]

        for step in (3, 10, 18, len(lines), len(lines), len(lines)):
            img = Image.new("RGB", (960, 560), color=(15, 23, 42))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 960, 38), fill=(30, 41, 59))
            draw.ellipse((14, 12, 26, 24), fill=(239, 68, 68))
            draw.ellipse((34, 12, 46, 24), fill=(245, 158, 11))
            draw.ellipse((54, 12, 66, 24), fill=(34, 197, 94))
            hdr = f"rag-chunk-attr replay | {label}"
            draw.text((86, 9), hdr, fill=(226, 232, 240), font=bold_font)
            y = 54
            for ln in lines[:step]:
                color = (56, 189, 248) if ln.startswith("$ ") else (226, 232, 240)
                draw.text((20, y), ln[:108], fill=color, font=font)
                y += 18
            frames.append(img)

    manifest = {
        "note": "Captured from real command stdout; replay paced by measured execution.",
        "segments": manifest_entries,
    }
    out_manifest = VIDEO_DIR / "manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for idx, frame in enumerate(frames):
            frame.save(tmp_path / f"frame_{idx:03d}.png")
        mp4_path = VIDEO_DIR / "demo.mp4"
        gif_path = VIDEO_DIR / "demo.gif"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                "1.5",
                "-i",
                str(tmp_path / "frame_%03d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "15",
                str(mp4_path),
            ],
            check=True,
            capture_output=True,
        )
        palette = tmp_path / "palette.png"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(mp4_path),
                "-vf",
                "fps=4,scale=840:-1:flags=lanczos,palettegen",
                str(palette),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(mp4_path),
                "-i",
                str(palette),
                "-lavfi",
                "fps=4,scale=840:-1:flags=lanczos [x]; [x][1:v] paletteuse",
                str(gif_path),
            ],
            check=True,
            capture_output=True,
        )


def write_pages_explorer(
    metrics: dict,
    exp1: dict,
    exp2: dict,
    exp3: dict,
    exp4: dict,
) -> None:
    embedded = json.dumps(
        {"metrics": metrics, "exp1": exp1, "exp2": exp2, "exp3": exp3, "exp4": exp4}
    )
    tmpl = (TMPL_DIR / "explorer.html.tmpl").read_text(encoding="utf-8")
    (DOCS / "index.html").write_text(
        tmpl.replace("__EMBEDDED_DATA__", embedded),
        encoding="utf-8",
    )


def main() -> int:
    metrics_payload = _load_json(DOCS / "metrics.json")
    metrics = metrics_payload["metrics"]
    exp1 = _load_json(EXP_DIR / "exp1_stage_attribution.json")
    exp2 = _load_json(EXP_DIR / "exp2_ann_frontier.json")
    exp3 = _load_json(EXP_DIR / "exp3_chunk_overlap_ablation.json")
    exp4 = _load_json(EXP_DIR / "exp4_resolution_floor_and_traps.json")

    write_banner_svg(metrics)
    write_architecture_svg()
    write_charts(exp1, exp2)
    write_social_preview(metrics)
    record_terminal_replay()
    write_pages_explorer(metrics, exp1, exp2, exp3, exp4)
    print("Generated banner SVG, architecture SVG, charts, social preview, replay, and Pages.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
