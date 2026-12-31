#!/usr/bin/env python3
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image, ImageChops, ImageStat, UnidentifiedImageError
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None

SCRIPT_VERSION = "3.1.0"
CACHE_SCHEMA_VERSION = 4



class ToolError(RuntimeError):
    pass


@dataclass
class Manifest:
    schema: int
    site_url: str
    tile_prefix: str
    tile_suffix: str
    min_zoom: int
    max_zoom: int
    tile_width: int
    tile_height: int
    bounds: dict[str, int]
    tiles: list[list[int]]

    @property
    def extension(self) -> str:
        suffix = self.tile_suffix.split("?", 1)[0]
        return Path(suffix).suffix.lower() or ".jpg"


@dataclass(frozen=True)
class ChunkPlan:
    row: int
    col: int
    out_x0: int
    out_y0: int
    out_x1: int
    out_y1: int
    in_x0: int
    in_y0: int
    in_x1: int
    in_y1: int

    @property
    def useful_width(self) -> int:
        return self.out_x1 - self.out_x0

    @property
    def useful_height(self) -> int:
        return self.out_y1 - self.out_y0

    @property
    def input_width(self) -> int:
        return self.in_x1 - self.in_x0

    @property
    def input_height(self) -> int:
        return self.in_y1 - self.in_y0

    @property
    def crop_left(self) -> int:
        return self.out_x0 - self.in_x0

    @property
    def crop_top(self) -> int:
        return self.out_y0 - self.in_y0

    @property
    def crop_right(self) -> int:
        return self.crop_left + self.useful_width

    @property
    def crop_bottom(self) -> int:
        return self.crop_top + self.useful_height

    @property
    def stem(self) -> str:
        return f"r{self.row:02d}_c{self.col:02d}"


@dataclass(frozen=True)
class ChunkFiles:
    input_png: Path
    output_png: Path
    center_png: Path


def load_manifest(path: Path) -> Manifest:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema") != 1:
        raise ToolError(f"Unsupported manifest schema in {path}")
    return Manifest(**data)


def tile_path(tile_dir: Path, manifest: Manifest, x: int, y: int) -> Path:
    return tile_dir / str(manifest.max_zoom) / f"tile_{x}_{y}{manifest.extension}"


def tile_top_left_px(manifest: Manifest, x: int, y: int, y_direction: str) -> tuple[int, int]:
    px = (x - manifest.bounds["min_x"]) * manifest.tile_width
    if y_direction == "down":
        py = (y - manifest.bounds["min_y"]) * manifest.tile_height
    elif y_direction == "up":
        py = (manifest.bounds["max_y"] - y) * manifest.tile_height
    else:
        raise ValueError(f"Bad y direction: {y_direction}")
    return px, py


def verify_png_size(path: Path, expected: tuple[int, int]) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 64:
            return False
        with Image.open(path) as img:
            return img.size == expected
    except (OSError, UnidentifiedImageError):
        return False


def edge_difference(path_a: Path, edge_a: str, path_b: Path, edge_b: str) -> float:
    """Mean RGB absolute difference between one-pixel horizontal edges."""
    with Image.open(path_a) as a_src, Image.open(path_b) as b_src:
        a = a_src.convert("RGB")
        b = b_src.convert("RGB")
        if a.width != b.width:
            width = min(a.width, b.width)
            a = a.crop((0, 0, width, a.height))
            b = b.crop((0, 0, width, b.height))
        row_a = a.crop((0, a.height - 1, a.width, a.height)) if edge_a == "bottom" else a.crop((0, 0, a.width, 1))
        row_b = b.crop((0, b.height - 1, b.width, b.height)) if edge_b == "bottom" else b.crop((0, 0, b.width, 1))
        diff = ImageChops.difference(row_a, row_b)
        return sum(ImageStat.Stat(diff).mean) / 3.0


def detect_tile_y_direction(
    manifest: Manifest,
    tile_dir: Path,
    tiles_present: set[tuple[int, int]],
    max_pairs: int = 96,
) -> tuple[str, float, float]:
    """Pick the tile-Y direction whose neighboring JPEG edges are most continuous."""
    coords = sorted(tiles_present)

    def pairs_for(delta_y: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        pairs = [((x, y), (x, y + delta_y)) for x, y in coords if (x, y + delta_y) in tiles_present]
        if len(pairs) > max_pairs:
            step = len(pairs) / max_pairs
            pairs = [pairs[min(len(pairs) - 1, int(i * step))] for i in range(max_pairs)]
        return pairs

    def score(delta_y: int) -> float:
        values: list[float] = []
        for (ax, ay), (bx, by) in pairs_for(delta_y):
            pa = tile_path(tile_dir, manifest, ax, ay)
            pb = tile_path(tile_dir, manifest, bx, by)
            if pa.is_file() and pb.is_file():
                try:
                    values.append(edge_difference(pa, "bottom", pb, "top"))
                except (OSError, UnidentifiedImageError):
                    pass
        if not values:
            raise ToolError("Could not sample neighboring source tiles to detect Y orientation")
        return sum(values) / len(values)

    down_score = score(+1)
    up_score = score(-1)
    direction = "down" if down_score <= up_score else "up"
    return direction, down_score, up_score


def cache_fingerprint(manifest: Manifest, args: argparse.Namespace, y_direction: str, model_dir: Path) -> str:
    payload = {
        "script_version": SCRIPT_VERSION,
        "cache_schema": CACHE_SCHEMA_VERSION,
        "tile_prefix": manifest.tile_prefix,
        "tile_suffix": manifest.tile_suffix,
        "max_zoom": manifest.max_zoom,
        "bounds": manifest.bounds,
        "tile_size": [manifest.tile_width, manifest.tile_height],
        "y_direction": y_direction,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "noise": args.noise,
        "waifu_tile_size": args.tile_size,
        "jobs": args.jobs,
        "gpu": args.gpu,
        "model_dir": str(model_dir),
        "extra_args": args.extra_waifu_args,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def build_chunk_plans(width: int, height: int, chunk_size: int, overlap: int) -> list[ChunkPlan]:
    plans: list[ChunkPlan] = []
    rows = math.ceil(height / chunk_size)
    cols = math.ceil(width / chunk_size)
    for row in range(rows):
        for col in range(cols):
            out_x0 = col * chunk_size
            out_y0 = row * chunk_size
            out_x1 = min(width, out_x0 + chunk_size)
            out_y1 = min(height, out_y0 + chunk_size)
            in_x0 = max(0, out_x0 - overlap)
            in_y0 = max(0, out_y0 - overlap)
            in_x1 = min(width, out_x1 + overlap)
            in_y1 = min(height, out_y1 + overlap)
            plans.append(
                ChunkPlan(
                    row=row,
                    col=col,
                    out_x0=out_x0,
                    out_y0=out_y0,
                    out_x1=out_x1,
                    out_y1=out_y1,
                    in_x0=in_x0,
                    in_y0=in_y0,
                    in_x1=in_x1,
                    in_y1=in_y1,
                )
            )
    return plans


def render_input_chunk(
    manifest: Manifest,
    tile_dir: Path,
    tiles_present: set[tuple[int, int]],
    plan: ChunkPlan,
    y_direction: str,
) -> Image.Image:
    canvas = Image.new("RGBA", (plan.input_width, plan.input_height), (0, 0, 0, 0))
    tw, th = manifest.tile_width, manifest.tile_height

    min_tile_x = manifest.bounds["min_x"] + (plan.in_x0 // tw)
    max_tile_x = manifest.bounds["min_x"] + ((plan.in_x1 - 1) // tw)

    # Conservative Y ranges for both directions. We filter by actual intersection anyway.
    min_tile_y = manifest.bounds["min_y"]
    max_tile_y = manifest.bounds["max_y"]

    for tile_y in range(min_tile_y, max_tile_y + 1):
        tile_py_test = tile_top_left_px(manifest, manifest.bounds["min_x"], tile_y, y_direction)[1]
        if tile_py_test + th <= plan.in_y0 or tile_py_test >= plan.in_y1:
            continue
        for tile_x in range(min_tile_x, max_tile_x + 1):
            if (tile_x, tile_y) not in tiles_present:
                continue
            tile_px, tile_py = tile_top_left_px(manifest, tile_x, tile_y, y_direction)
            inter_x0 = max(plan.in_x0, tile_px)
            inter_y0 = max(plan.in_y0, tile_py)
            inter_x1 = min(plan.in_x1, tile_px + tw)
            inter_y1 = min(plan.in_y1, tile_py + th)
            if inter_x0 >= inter_x1 or inter_y0 >= inter_y1:
                continue

            path = tile_path(tile_dir, manifest, tile_x, tile_y)
            if not path.is_file():
                continue
            with Image.open(path) as tile:
                tile_rgba = tile.convert("RGBA")
                crop = tile_rgba.crop(
                    (
                        inter_x0 - tile_px,
                        inter_y0 - tile_py,
                        inter_x1 - tile_px,
                        inter_y1 - tile_py,
                    )
                )
                canvas.paste(crop, (inter_x0 - plan.in_x0, inter_y0 - plan.in_y0))
    return canvas


def run_waifu2x(
    exe: Path,
    input_png: Path,
    output_png: Path,
    noise: int,
    model_dir: Path,
    tile_size: int,
    jobs: str,
    gpu: int | None,
    extra_args: list[str],
) -> None:
    cmd = [
        str(exe),
        "-i",
        str(input_png),
        "-o",
        str(output_png),
        "-n",
        str(noise),
        "-s",
        "1",
        "-m",
        str(model_dir),
        "-t",
        str(tile_size),
        "-j",
        jobs,
    ]
    if gpu is not None:
        cmd += ["-g", str(gpu)]
    cmd += extra_args

    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=creationflags,
    )
    if result.returncode != 0 or not output_png.is_file():
        raise ToolError(
            "waifu2x-ncnn-vulkan failed for chunk\n"
            f"Command: {' '.join(cmd)}\n\n"
            f"Output:\n{result.stdout.strip()}"
        )


def crop_processed_center(plan: ChunkPlan, processed_png: Path, center_png: Path, compression: int) -> None:
    with Image.open(processed_png) as img:
        if img.size != (plan.input_width, plan.input_height):
            raise ToolError(
                f"Processed chunk {processed_png} has size {img.size}, "
                f"expected {(plan.input_width, plan.input_height)}"
            )
        center = img.crop((plan.crop_left, plan.crop_top, plan.crop_right, plan.crop_bottom))
        center.save(center_png, format="PNG", compress_level=compression)


def ensure_chunk_center(
    manifest: Manifest,
    tile_dir: Path,
    tiles_present: set[tuple[int, int]],
    plan: ChunkPlan,
    files: ChunkFiles,
    y_direction: str,
    exe: Path,
    model_dir: Path,
    noise: int,
    tile_size: int,
    jobs: str,
    gpu: int | None,
    extra_args: list[str],
    temp_compression: int,
    keep_temp: bool,
) -> None:
    expected = (plan.useful_width, plan.useful_height)
    if verify_png_size(files.center_png, expected):
        return

    files.input_png.parent.mkdir(parents=True, exist_ok=True)
    files.output_png.parent.mkdir(parents=True, exist_ok=True)
    files.center_png.parent.mkdir(parents=True, exist_ok=True)

    chunk = render_input_chunk(manifest, tile_dir, tiles_present, plan, y_direction)
    chunk.save(files.input_png, format="PNG", compress_level=temp_compression)
    run_waifu2x(
        exe=exe,
        input_png=files.input_png,
        output_png=files.output_png,
        noise=noise,
        model_dir=model_dir,
        tile_size=tile_size,
        jobs=jobs,
        gpu=gpu,
        extra_args=extra_args,
    )
    crop_processed_center(plan, files.output_png, files.center_png, compression=temp_compression)

    if not keep_temp:
        files.input_png.unlink(missing_ok=True)
        files.output_png.unlink(missing_ok=True)



def png_chunk(file_obj, kind: bytes, data: bytes) -> None:
    file_obj.write(struct.pack(">I", len(data)))
    file_obj.write(kind)
    file_obj.write(data)
    file_obj.write(struct.pack(">I", binascii.crc32(kind + data) & 0xFFFFFFFF))


class StreamingPNG:
    def __init__(self, output: Path, width: int, height: int, compression: int) -> None:
        self.output = output
        self.width = width
        self.height = height
        self.compression = compression
        self.file = None
        self.compressor = None
        self.buffer = bytearray()
        self.chunk_size = 4 * 1024 * 1024

    def __enter__(self):
        self.file = self.output.open("wb")
        self.file.write(b"\x89PNG\r\n\x1a\n")
        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 6, 0, 0, 0)
        png_chunk(self.file, b"IHDR", ihdr)
        self.compressor = zlib.compressobj(self.compression, zlib.DEFLATED, 15)
        return self

    def _flush_chunks(self, force: bool = False) -> None:
        while len(self.buffer) >= self.chunk_size or (force and self.buffer):
            size = min(len(self.buffer), self.chunk_size)
            block = bytes(self.buffer[:size])
            del self.buffer[:size]
            png_chunk(self.file, b"IDAT", block)

    def write_row(self, rgba_row: bytes) -> None:
        if len(rgba_row) != self.width * 4:
            raise ToolError(f"Bad row size {len(rgba_row)} expected {self.width * 4}")
        scanline = b"\x00" + rgba_row
        compressed = self.compressor.compress(scanline)
        if compressed:
            self.buffer.extend(compressed)
            self._flush_chunks()

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.buffer.extend(self.compressor.flush())
                self._flush_chunks(force=True)
                png_chunk(self.file, b"IEND", b"")
        finally:
            if self.file:
                self.file.close()


class ChunkRowCache:
    def __init__(self, chunk_files: dict[tuple[int, int], Path], cols: int):
        self.chunk_files = chunk_files
        self.cols = cols
        self.images: list[Image.Image] = []

    def open_row(self, row: int) -> list[Image.Image]:
        self.close()
        self.images = [Image.open(self.chunk_files[(row, col)]).convert("RGBA") for col in range(self.cols)]
        return self.images

    def close(self) -> None:
        for img in self.images:
            img.close()
        self.images = []


def detect_final_row_order(
    center_files: dict[tuple[int, int], Path], rows: int, cols: int
) -> tuple[str, float, float]:
    sample_cols = sorted(set([0, max(0, cols // 3), max(0, (2 * cols) // 3), cols - 1]))

    def score(order: list[int]) -> float:
        values: list[float] = []
        for upper, lower in zip(order, order[1:]):
            for col in sample_cols:
                a = center_files[(upper, col)]
                b = center_files[(lower, col)]
                values.append(edge_difference(a, "bottom", b, "top"))
        return sum(values) / len(values) if values else float("inf")

    normal = list(range(rows))
    reverse = list(reversed(normal))
    normal_score = score(normal)
    reverse_score = score(reverse)
    choice = "normal" if normal_score <= reverse_score else "reverse"
    return choice, normal_score, reverse_score


def stitch_centers_to_png(
    output: Path,
    plans: list[ChunkPlan],
    center_files: dict[tuple[int, int], Path],
    width: int,
    height: int,
    compression: int,
    row_order_mode: str,
) -> None:
    rows = max(plan.row for plan in plans) + 1
    cols = max(plan.col for plan in plans) + 1
    if row_order_mode not in {"normal", "reverse"}:
        raise ToolError(f"Unsupported final row order: {row_order_mode}")
    row_order = list(range(rows)) if row_order_mode == "normal" else list(reversed(range(rows)))
    print(f"Final chunk-row order: {row_order_mode}")

    temp = output.with_suffix(output.suffix + ".part")
    temp.unlink(missing_ok=True)

    cache = ChunkRowCache(center_files, cols)
    try:
        with StreamingPNG(temp, width, height, compression) as writer:
            with tqdm(total=height, desc="Final PNG", unit="row") as progress:
                for chunk_row in row_order:
                    row_images = cache.open_row(chunk_row)
                    row_height = row_images[0].height
                    for local_y in range(row_height):
                        pieces = [img.crop((0, local_y, img.width, local_y + 1)).tobytes() for img in row_images]
                        writer.write_row(b"".join(pieces))
                        progress.update(1)
        os.replace(temp, output)
    finally:
        cache.close()
        temp.unlink(missing_ok=True)


def human_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chunk a Teyvat tile workspace, run waifu2x-ncnn-vulkan on each chunk, and stitch the cleaned result."
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {SCRIPT_VERSION}")
    p.add_argument("--workspace", type=Path, default=Path("teyvat_map_work"))
    p.add_argument("--output", type=Path, default=Path("teyvat_full_waifu2x_v3_1_0.png"))
    p.add_argument("--waifu2x-exe", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, help="Defaults to <exe_dir>/models-cunet")
    p.add_argument("--noise", type=int, default=2, choices=[-1, 0, 1, 2, 3])
    p.add_argument("--tile-size", type=int, default=256, help="waifu2x internal inference tile size")
    p.add_argument("--jobs", default="1:1:1", help="waifu2x load:proc:save thread counts")
    p.add_argument("--gpu", type=int, default=0, help="GPU index for waifu2x; use -1 to let it choose")
    p.add_argument("--chunk-size", type=int, default=4096, help="useful output chunk size in pixels")
    p.add_argument("--overlap", type=int, default=64, help="context overlap in pixels on each side")
    p.add_argument(
        "--tile-y-direction",
        choices=("auto", "down", "up"),
        default="up",
        help=(
            "source tile Y orientation. Default is up, matching the known-good downloader: "
            "tile rows are read from max Y to min Y"
        ),
    )
    p.add_argument("--temp-compression", type=int, default=0, choices=range(0, 10), help="PNG compression for chunk temp files")
    p.add_argument("--final-compression", type=int, default=1, choices=range(0, 10), help="PNG compression for final output")
    p.add_argument("--keep-temp", action="store_true", help="keep raw input and processed chunk PNGs")
    p.add_argument("--restitch-only", action="store_true", help="skip waifu2x and only stitch existing center chunks")
    p.add_argument(
        "--final-row-order",
        choices=("normal", "reverse"),
        default="normal",
        help="completed chunk-row order; normal is correct when chunks were rendered at absolute coordinates",
    )
    p.add_argument("--center-dir", type=Path, help="use an existing center-chunk directory, mainly for repairing output from an older run")
    p.add_argument("--reprocess", action="store_true", help="delete the matching cache and process every chunk again")
    p.add_argument("--clean-centers-after", action="store_true", help="delete cropped center chunks after final PNG succeeds")
    p.add_argument("--extra-waifu-args", nargs=argparse.REMAINDER, default=[])
    return p.parse_args()



def main() -> int:
    args = parse_args()

    manifest_path = args.workspace / "manifest.json"
    tile_dir = args.workspace / "tiles"
    if not manifest_path.is_file():
        raise ToolError(f"Manifest not found: {manifest_path}")
    if not tile_dir.is_dir():
        raise ToolError(f"Tile directory not found: {tile_dir}")

    manifest = load_manifest(manifest_path)
    tiles_present = {tuple(pair) for pair in manifest.tiles}
    width = (manifest.bounds["max_x"] - manifest.bounds["min_x"] + 1) * manifest.tile_width
    height = (manifest.bounds["max_y"] - manifest.bounds["min_y"] + 1) * manifest.tile_height

    exe = args.waifu2x_exe.resolve()
    if not exe.is_file():
        raise ToolError(f"waifu2x executable not found: {exe}")
    model_dir = args.model_dir.resolve() if args.model_dir else (exe.parent / "models-cunet").resolve()
    if not model_dir.is_dir():
        raise ToolError(f"Model directory not found: {model_dir}")

    gpu = None if args.gpu < 0 else args.gpu

    if args.tile_y_direction == "auto":
        y_direction, down_score, up_score = detect_tile_y_direction(manifest, tile_dir, tiles_present)
        print(
            f"Source tile-Y probe: down seam={down_score:.2f}, up seam={up_score:.2f}; "
            f"selected {y_direction}"
        )
    else:
        y_direction = args.tile_y_direction

    plans = build_chunk_plans(width, height, args.chunk_size, args.overlap)
    chunk_rows = max(plan.row for plan in plans) + 1
    chunk_cols = max(plan.col for plan in plans) + 1

    cache_key = cache_fingerprint(manifest, args, y_direction, model_dir)
    version_tag = SCRIPT_VERSION.replace(".", "_")
    work_root = args.workspace / f"waifu2x_work_v{version_tag}" / cache_key
    if args.reprocess and work_root.exists():
        shutil.rmtree(work_root)
    input_dir = work_root / "input"
    output_dir = work_root / "output"
    center_dir = args.center_dir.resolve() if args.center_dir else (work_root / "center")

    settings = {
        "script_version": SCRIPT_VERSION,
        "cache_schema": CACHE_SCHEMA_VERSION,
        "cache_key": cache_key,
        "tile_y_direction": y_direction,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "noise": args.noise,
        "waifu_tile_size": args.tile_size,
        "jobs": args.jobs,
        "gpu": args.gpu,
        "model_dir": str(model_dir),
    }
    work_root.mkdir(parents=True, exist_ok=True)
    settings_path = work_root / "run_settings.json"
    if settings_path.exists() and not args.reprocess:
        try:
            existing_settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ToolError(f"Could not read cache settings {settings_path}: {exc}") from exc
        if existing_settings != settings:
            raise ToolError(
                f"Cache settings mismatch in {settings_path}. Use --reprocess or remove only {work_root}."
            )
    else:
        settings_path.write_text(json.dumps(settings, indent=2, sort_keys=True), encoding="utf-8")

    center_files: dict[tuple[int, int], Path] = {}
    for plan in plans:
        files = ChunkFiles(
            input_png=input_dir / f"chunk_{plan.stem}_in.png",
            output_png=output_dir / f"chunk_{plan.stem}_out.png",
            center_png=center_dir / f"chunk_{plan.stem}_center.png",
        )
        center_files[(plan.row, plan.col)] = files.center_png

    print(f"Teyvat waifu2x chunk runner v{SCRIPT_VERSION}")
    print(f"Script file: {Path(__file__).resolve()}")
    print(f"Cache schema: {CACHE_SCHEMA_VERSION}")
    print(f"Source dimensions: {width:,} x {height:,}")
    print(f"Chunk grid: {chunk_rows} x {chunk_cols} = {len(plans)} chunks")
    print(f"Useful chunk size: {args.chunk_size}px, overlap: {args.overlap}px")
    print(f"Source tile-Y direction: {y_direction}")
    print(
        "Source tile-row order: "
        + ("max Y -> min Y (matches known-good downloader)" if y_direction == "up" else "min Y -> max Y")
    )
    if y_direction == "down":
        print(
            "WARNING: down is the row order that produced the 256-pixel band/interlacing defect "
            "with this tile cache.",
            file=sys.stderr,
        )
    print(f"Cache key: {cache_key}")
    print(f"Center directory: {center_dir}")
    print(f"waifu2x exe: {exe}")
    print(f"model dir: {model_dir}")
    print(f"noise: {args.noise}, waifu tile size: {args.tile_size}, jobs: {args.jobs}, gpu: {'auto' if gpu is None else gpu}")

    if not args.restitch_only:
        existing = sum(
            verify_png_size(center_files[(p.row, p.col)], (p.useful_width, p.useful_height))
            for p in plans
        )
        start_time = time.time()
        processed_this_run = 0
        with tqdm(total=len(plans), initial=existing, desc="waifu2x chunks", unit="chunk") as progress:
            for idx, plan in enumerate(plans, start=1):
                files = ChunkFiles(
                    input_png=input_dir / f"chunk_{plan.stem}_in.png",
                    output_png=output_dir / f"chunk_{plan.stem}_out.png",
                    center_png=center_dir / f"chunk_{plan.stem}_center.png",
                )
                if verify_png_size(files.center_png, (plan.useful_width, plan.useful_height)):
                    continue
                t0 = time.time()
                ensure_chunk_center(
                    manifest=manifest,
                    tile_dir=tile_dir,
                    tiles_present=tiles_present,
                    plan=plan,
                    files=files,
                    y_direction=y_direction,
                    exe=exe,
                    model_dir=model_dir,
                    noise=args.noise,
                    tile_size=args.tile_size,
                    jobs=args.jobs,
                    gpu=gpu,
                    extra_args=args.extra_waifu_args,
                    temp_compression=args.temp_compression,
                    keep_temp=args.keep_temp,
                )
                progress.update(1)
                processed_this_run += 1
                elapsed = time.time() - start_time
                remaining = progress.total - progress.n
                rate = processed_this_run / elapsed if elapsed > 0 else 0.0
                eta = remaining / rate if rate > 0 else 0.0
                progress.set_postfix_str(
                    f"last={human_duration(time.time()-t0)} eta={human_duration(eta)}"
                )

    print(f"Stitching final PNG to {args.output}")
    for plan in plans:
        center = center_files[(plan.row, plan.col)]
        if not verify_png_size(center, (plan.useful_width, plan.useful_height)):
            raise ToolError(f"Missing or bad center chunk: {center}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stitch_centers_to_png(
        output=args.output,
        plans=plans,
        center_files=center_files,
        width=width,
        height=height,
        compression=args.final_compression,
        row_order_mode=args.final_row_order,
    )
    print(f"Done: {args.output}")

    if args.clean_centers_after:
        shutil.rmtree(work_root, ignore_errors=True)
        print(f"Removed temporary chunk workspace: {work_root}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
    except ToolError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)