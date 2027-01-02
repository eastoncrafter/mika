#!/usr/bin/env python3
"""Download and stitch the AppSample Teyvat tile pyramid into one full-resolution PNG.

The tool reads the current tile URL, zoom range and tile bounds straight from the
live map page (falling back to probing when --tile-url pins another version), downloads
maximum-zoom tiles concurrently, and writes a large PNG without allocating the
entire final image in RAM.

When the site publishes a new map version, the previous version's tiles and
manifest are moved to <workspace>/archive/<version>/ and the new map is downloaded.
Pass --tile-url to pin a specific (e.g. historical) version instead.
"""

from __future__ import annotations

import argparse
import binascii
import json
import math
import os
import re
import shutil
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence, TypeVar
from urllib.parse import urlsplit

import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

try:
    import numpy as np
except ImportError:  # The stitcher still works, but PNG compression is usually worse.
    np = None


DEFAULT_SITE_URL = "https://genshin-impact-map.appsample.com/?map=teyvat"
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0 Safari/537.36"
    ),
}
SOURCE_MARKER = "source.json"
TEMPLATE_RE = re.compile(
    r"https?://[^\"'\\\s]+/map-teyvat/[^\"'\\\s/]+/\{z\}/tile[-_]\{x\}_\{y\}"
    r"\.(?:png|jpe?g|webp)(?:\?[^\"'\\\s]*)?",
    re.IGNORECASE,
)
TILES_KEY_RE = re.compile(r"\\?\"tiles\\?\"\s*:\s*\{")
TILE_RE = re.compile(
    r"^(?P<prefix>https?://.+?/map-teyvat/[^/?#]+/)"
    r"(?P<zoom>-?\d+)/tile[-_](?P<x>-?\d+)_(?P<y>-?\d+)"
    r"(?P<suffix>\.(?:png|jpe?g|webp)(?:\?[^#]*)?)$",
    re.IGNORECASE,
)


class ToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class TilePattern:
    prefix: str
    suffix: str
    sample_zoom: int
    sample_x: int
    sample_y: int

    @classmethod
    def from_url(cls, url: str) -> "TilePattern":
        match = TILE_RE.match(url)
        if not match:
            raise ValueError(f"Not a recognized Teyvat tile URL: {url}")
        return cls(
            prefix=match.group("prefix"),
            suffix=match.group("suffix"),
            sample_zoom=int(match.group("zoom")),
            sample_x=int(match.group("x")),
            sample_y=int(match.group("y")),
        )

    @classmethod
    def from_template(cls, template: str, z: int, x: int, y: int) -> "TilePattern":
        url = template.replace("{z}", str(z)).replace("{x}", str(x)).replace("{y}", str(y))
        return cls.from_url(url)

    @property
    def version(self) -> str:
        """Filesystem-safe version label, e.g. 'v72-rc1' from .../map-teyvat/v72-rc1/."""
        label = self.prefix.rstrip("/").rsplit("/", 1)[-1]
        return re.sub(r"[^A-Za-z0-9._-]+", "_", label) or "unknown"

    @property
    def extension(self) -> str:
        return Path(urlsplit("x" + self.suffix).path).suffix.lower() or ".img"

    @property
    def template(self) -> str:
        return f"{self.prefix}{{z}}/tile-{{x}}_{{y}}{self.suffix}"

    @property
    def identity(self) -> tuple[str, str]:
        return self.prefix, self.suffix

    def url(self, z: int, x: int, y: int) -> str:
        return f"{self.prefix}{z}/tile-{x}_{y}{self.suffix}"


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

    def pattern(self) -> TilePattern:
        first_x, first_y = self.tiles[0]
        return TilePattern(
            prefix=self.tile_prefix,
            suffix=self.tile_suffix,
            sample_zoom=self.max_zoom,
            sample_x=first_x,
            sample_y=first_y,
        )


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.interval = 0.0 if requests_per_second <= 0 else 1.0 / requests_per_second
        self.lock = threading.Lock()
        self.next_allowed = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_allowed - now)
            self.next_allowed = max(now, self.next_allowed) + self.interval
        if delay:
            time.sleep(delay)


class TileHTTP:
    def __init__(
        self,
        pattern: TilePattern,
        site_url: str,
        requests_per_second: float,
        timeout: float,
        retries: int,
        verify_images: bool = False,
    ) -> None:
        self.pattern = pattern
        self.site_url = site_url
        self.timeout = timeout
        self.retries = retries
        self.verify_images = verify_images
        self.rate_limiter = RateLimiter(requests_per_second)
        self.local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self.local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/126.0 Safari/537.36"
                    ),
                    "Referer": self.site_url,
                    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
                }
            )
            self.local.session = session
        return session

    def _request(self, method: str, url: str, *, stream: bool = False) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            self.rate_limiter.wait()
            try:
                response = self._session().request(
                    method,
                    url,
                    timeout=(10, self.timeout),
                    stream=stream,
                    allow_redirects=True,
                )
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    retry_after = response.headers.get("Retry-After")
                    response.close()
                    if attempt >= self.retries:
                        return response
                    if retry_after and retry_after.isdigit():
                        time.sleep(float(retry_after))
                    else:
                        time.sleep(min(8.0, 0.75 * (2**attempt)))
                    continue
                return response
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.retries:
                    raise
                time.sleep(min(8.0, 0.75 * (2**attempt)))
        raise ToolError(f"Request failed for {url}: {last_error}")

    @staticmethod
    def _looks_like_image(response: requests.Response) -> bool:
        content_type = response.headers.get("Content-Type", "").lower()
        content_length = response.headers.get("Content-Length")
        if response.status_code != 200:
            return False
        if content_length and content_length.isdigit() and int(content_length) == 0:
            return False
        return not content_type or content_type.startswith("image/") or "octet-stream" in content_type

    def exists(self, z: int, x: int, y: int) -> bool:
        url = self.pattern.url(z, x, y)
        response = self._request("HEAD", url)
        try:
            if response.status_code in (403, 405) or (
                response.status_code == 200 and not response.headers.get("Content-Type")
            ):
                response.close()
                response = self._request("GET", url, stream=True)
            return self._looks_like_image(response)
        finally:
            response.close()

    def download(self, z: int, x: int, y: int, destination: Path) -> bool:
        if verify_tile_file(destination, thorough=self.verify_images):
            return True
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(destination.suffix + ".part")
        temp.unlink(missing_ok=True)

        url = self.pattern.url(z, x, y)
        response = self._request("GET", url, stream=True)
        try:
            if response.status_code == 404:
                return False
            if not self._looks_like_image(response):
                if response.status_code in (401, 403):
                    raise ToolError(
                        f"CDN denied tile access ({response.status_code}) for {url}. "
                        "Try a lower request rate or pass a fresh --tile-url copied from DevTools."
                    )
                return False
            with temp.open("wb") as output:
                for chunk in response.iter_content(chunk_size=256 * 1024):
                    if chunk:
                        output.write(chunk)
            if not verify_tile_file(temp, thorough=self.verify_images):
                temp.unlink(missing_ok=True)
                raise ToolError(f"Downloaded data was not a valid image: {url}")
            os.replace(temp, destination)
            return True
        finally:
            response.close()
            temp.unlink(missing_ok=True)


def verify_tile_file(path: Path, thorough: bool = False) -> bool:
    """Validate cached/downloaded tiles cheaply unless thorough verification is requested."""
    try:
        if not path.is_file() or path.stat().st_size < 64:
            return False
        with path.open("rb") as file_obj:
            header = file_obj.read(16)
            if header.startswith(b"\xff\xd8\xff"):
                file_obj.seek(-2, os.SEEK_END)
                valid_magic = file_obj.read(2) == b"\xff\xd9"
            elif header.startswith(b"\x89PNG\r\n\x1a\n"):
                valid_magic = True
            elif header.startswith(b"RIFF") and header[8:12] == b"WEBP":
                valid_magic = True
            else:
                valid_magic = False
        if not valid_magic:
            return False
        if thorough:
            with Image.open(path) as image:
                image.verify()
        return True
    except (OSError, UnidentifiedImageError):
        return False


def tile_path(tile_dir: Path, pattern: TilePattern, z: int, x: int, y: int) -> Path:
    return tile_dir / str(z) / f"tile_{x}_{y}{pattern.extension}"


@dataclass
class SiteTileConfig:
    """What the live map page says about its current Teyvat tile set."""

    pattern: TilePattern
    min_zoom: int | None = None
    max_zoom: int | None = None
    tile_size: int | None = None
    tile_bounds: dict[int, dict[str, int]] | None = None


def _extract_braced(text: str, open_index: int) -> str:
    depth = 0
    for index in range(open_index, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_index : index + 1]
    raise ValueError("Unbalanced braces in tile config")


def _parse_tiles_object(html: str, template_start: int) -> dict | None:
    """Decode the `"tiles": {...}` object that contains the Teyvat urlTemplate.

    The map page is a Next.js app, so the config usually sits JSON-escaped inside a
    script string (\\"tiles\\":{...}). Both escaped and plain JSON are handled.
    """
    keys = list(TILES_KEY_RE.finditer(html, 0, template_start))
    if not keys:
        return None
    raw = _extract_braced(html, keys[-1].end() - 1)
    if '\\"' in raw:
        raw = json.loads('"' + raw + '"')
    data = json.loads(raw)
    return data if isinstance(data, dict) else None


def _bounds_from_site(raw: object) -> dict[int, dict[str, int]]:
    bounds: dict[int, dict[str, int]] = {}
    if not isinstance(raw, dict):
        return bounds
    for zoom, box in raw.items():
        try:
            bounds[int(zoom)] = {
                "min_x": int(box["minX"]),
                "max_x": int(box["maxX"]),
                "min_y": int(box["minY"]),
                "max_y": int(box["maxY"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return bounds


def discover_from_site_html(site_url: str, timeout: float) -> SiteTileConfig:
    """Read the current tile template, zoom range and bounds from the map page itself."""
    try:
        response = requests.get(site_url, headers=REQUEST_HEADERS, timeout=(10, timeout))
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ToolError(f"Could not load {site_url}: {exc}") from exc
    html = response.text

    match = TEMPLATE_RE.search(html)
    if not match:
        raise ToolError("The map page did not contain a Teyvat tile URL template")
    template = match.group(0)

    config: dict = {}
    try:
        config = _parse_tiles_object(html, match.start()) or {}
        if "/map-teyvat/" not in str(config.get("urlTemplate", "")):
            config = {}
    except (ValueError, json.JSONDecodeError):
        config = {}

    tile_bounds = _bounds_from_site(config.get("tileBounds"))
    max_zoom = config.get("maxZoom")
    max_zoom = int(max_zoom) if isinstance(max_zoom, (int, float)) else None
    min_zoom = config.get("minZoom")
    min_zoom = int(min_zoom) if isinstance(min_zoom, (int, float)) else None
    tile_size = config.get("tileSize")
    tile_size = int(tile_size) if isinstance(tile_size, (int, float)) else None

    # Sample tile: (0, 0) at max zoom, clamped into the published bounds.
    sample_zoom = max_zoom if max_zoom is not None else 15
    sample_x = sample_y = 0
    box = tile_bounds.get(sample_zoom)
    if box:
        sample_x = min(max(0, box["min_x"]), box["max_x"])
        sample_y = min(max(0, box["min_y"]), box["max_y"])
    pattern = TilePattern.from_template(template, sample_zoom, sample_x, sample_y)

    return SiteTileConfig(
        pattern=pattern,
        min_zoom=min_zoom,
        max_zoom=max_zoom,
        tile_size=tile_size,
        tile_bounds=tile_bounds or None,
    )


# ---------------------------------------------------------------------------
# Workspace version tracking
# ---------------------------------------------------------------------------


def read_source_marker(tile_dir: Path) -> tuple[str, str] | None:
    marker = tile_dir / SOURCE_MARKER
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return str(data["tile_prefix"]), str(data["tile_suffix"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_source_marker(tile_dir: Path, pattern: TilePattern) -> None:
    tile_dir.mkdir(parents=True, exist_ok=True)
    payload = {"tile_prefix": pattern.prefix, "tile_suffix": pattern.suffix, "version": pattern.version}
    (tile_dir / SOURCE_MARKER).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def workspace_identity(tile_dir: Path, manifest_path: Path) -> tuple[str, str] | None:
    """Which tile set the cached files belong to: the marker, else the saved manifest."""
    marker = read_source_marker(tile_dir)
    if marker is not None:
        return marker
    if manifest_path.exists():
        try:
            manifest = load_manifest(manifest_path)
            return manifest.tile_prefix, manifest.tile_suffix
        except (OSError, ValueError, TypeError, ToolError):
            return None
    return None


def has_cached_tiles(tile_dir: Path) -> bool:
    if not tile_dir.is_dir():
        return False
    return any(entry.name != SOURCE_MARKER for entry in tile_dir.iterdir())


def archive_workspace(workspace: Path, tile_dir: Path, manifest_path: Path, label: str) -> Path:
    """Move an older version's tiles and manifest aside so they are never mixed with new ones."""
    archive_root = workspace / "archive"
    destination = archive_root / label
    counter = 2
    while destination.exists():
        destination = archive_root / f"{label}-{counter}"
        counter += 1
    destination.mkdir(parents=True)
    if tile_dir.exists():
        shutil.move(str(tile_dir), str(destination / tile_dir.name))
    if manifest_path.exists():
        shutil.move(str(manifest_path), str(destination / manifest_path.name))
    return destination


def version_label(identity: tuple[str, str]) -> str:
    prefix, suffix = identity
    return TilePattern(prefix, suffix, 0, 0, 0).version


def project_coord(x: int, y: int, source_zoom: int, target_zoom: int) -> tuple[int, int]:
    if target_zoom > source_zoom:
        raise ValueError("Projection to a higher zoom is ambiguous")
    for _ in range(source_zoom - target_zoom):
        x //= 2
        y //= 2
    return x, y


def find_min_zoom(http: TileHTTP, seed: TilePattern, forced_min: int | None) -> tuple[int, int, int]:
    z, x, y = seed.sample_zoom, seed.sample_x, seed.sample_y
    if forced_min is not None:
        if forced_min > z:
            raise ToolError("--min-zoom cannot exceed the sample tile zoom")
        return forced_min, *project_coord(x, y, z, forced_min)

    while z > 0:
        parent_x, parent_y = x // 2, y // 2
        if not http.exists(z - 1, parent_x, parent_y):
            break
        z, x, y = z - 1, parent_x, parent_y
    return z, x, y


def find_valid_descendant(
    http: TileHTTP,
    source_zoom: int,
    source_x: int,
    source_y: int,
    target_zoom: int,
) -> tuple[int, int]:
    """Follow one valid branch instead of scanning complete intermediate zoom levels."""
    if target_zoom < source_zoom:
        return project_coord(source_x, source_y, source_zoom, target_zoom)
    z, x, y = source_zoom, source_x, source_y
    while z < target_zoom:
        children = [(x * 2 + dx, y * 2 + dy) for dy in (0, 1) for dx in (0, 1)]
        valid = next((coord for coord in children if http.exists(z + 1, *coord)), None)
        if valid is None:
            raise ToolError(
                f"No valid descendant of tile ({x}, {y}) exists at zoom {z + 1}; "
                "the supplied --max-zoom may be wrong."
            )
        z += 1
        x, y = valid
    return x, y


def find_max_zoom(http: TileHTTP, seed: TilePattern, forced_max: int | None, cap: int) -> tuple[int, int, int]:
    z, x, y = seed.sample_zoom, seed.sample_x, seed.sample_y
    if forced_max is not None:
        target_x, target_y = find_valid_descendant(http, z, x, y, forced_max)
        return forced_max, target_x, target_y

    while z < cap:
        children = [(x * 2 + dx, y * 2 + dy) for dy in (0, 1) for dx in (0, 1)]
        valid = next((coord for coord in children if http.exists(z + 1, *coord)), None)
        if valid is None:
            break
        z += 1
        x, y = valid
    return z, x, y


def _find_rect_edge(
    http: TileHTTP,
    zoom: int,
    seed_x: int,
    seed_y: int,
    axis: str,
    direction: int,
) -> int:
    """Find a contiguous rectangular tile edge using exponential then binary search."""
    if axis not in {"x", "y"} or direction not in {-1, 1}:
        raise ValueError("Bad rectangle edge search parameters")

    def exists_at(distance: int) -> bool:
        x = seed_x + direction * distance if axis == "x" else seed_x
        y = seed_y + direction * distance if axis == "y" else seed_y
        return http.exists(zoom, x, y)

    valid_distance = 0
    invalid_distance = 1
    while exists_at(invalid_distance):
        valid_distance = invalid_distance
        invalid_distance *= 2

    low = valid_distance + 1
    high = invalid_distance - 1
    while low <= high:
        middle = (low + high) // 2
        if exists_at(middle):
            valid_distance = middle
            low = middle + 1
        else:
            high = middle - 1

    origin = seed_x if axis == "x" else seed_y
    return origin + direction * valid_distance


def discover_rectangular_bounds(
    http: TileHTTP,
    zoom: int,
    seed_x: int,
    seed_y: int,
) -> dict[str, int]:
    """Discover a full rectangular grid in O(log width + log height) probes."""
    if not http.exists(zoom, seed_x, seed_y):
        raise ToolError(f"Rectangle seed tile ({seed_x}, {seed_y}) is not valid at zoom {zoom}")

    jobs = {
        "min_x": ("x", -1),
        "max_x": ("x", 1),
        "min_y": ("y", -1),
        "max_y": ("y", 1),
    }
    bounds: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            name: pool.submit(_find_rect_edge, http, zoom, seed_x, seed_y, axis, direction)
            for name, (axis, direction) in jobs.items()
        }
        for name, future in futures.items():
            bounds[name] = future.result()

    corners = [
        (bounds["min_x"], bounds["min_y"]),
        (bounds["min_x"], bounds["max_y"]),
        (bounds["max_x"], bounds["min_y"]),
        (bounds["max_x"], bounds["max_y"]),
    ]
    if not all(http.exists(zoom, x, y) for x, y in corners):
        raise ToolError(
            "The maximum-zoom tiles are not one contiguous rectangle. "
            "Rerun with --discovery pyramid, or provide explicit --bounds."
        )
    return bounds


def iter_bounds(bounds: dict[str, int]) -> Iterator[tuple[int, int]]:
    for y in range(bounds["min_y"], bounds["max_y"] + 1):
        for x in range(bounds["min_x"], bounds["max_x"] + 1):
            yield x, y


def download_rectangle(
    http: TileHTTP,
    pattern: TilePattern,
    zoom: int,
    bounds: dict[str, int],
    tile_dir: Path,
    workers: int,
) -> set[tuple[int, int]]:
    total = (bounds["max_x"] - bounds["min_x"] + 1) * (bounds["max_y"] - bounds["min_y"] + 1)
    valid = parallel_map(
        iter_bounds(bounds),
        workers,
        f"Downloading zoom {zoom}",
        lambda coord: http.download(
            zoom,
            coord[0],
            coord[1],
            tile_path(tile_dir, pattern, zoom, coord[0], coord[1]),
        ),
        total=total,
    )
    return set(valid)


T = TypeVar("T")


def parallel_map(
    items: Iterable[T],
    workers: int,
    description: str,
    function: Callable[[T], bool],
    total: int | None = None,
) -> list[T]:
    """Run a bounded number of futures so huge tile sets do not allocate one Future per tile."""
    if total is None and isinstance(items, Sequence):
        total = len(items)
    iterator = iter(items)
    valid: list[T] = []
    in_flight_limit = max(workers * 4, workers)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: dict[Future[bool], T] = {}

        def fill() -> None:
            while len(pending) < in_flight_limit:
                try:
                    item = next(iterator)
                except StopIteration:
                    return
                pending[pool.submit(function, item)] = item

        fill()
        if not pending:
            return valid

        with tqdm(total=total, desc=description, unit="tile") as progress:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    item = pending.pop(future)
                    try:
                        if future.result():
                            valid.append(item)
                    except Exception:
                        for queued in pending:
                            queued.cancel()
                        raise
                    finally:
                        progress.update(1)
                fill()
    return valid


def scan_root_tiles(
    http: TileHTTP,
    captured: Sequence[TilePattern],
    min_zoom: int,
    fallback_center: tuple[int, int],
    radius: int,
    workers: int,
) -> set[tuple[int, int]]:
    centers: set[tuple[int, int]] = {fallback_center}
    for tile in captured:
        if tile.sample_zoom >= min_zoom:
            centers.add(project_coord(tile.sample_x, tile.sample_y, tile.sample_zoom, min_zoom))

    min_x = min(x for x, _ in centers) - radius
    max_x = max(x for x, _ in centers) + radius
    min_y = min(y for _, y in centers) - radius
    max_y = max(y for _, y in centers) + radius
    candidates = [(x, y) for y in range(min_y, max_y + 1) for x in range(min_x, max_x + 1)]
    valid = parallel_map(
        candidates,
        workers,
        f"Scanning zoom {min_zoom}",
        lambda coord: http.exists(min_zoom, coord[0], coord[1]),
    )
    if not valid:
        raise ToolError(
            "The root scan found no tiles. Increase --root-radius or pass --min-zoom/--max-zoom manually."
        )

    # Warn when content touches the scan boundary, which usually means the radius was too small.
    touched = [
        (x, y)
        for x, y in valid
        if x in (min_x, max_x) or y in (min_y, max_y)
    ]
    if touched:
        print(
            "Warning: valid root tiles touched the root-scan boundary. "
            "Rerun with a larger --root-radius to rule out omitted regions.",
            file=sys.stderr,
        )
    return set(valid)


def iter_max_zoom_descendants(
    roots: set[tuple[int, int]], min_zoom: int, max_zoom: int
) -> Iterator[tuple[int, int]]:
    scale = 1 << (max_zoom - min_zoom)
    for root_y, root_x in sorted((y, x) for x, y in roots):
        start_x = root_x * scale
        start_y = root_y * scale
        for y in range(start_y, start_y + scale):
            for x in range(start_x, start_x + scale):
                yield x, y


def download_full_resolution_direct(
    http: TileHTTP,
    pattern: TilePattern,
    roots: set[tuple[int, int]],
    min_zoom: int,
    max_zoom: int,
    tile_dir: Path,
    workers: int,
    max_direct_candidates: int,
) -> set[tuple[int, int]]:
    """Skip as many intermediate HEAD-probe levels as practical, then GET max zoom directly."""
    current = roots
    current_zoom = min_zoom

    while current_zoom < max_zoom:
        remaining = max_zoom - current_zoom
        projected = len(current) * (1 << (2 * remaining))
        if projected <= max_direct_candidates:
            break
        next_zoom = current_zoom + 1
        candidates = (
            (x * 2 + dx, y * 2 + dy)
            for x, y in current
            for dy in (0, 1)
            for dx in (0, 1)
        )
        valid = parallel_map(
            candidates,
            workers,
            f"Pruning zoom {next_zoom}",
            lambda coord, zoom=next_zoom: http.exists(zoom, coord[0], coord[1]),
            total=len(current) * 4,
        )
        current = set(valid)
        current_zoom = next_zoom
        if not current:
            raise ToolError(f"Tile pruning produced no valid tiles at zoom {current_zoom}")
        print(f"Zoom {current_zoom}: {len(current):,} valid tiles after pruning")

    scale = 1 << (max_zoom - current_zoom)
    total = len(current) * scale * scale
    print(
        f"Direct strategy: trying {total:,} maximum-zoom coordinates with {workers} workers; "
        "404 responses are treated as empty tiles."
    )
    valid = parallel_map(
        iter_max_zoom_descendants(current, current_zoom, max_zoom),
        workers,
        f"Downloading zoom {max_zoom}",
        lambda coord: http.download(
            max_zoom,
            coord[0],
            coord[1],
            tile_path(tile_dir, pattern, max_zoom, coord[0], coord[1]),
        ),
        total=total,
    )
    return set(valid)


def discover_full_resolution_tiles(
    http: TileHTTP,
    pattern: TilePattern,
    roots: set[tuple[int, int]],
    min_zoom: int,
    max_zoom: int,
    tile_dir: Path,
    workers: int,
    keep_pyramid: bool,
) -> set[tuple[int, int]]:
    current = roots
    if min_zoom == max_zoom:
        candidates = sorted(current)
        valid = parallel_map(
            candidates,
            workers,
            f"Downloading zoom {max_zoom}",
            lambda coord: http.download(
                max_zoom,
                coord[0],
                coord[1],
                tile_path(tile_dir, pattern, max_zoom, coord[0], coord[1]),
            ),
        )
        return set(valid)

    for z in range(min_zoom + 1, max_zoom + 1):
        candidates = sorted(
            {
                (x * 2 + dx, y * 2 + dy)
                for x, y in current
                for dy in (0, 1)
                for dx in (0, 1)
            }
        )
        if z == max_zoom or keep_pyramid:
            valid = parallel_map(
                candidates,
                workers,
                f"Downloading zoom {z}",
                lambda coord, zoom=z: http.download(
                    zoom,
                    coord[0],
                    coord[1],
                    tile_path(tile_dir, pattern, zoom, coord[0], coord[1]),
                ),
            )
        else:
            valid = parallel_map(
                candidates,
                workers,
                f"Walking zoom {z}",
                lambda coord, zoom=z: http.exists(zoom, coord[0], coord[1]),
            )
        current = set(valid)
        if not current:
            raise ToolError(f"Tile traversal produced no valid tiles at zoom {z}")
        print(f"Zoom {z}: {len(current):,} valid tiles")
    return current


def ensure_manifest_tiles(
    http: TileHTTP,
    pattern: TilePattern,
    coords: set[tuple[int, int]],
    max_zoom: int,
    tile_dir: Path,
    workers: int,
) -> None:
    missing = [
        coord
        for coord in sorted(coords)
        if not verify_tile_file(
            tile_path(tile_dir, pattern, max_zoom, coord[0], coord[1]),
            thorough=http.verify_images,
        )
    ]
    if not missing:
        return
    valid = parallel_map(
        missing,
        workers,
        f"Resuming zoom {max_zoom}",
        lambda coord: http.download(
            max_zoom,
            coord[0],
            coord[1],
            tile_path(tile_dir, pattern, max_zoom, coord[0], coord[1]),
        ),
    )
    if len(valid) != len(missing):
        raise ToolError(
            f"Only {len(valid):,} of {len(missing):,} manifest tiles could be restored. "
            "Use --refresh if the site changed tile versions."
        )


def inspect_tile_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def png_chunk(file_obj: object, kind: bytes, data: bytes) -> None:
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
        self.rows_written = 0

    def __enter__(self) -> "StreamingPNG":
        self.file = self.output.open("wb")
        self.file.write(b"\x89PNG\r\n\x1a\n")
        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 6, 0, 0, 0)
        png_chunk(self.file, b"IHDR", ihdr)
        self.compressor = zlib.compressobj(self.compression, zlib.DEFLATED, 15)
        return self

    def _flush_chunks(self, force: bool = False) -> None:
        assert self.file is not None
        while len(self.buffer) >= self.chunk_size or (force and self.buffer):
            size = min(len(self.buffer), self.chunk_size)
            block = bytes(self.buffer[:size])
            del self.buffer[:size]
            png_chunk(self.file, b"IDAT", block)

    def write_row(self, rgba_row: bytes) -> None:
        if len(rgba_row) != self.width * 4:
            raise ToolError(
                f"Bad scanline length: got {len(rgba_row)}, expected {self.width * 4}"
            )
        assert self.compressor is not None
        if np is not None:
            pixels = np.frombuffer(rgba_row, dtype=np.uint8)
            filtered = pixels.copy()
            filtered[4:] = filtered[4:] - filtered[:-4]
            scanline = b"\x01" + filtered.tobytes()
        else:
            scanline = b"\x00" + rgba_row
        compressed = self.compressor.compress(scanline)
        if compressed:
            self.buffer.extend(compressed)
            self._flush_chunks()
        self.rows_written += 1

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self.file is None:
            return
        try:
            if exc_type is None:
                assert self.compressor is not None
                self.buffer.extend(self.compressor.flush())
                self._flush_chunks(force=True)
                png_chunk(self.file, b"IEND", b"")
        finally:
            self.file.close()


def iter_stitched_rows(
    coords: set[tuple[int, int]],
    tile_dir: Path,
    pattern: TilePattern,
    zoom: int,
    bounds: dict[str, int],
    tile_width: int,
    tile_height: int,
    workers: int,
    tile_y_direction: str,
) -> Iterator[bytes]:
    transparent = bytes(tile_width * tile_height * 4)
    stride = tile_width * 4

    def load_tile(coord: tuple[int, int]) -> bytes:
        tile_x, tile_y = coord
        if (tile_x, tile_y) not in coords:
            return transparent
        path = tile_path(tile_dir, pattern, zoom, tile_x, tile_y)
        with Image.open(path) as image:
            if image.size != (tile_width, tile_height):
                raise ToolError(
                    f"Tile {path} has size {image.size}; expected {(tile_width, tile_height)}"
                )
            return image.convert("RGBA").tobytes()

    if tile_y_direction == "up":
        # AppSample's tile Y coordinate increases upward, while PNG rows increase downward.
        tile_y_values = range(bounds["max_y"], bounds["min_y"] - 1, -1)
    elif tile_y_direction == "down":
        tile_y_values = range(bounds["min_y"], bounds["max_y"] + 1)
    else:
        raise ToolError(f"Unknown tile Y direction: {tile_y_direction}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for tile_y in tile_y_values:
            row_coords = [
                (tile_x, tile_y)
                for tile_x in range(bounds["min_x"], bounds["max_x"] + 1)
            ]
            row_tiles = list(pool.map(load_tile, row_coords))
            for local_y in range(tile_height):
                start = local_y * stride
                end = start + stride
                yield b"".join(tile[start:end] for tile in row_tiles)


def stitch_png(
    output: Path,
    coords: set[tuple[int, int]],
    tile_dir: Path,
    pattern: TilePattern,
    zoom: int,
    bounds: dict[str, int],
    tile_width: int,
    tile_height: int,
    compression: int,
    stitch_workers: int,
    tile_y_direction: str,
) -> None:
    columns = bounds["max_x"] - bounds["min_x"] + 1
    rows = bounds["max_y"] - bounds["min_y"] + 1
    width = columns * tile_width
    height = rows * tile_height
    raw_gib = width * height * 4 / (1024**3)

    print(f"Output dimensions: {width:,} x {height:,} pixels")
    print(f"Uncompressed RGBA size: {raw_gib:.2f} GiB")
    print("PNG is lossless, so the output can be much larger than the source JPEG tiles.")

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".part")
    temp.unlink(missing_ok=True)

    row_iterator = iter_stitched_rows(
        coords,
        tile_dir,
        pattern,
        zoom,
        bounds,
        tile_width,
        tile_height,
        stitch_workers,
        tile_y_direction,
    )
    total_scanlines = height
    try:
        with StreamingPNG(temp, width, height, compression) as writer:
            with tqdm(total=total_scanlines, desc="Stitching PNG", unit="row") as progress:
                for row in row_iterator:
                    writer.write_row(row)
                    progress.update(1)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


def save_manifest(path: Path, manifest: Manifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("w", encoding="utf-8") as file_obj:
        json.dump(asdict(manifest), file_obj, indent=2)
    os.replace(temp, path)


def load_manifest(path: Path) -> Manifest:
    with path.open("r", encoding="utf-8") as file_obj:
        data = json.load(file_obj)
    if data.get("schema") != 1:
        raise ToolError(f"Unsupported manifest schema in {path}")
    return Manifest(**data)


def compute_bounds(coords: set[tuple[int, int]]) -> dict[str, int]:
    return {
        "min_x": min(x for x, _ in coords),
        "max_x": max(x for x, _ in coords),
        "min_y": min(y for _, y in coords),
        "max_y": max(y for _, y in coords),
    }


def parse_bounds(values: Sequence[int] | None) -> dict[str, int] | None:
    if values is None:
        return None
    min_x, max_x, min_y, max_y = values
    if min_x > max_x or min_y > max_y:
        raise ToolError("Bounds must be ordered as MIN_X MAX_X MIN_Y MAX_Y")
    return {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download AppSample's full-resolution Teyvat map tiles and stitch them into one PNG."
    )
    parser.add_argument("--site-url", default=DEFAULT_SITE_URL)
    parser.add_argument(
        "--tile-url",
        help=(
            "Pin a specific tile set (e.g. a historical version) with one tile URL copied from "
            "DevTools. Optional: by default the current version is read from the site."
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Don't check the site for a newer map version; resume the saved manifest as-is.",
    )
    parser.add_argument("--workspace", type=Path, default=Path("teyvat_map_work"))
    parser.add_argument("--output", type=Path, default=Path("teyvat_latest.png"))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(16, (os.cpu_count() or 4) * 4)),
        help="Concurrent HTTP workers (default: based on CPU count, capped at 64).",
    )
    parser.add_argument(
        "--requests-per-second",
        type=float,
        default=0.0,
        help="Global request-rate cap across all workers; 0 disables throttling (default: 0).",
    )
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--root-radius", type=int, default=12)
    parser.add_argument("--min-zoom", type=int)
    parser.add_argument("--max-zoom", type=int)
    parser.add_argument("--max-zoom-cap", type=int, default=22)
    parser.add_argument(
        "--bounds",
        type=int,
        nargs=4,
        metavar=("MIN_X", "MAX_X", "MIN_Y", "MAX_Y"),
        help="Skip quadtree discovery and scan this rectangle at maximum zoom.",
    )
    parser.add_argument(
        "--discovery",
        choices=("rectangle", "pyramid"),
        default="rectangle",
        help=(
            "rectangle finds max-zoom edges directly in a few probes (default); "
            "pyramid performs the slower quadtree scan for non-rectangular tile sets."
        ),
    )
    parser.add_argument(
        "--strategy",
        choices=("direct", "probe"),
        default="direct",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--max-direct-candidates",
        type=int,
        default=500_000,
        help="Prune pyramid levels before a direct GET would exceed this many coordinates.",
    )
    parser.add_argument("--keep-pyramid", action="store_true")
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Run Pillow's full image verifier on every downloaded/cached tile (slower).",
    )
    parser.add_argument(
        "--stitch-workers",
        type=int,
        default=min(8, max(2, os.cpu_count() or 4)),
        help="Concurrent JPEG decoders used while stitching (default: up to 8).",
    )
    parser.add_argument(
        "--tile-y-direction",
        choices=("up", "down"),
        default="up",
        help=(
            "Direction in which tile Y coordinates increase. AppSample uses up, so rows "
            "are stitched from max Y to min Y (default: up)."
        ),
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--no-stitch", action="store_true")
    parser.add_argument(
        "--compression",
        type=int,
        choices=range(10),
        default=1,
        help="PNG zlib compression level. Use 0 for fastest stitching; default: 1.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ToolError("--workers must be at least 1")
    if args.root_radius < 0:
        raise ToolError("--root-radius cannot be negative")
    if args.stitch_workers < 1:
        raise ToolError("--stitch-workers must be at least 1")
    if args.max_direct_candidates < 1:
        raise ToolError("--max-direct-candidates must be at least 1")

    throttle = "unlimited" if args.requests_per_second <= 0 else f"{args.requests_per_second:g}/s global"
    print(f"HTTP concurrency: {args.workers} workers; request throttle: {throttle}")

    workspace: Path = args.workspace.resolve()
    tile_dir = workspace / "tiles"
    manifest_path = workspace / "manifest.json"
    manual_bounds = parse_bounds(args.bounds)

    # 1. Work out which tile set we *should* have: pinned via --tile-url, or whatever
    #    the live site publishes right now.
    site_cfg: SiteTileConfig | None = None
    current: TilePattern | None = None
    if args.tile_url:
        current = TilePattern.from_url(args.tile_url)
    elif not args.offline:
        print("Reading the current tile configuration from the live map...")
        try:
            site_cfg = discover_from_site_html(args.site_url, args.request_timeout)
            current = site_cfg.pattern
            print(f"Live map version: {current.version}")
        except ToolError as exc:
            if not manifest_path.exists():
                raise
            print(f"Warning: {exc}; using saved manifest.", file=sys.stderr)

    # 2. Never mix tiles from two versions: archive the old set when the version changed.
    if current is not None and (has_cached_tiles(tile_dir) or manifest_path.exists()):
        previous = workspace_identity(tile_dir, manifest_path)
        if previous != current.identity:
            label = version_label(previous) if previous else f"unknown-{time.strftime('%Y%m%d-%H%M%S')}"
            moved_to = archive_workspace(workspace, tile_dir, manifest_path, label)
            print(f"New map version {current.version}; previous tiles moved to: {moved_to}")

    reuse_manifest = manifest_path.exists() and not args.refresh
    if reuse_manifest:
        manifest = load_manifest(manifest_path)
        pattern = manifest.pattern()
        coords = {(x, y) for x, y in manifest.tiles}
        http = TileHTTP(
            pattern,
            args.site_url,
            args.requests_per_second,
            args.request_timeout,
            args.retries,
            args.verify_images,
        )
        print(f"Using saved manifest: {manifest_path}")
        write_source_marker(tile_dir, pattern)
        ensure_manifest_tiles(http, pattern, coords, manifest.max_zoom, tile_dir, args.workers)
    else:
        if current is None:
            raise ToolError("No saved manifest to resume; rerun without --offline or pass --tile-url.")
        captured = [current]
        pattern = current
        print(f"Tile template: {pattern.template}")
        write_source_marker(tile_dir, pattern)
        http = TileHTTP(
            pattern,
            args.site_url,
            args.requests_per_second,
            args.request_timeout,
            args.retries,
            args.verify_images,
        )

        site_max = site_cfg.max_zoom if site_cfg is not None else None
        if site_max is not None and (args.max_zoom is None or args.max_zoom == site_max):
            max_zoom = site_max
            max_seed_x, max_seed_y = pattern.sample_x, pattern.sample_y
        else:
            max_zoom, max_seed_x, max_seed_y = find_max_zoom(
                http, pattern, args.max_zoom, args.max_zoom_cap
            )

        default_min = pattern.sample_zoom
        if site_cfg is not None and site_cfg.min_zoom is not None:
            default_min = site_cfg.min_zoom
        site_rect = None
        if site_cfg is not None and site_cfg.tile_bounds and max_zoom == site_max:
            site_rect = site_cfg.tile_bounds.get(max_zoom)

        if manual_bounds is not None:
            min_zoom = args.min_zoom if args.min_zoom is not None else default_min
            print(f"Using explicit maximum zoom {max_zoom} bounds: {manual_bounds}")
            coords = download_rectangle(
                http, pattern, max_zoom, manual_bounds, tile_dir, args.workers
            )
        elif args.discovery == "rectangle" and site_rect is not None:
            min_zoom = args.min_zoom if args.min_zoom is not None else default_min
            columns = site_rect["max_x"] - site_rect["min_x"] + 1
            rows = site_rect["max_y"] - site_rect["min_y"] + 1
            print(
                "Detected maximum-zoom bounds: "
                f"x={site_rect['min_x']}..{site_rect['max_x']}, "
                f"y={site_rect['min_y']}..{site_rect['max_y']} "
                f"({columns} x {rows} = {columns * rows:,} coordinates)"
            )
            coords = download_rectangle(
                http, pattern, max_zoom, site_rect, tile_dir, args.workers
            )
        elif args.discovery == "rectangle":
            min_zoom = args.min_zoom if args.min_zoom is not None else default_min
            print(
                f"Maximum zoom: {max_zoom}; finding rectangular bounds directly "
                f"from seed ({max_seed_x}, {max_seed_y})..."
            )
            detected_bounds = discover_rectangular_bounds(
                http, max_zoom, max_seed_x, max_seed_y
            )
            columns = detected_bounds["max_x"] - detected_bounds["min_x"] + 1
            rows = detected_bounds["max_y"] - detected_bounds["min_y"] + 1
            print(
                "Detected maximum-zoom bounds: "
                f"x={detected_bounds['min_x']}..{detected_bounds['max_x']}, "
                f"y={detected_bounds['min_y']}..{detected_bounds['max_y']} "
                f"({columns} x {rows} = {columns * rows:,} coordinates)"
            )
            coords = download_rectangle(
                http, pattern, max_zoom, detected_bounds, tile_dir, args.workers
            )
        else:
            forced_min = args.min_zoom
            if forced_min is None and site_cfg is not None and site_cfg.min_zoom is not None:
                forced_min = min(site_cfg.min_zoom, pattern.sample_zoom)
            min_zoom, min_x, min_y = find_min_zoom(http, pattern, forced_min)
            if max_zoom < min_zoom:
                raise ToolError(f"Maximum zoom {max_zoom} is below minimum zoom {min_zoom}")
            print(f"Supported tile zoom range: {min_zoom} through {max_zoom}")
            roots = scan_root_tiles(
                http,
                captured,
                min_zoom,
                (min_x, min_y),
                args.root_radius,
                args.workers,
            )
            print(f"Zoom {min_zoom}: {len(roots):,} root tiles")
            if args.strategy == "direct" and not args.keep_pyramid:
                coords = download_full_resolution_direct(
                    http,
                    pattern,
                    roots,
                    min_zoom,
                    max_zoom,
                    tile_dir,
                    args.workers,
                    args.max_direct_candidates,
                )
            else:
                coords = discover_full_resolution_tiles(
                    http,
                    pattern,
                    roots,
                    min_zoom,
                    max_zoom,
                    tile_dir,
                    args.workers,
                    args.keep_pyramid,
                )

        if not coords:
            raise ToolError("No full-resolution tiles were downloaded")
        bounds = compute_bounds(coords)
        first_coord = next(iter(coords))
        first_path = tile_path(tile_dir, pattern, max_zoom, first_coord[0], first_coord[1])
        tile_width, tile_height = inspect_tile_size(first_path)
        manifest = Manifest(
            schema=1,
            site_url=args.site_url,
            tile_prefix=pattern.prefix,
            tile_suffix=pattern.suffix,
            min_zoom=min_zoom,
            max_zoom=max_zoom,
            tile_width=tile_width,
            tile_height=tile_height,
            bounds=bounds,
            tiles=[[x, y] for x, y in sorted(coords, key=lambda item: (item[1], item[0]))],
        )
        save_manifest(manifest_path, manifest)
        print(f"Saved manifest: {manifest_path}")

    if args.no_stitch:
        print(f"Tiles are ready in: {tile_dir}")
        return 0

    print(
        "Stitch orientation: "
        + ("max Y to min Y (AppSample coordinate system)" if args.tile_y_direction == "up" else "min Y to max Y")
    )
    stitch_png(
        args.output.resolve(),
        coords,
        tile_dir,
        pattern,
        manifest.max_zoom,
        manifest.bounds,
        manifest.tile_width,
        manifest.tile_height,
        args.compression,
        args.stitch_workers,
        args.tile_y_direction,
    )
    print(f"Finished: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
    except (ToolError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
