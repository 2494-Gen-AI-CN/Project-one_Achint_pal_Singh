"""Bounded, public-publisher conductor data loading without manual uploads.

The source ZIP contains gzip-compressed TARs. HTTP ranges avoid downloading the
entire archive, but each selected cable still requires sequential prefix reads.
Raw source images are cached with their hashes; they are not new photographs.
"""

import hashlib
import io
import json
import math
import tarfile
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SOURCE_URL = "https://donnees.solutions.hydroquebec.com/donnees-ouvertes/data/zip/CableInspect-AD.zip"
SOURCE_PAGE = "https://www.hydroquebec.com/documents-data/open-data/images-defects-electrical-conductor/"
EXPECTED_ARCHIVE_BYTES = 12_948_237_497
IMAGE_SIZE = 96


class PublicRangeFile(io.RawIOBase):
    """Seekable reader backed by verified HTTP byte ranges and a bounded cache."""

    def __init__(self, url=SOURCE_URL, block_size=8 * 1024 * 1024):
        self.url = url
        self.block_size = block_size
        self.position = 0
        self.block_start = -1
        self.block = b""
        self.downloaded_bytes = 0
        self.requests = 0
        _, total = self._request(0, 0)
        self.size = total
        if self.size != EXPECTED_ARCHIVE_BYTES:
            raise ValueError("Publisher archive version changed; re-audit the cohort.")

    def _request(self, start, end):
        request = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        for attempt in range(2):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    expected_prefix = f"bytes {start}-{end}/"
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not content_range.startswith(
                        expected_prefix
                    ):
                        raise ValueError(
                            "Publisher did not honor the bounded byte range."
                        )
                    total = int(content_range.rsplit("/", 1)[1])
                    content = response.read(end - start + 2)
                    if len(content) != end - start + 1:
                        raise ValueError("Incomplete publisher byte range.")
                    self.downloaded_bytes += len(content)
                    self.requests += 1
                    return content, total
            except (OSError, TimeoutError):
                if attempt:
                    raise
        raise RuntimeError("Unreachable range request state")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        target = (
            offset
            if whence == 0
            else self.position + offset
            if whence == 1
            else self.size + offset
        )
        if target < 0:
            raise ValueError("Negative source seek")
        self.position = target
        return target

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else size
        remaining = min(size, max(0, self.size - self.position))
        result = bytearray()
        while remaining:
            if (
                not self.block_start
                <= self.position
                < self.block_start + len(self.block)
            ):
                self.block_start = self.position
                end = min(self.size - 1, self.position + self.block_size - 1)
                self.block, _ = self._request(self.position, end)
            start = self.position - self.block_start
            amount = min(remaining, len(self.block) - start)
            result.extend(self.block[start : start + amount])
            self.position += amount
            remaining -= amount
        return bytes(result)


def annotation_plan(archive):
    """Fixed prefix protocol: train/val balanced; test is first128eligible frames."""
    plan = []
    for cable, split, per_class in [
        (1, "train", 64),
        (2, "validation", 32),
        (3, "test", None),
    ]:
        source = json.loads(archive.read(f"CableInspect-AD/cable_{cable}.json"))
        images = {image["id"]: image for image in source["images"]}
        anomaly_ids, quarantine_ids = set(), set()
        for annotation in source["annotations"]:
            image_id = annotation["image_id"]
            image = images[image_id]
            x, y, width, height = annotation["bbox"]
            if not all(math.isfinite(v) for v in [x, y, width, height]) or (
                x < 0
                or y < 0
                or width <= 0
                or height <= 0
                or x + width > image["width"]
                or y + height > image["height"]
            ):
                quarantine_ids.add(image_id)
            anomaly_ids.add(image_id)
        selected = Counter()
        for image in source["images"]:
            if image["id"] in quarantine_ids:
                continue
            label = int(image["id"] in anomaly_ids)
            if per_class is not None and selected[label] >= per_class:
                continue
            plan.append(
                {
                    "split": split,
                    "cable": cable,
                    "label": label,
                    "image_member": image["file_name"],
                    "container": f"CableInspect-AD/cable_{cable}.tar.gz",
                    "group": f"hydroquebec_cableinspect_ad:cable_{cable}",
                }
            )
            selected[label] += 1
            if (per_class is None and sum(selected.values()) == 128) or (
                per_class is not None and selected[0] == selected[1] == per_class
            ):
                break
        expected = 128 if per_class is None else per_class * 2
        if sum(selected.values()) != expected or not selected[0] or not selected[1]:
            raise ValueError(
                "Source does not satisfy the fixed two-class sampling protocol."
            )
    return plan


def prepare_public_data(
    cache_dir="p1_conductor_cache", expected_hashes=None, local_archive=None
):
    """Load an identical protocol from public source, or explicit local rehearsal ZIP."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    reader = PublicRangeFile() if local_archive is None else None
    source = reader if reader else Path(local_archive)
    with zipfile.ZipFile(source) as archive:
        plan = annotation_plan(archive)
        for name in ["license.txt", "readme.txt"]:
            (cache / name).write_bytes(archive.read("CableInspect-AD/" + name))
        for cable in [1, 2, 3]:
            selected = {
                row["image_member"]: row for row in plan if row["cable"] == cable
            }
            pending = {}
            for name, row in selected.items():
                path = cache / f"c{cable}_{Path(name).name}"
                row["cache_path"] = str(path)
                expected = (expected_hashes or {}).get(name)
                if not path.is_file() or (
                    expected
                    and hashlib.sha256(path.read_bytes()).hexdigest() != expected
                ):
                    pending[name] = row
            if pending:
                print(f"Loading fixed public source prefix: cable {cable}", flush=True)
                with archive.open(
                    f"CableInspect-AD/cable_{cable}.tar.gz"
                ) as compressed:
                    with tarfile.open(fileobj=compressed, mode="r|gz") as stream:
                        for member in stream:
                            if member.name not in pending:
                                continue
                            if not member.isfile() or member.size > 25_000_000:
                                raise ValueError("Unexpected source image member")
                            content = stream.extractfile(member).read()
                            row = pending[member.name]
                            expected = (expected_hashes or {}).get(member.name)
                            if (
                                expected
                                and hashlib.sha256(content).hexdigest() != expected
                            ):
                                raise ValueError(
                                    "Source photo differs from the audited original."
                                )
                            with Image.open(io.BytesIO(content)) as image:
                                image.load()
                            Path(row["cache_path"]).write_bytes(content)
                            del pending[member.name]
                            if not pending:
                                break
                if pending:
                    raise ValueError(
                        "Selected photographs missing from publisher archive"
                    )
    parts = {
        name: {"x": [], "y": [], "ids": [], "groups": []}
        for name in ["train", "validation", "test"]
    }
    for row in plan:
        content = Path(row["cache_path"]).read_bytes()
        row["sha256"] = hashlib.sha256(content).hexdigest()
        expected = (expected_hashes or {}).get(row["image_member"])
        if expected and expected != row["sha256"]:
            raise ValueError("Cached source photo fingerprint mismatch")
        with Image.open(io.BytesIO(content)) as image:
            pixels = np.asarray(
                ImageOps.pad(
                    ImageOps.exif_transpose(image).convert("RGB"),
                    (IMAGE_SIZE, IMAGE_SIZE),
                    color=(0, 0, 0),
                ),
                dtype=np.float32,
            )
        part = parts[row["split"]]
        part["x"].append(pixels)
        part["y"].append(row["label"])
        part["ids"].append(row["sha256"])
        part["groups"].append(row["group"])
    for part in parts.values():
        part["x"] = np.stack(part["x"])
        part["y"] = np.asarray(part["y"], dtype=np.float32)
    receipt = {
        "source_url": SOURCE_URL,
        "source_page": SOURCE_PAGE,
        "method": "original public HTTP range prefix"
        if reader
        else "local original archive rehearsal",
        "sample_protocol": "train first64/class Cable1; validation first32/class Cable2; test first128eligible Cable3; invalid bbox geometry excluded",
        "counts": {
            name: dict(Counter(int(y) for y in part["y"]))
            for name, part in parts.items()
        },
        "elapsed_seconds": time.perf_counter() - start,
        "network_bytes": reader.downloaded_bytes if reader else 0,
        "network_requests": reader.requests if reader else 0,
        "labels": "Source provisional appearance labels, not human-verified health",
        "license": "Embedded CC BY-NC-SA 4.0; public page differs; private noncommercial research only",
        "rows": plan,
    }
    receipt["cohort_sha256"] = hashlib.sha256(
        json.dumps(
            [
                {key: row[key] for key in ["split", "label", "image_member", "sha256"]}
                for row in plan
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    (cache / "cohort_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    return parts, receipt
