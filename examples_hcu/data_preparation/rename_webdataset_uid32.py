#!/usr/bin/env python3
"""Normalize img2dataset shards for prepare_datacomp_energon.py.

The official DataComp converter expects:
- a 32-character lowercase hexadecimal UID in both the tar key and JSON;
- JSON fields uid, key, status and face_bboxes;
- a valid JPEG image.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    """Write a tar member with deterministic metadata."""
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    archive.addfile(info, io.BytesIO(data))


def convert(src_dir: Path, dst_dir: Path) -> None:
    """Convert input shards to the DataComp WebDataset format."""
    dst_dir.mkdir(parents=True, exist_ok=True)

    for src_tar in sorted(src_dir.glob("*.tar")):
        dst_tar = dst_dir / src_tar.name
        samples: dict[str, dict[str, tarfile.TarInfo]] = {}

        with tarfile.open(src_tar, "r") as reader:
            for member in reader:
                if not member.isfile():
                    continue
                path = Path(member.name)
                suffix = path.suffix.lower()
                if suffix not in IMAGE_SUFFIXES | {".json", ".txt"}:
                    continue
                samples.setdefault(path.stem, {})[suffix] = member

            with tarfile.open(dst_tar, "w", format=tarfile.GNU_FORMAT) as writer:
                for old_key, members in sorted(samples.items()):
                    if ".json" not in members or ".txt" not in members:
                        continue

                    image_suffix = next(
                        (suffix for suffix in IMAGE_SUFFIXES if suffix in members),
                        None,
                    )
                    if image_suffix is None:
                        continue

                    image_bytes = reader.extractfile(members[image_suffix]).read()
                    metadata = json.loads(reader.extractfile(members[".json"]).read().decode("utf-8"))
                    caption = reader.extractfile(members[".txt"]).read().decode("utf-8")

                    new_key = hashlib.md5(f"{src_tar.stem}:{old_key}".encode()).hexdigest()

                    with Image.open(io.BytesIO(image_bytes)) as image:
                        image = image.convert("RGB")
                        width, height = image.size
                        encoded = io.BytesIO()
                        image.save(encoded, format="JPEG", quality=95)
                        jpeg_bytes = encoded.getvalue()

                    metadata["uid"] = new_key
                    metadata["key"] = new_key
                    metadata["caption"] = caption
                    metadata["status"] = "success"
                    metadata["face_bboxes"] = []
                    metadata["width"] = width
                    metadata["height"] = height
                    metadata.setdefault("original_width", width)
                    metadata.setdefault("original_height", height)

                    add_bytes(writer, f"{new_key}.jpg", jpeg_bytes)
                    add_bytes(
                        writer,
                        f"{new_key}.json",
                        json.dumps(
                            metadata,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode("utf-8"),
                    )
                    add_bytes(writer, f"{new_key}.txt", caption.encode("utf-8"))

        print(dst_tar)


def main() -> None:
    """Parse the directories and convert the shards."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--dst-dir", type=Path, required=True)
    args = parser.parse_args()
    convert(args.src_dir, args.dst_dir)


if __name__ == "__main__":
    main()
