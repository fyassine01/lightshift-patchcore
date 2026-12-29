"""List the files inside the M2AD category zips without downloading them.

A zip file keeps its table of contents (the central directory) at its end.
This script reads only that part, with HTTP range requests, for each
category zip of the Hugging Face dataset Darren1988/M2AD, and compares the
listed images and masks with the official metadata (meta_unsupervised.json).

    python experiments/list_m2ad_archives.py <meta_unsupervised.json> \
        [--categories Dice Holder] [--out results/m2ad_metadata/archive_listing.json]

No image is decoded or stored. Each category costs a few megabytes.
"""
import argparse
import io
import json
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BASE = "https://huggingface.co/datasets/Darren1988/M2AD/resolve/main/{}.zip"
CATEGORIES = ["Bird", "Car", "Cube", "Dice", "Doll", "Holder", "Motor", "Ring", "Teapot", "Tube"]
IMAGE = re.compile(r"^(?P<cat>[^/]+)/(?P<kind>Good|NG)/(?P<spec>[^/]+)/A(?P<view>\d{3})_I(?P<ill>\d{2})\.png$")
MASK = re.compile(r"^(?P<cat>[^/]+)/GT/(?P<spec>[^/]+)/A(?P<view>\d{3})_mask\.png$")


class RangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests, with a block cache."""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache, self.requests = url, block, 0, {}, 0
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Range"].split("/")[-1])
        self.requests += 1

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def _block(self, index):
        if index not in self.cache:
            start = index * self.block
            end = min(start + self.block, self.size) - 1
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                self.cache[index] = response.read()
            self.requests += 1
        return self.cache[index]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            index, offset = divmod(self.pos, self.block)
            chunk = self._block(index)[offset:offset + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def expected_from_metadata(meta, category):
    images, masks = set(), set()
    for split in ("train", "test"):
        for record in meta[split].get(category, []):
            images.add(record["img_path"])
            if record["mask_path"]:
                masks.add(record["mask_path"])
    return images, masks


def list_category(category, meta):
    remote = RangeFile(BASE.format(category))
    with zipfile.ZipFile(remote) as archive:
        names = [i.filename for i in archive.infolist() if not i.is_dir()]
    images = {n for n in names if IMAGE.match(n)}
    masks = {n for n in names if MASK.match(n)}
    other = Counter(Path(n).suffix.lower() or "(none)" for n in names if n not in images and n not in masks)
    specimens = defaultdict(set)
    for n in images:
        m = IMAGE.match(n)
        specimens[m["kind"]].add(m["spec"])
    want_images, want_masks = expected_from_metadata(meta, category)
    return {
        "zip_bytes": remote.size,
        "range_requests": remote.requests,
        "files": len(names),
        "images": len(images),
        "masks": len(masks),
        "other_files": dict(other),
        "specimens": {k: len(v) for k, v in sorted(specimens.items())},
        "images_not_in_metadata": sorted(images - want_images)[:50],
        "images_not_in_metadata_count": len(images - want_images),
        "metadata_images_missing_from_zip": len(want_images - images),
        "masks_not_in_metadata_count": len(masks - want_masks),
        "metadata_masks_missing_from_zip": len(want_masks - masks),
        "specimens_not_in_metadata": sorted(
            {"/".join(n.split("/")[1:3]) for n in images - want_images}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("meta", type=Path)
    parser.add_argument("--categories", nargs="+", default=CATEGORIES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with open(args.meta, encoding="utf-8") as handle:
        meta = json.load(handle)
    report = {"source": "https://huggingface.co/datasets/Darren1988/M2AD", "categories": {}}
    for category in args.categories:
        report["categories"][category] = list_category(category, meta)
        print(category, json.dumps({k: v for k, v in report["categories"][category].items()
                                    if k != "images_not_in_metadata"}), flush=True)
    totals = Counter()
    for entry in report["categories"].values():
        totals["images"] += entry["images"]
        for kind, n in entry["specimens"].items():
            totals[f"specimens_{kind}"] += n
    report["totals"] = dict(totals)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
