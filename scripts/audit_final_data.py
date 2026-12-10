#!/usr/bin/env python
"""Verify the fixed BAS manifests against the original exports and images."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import md5, sha256
from itertools import combinations
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from pygosnet.data.density import make_density_targets
from pygosnet.data.manifest import audit_dataset, build_rows, list_image_paths, load_labelbox_exports
from pygosnet.data.transforms import EvalTransform, TrainTransform


# Published checksums for the 2023-03-06 Dryad snapshot mirrored on Zenodo.
PUBLISHED_MD5 = {
    "Jack.zip": "9a5de545c2641620a7d5e876719a2b0f",
    "JACK_export-2021-08-02T07_51_56.733Z.json": "87c92314e138bb3f37eb37c0bfdeee6b",
    "Luke.zip": "736eb8fd285d57de1a5849446d115f62",
    "LUKE_export-2021-08-02T07_53_50.740Z.json": "ad77c2c2f1015b88f7b187f4da577f7a",
    "Maisie.zip": "57f9647f47485a2aa42cefaae07a79ad",
    "MAISIE_export-2021-08-02T07_54_34.637Z.json": "8d6cdc5f6039212b1ad221c79d641864",
    "Thomas.zip": "3cb13e2eef603ff7075c5f9eb3d9620f",
    "THOMAS_export-2021-08-02T07_52_31.079Z.json": "969dec6109b6e26b081eab190db90e3c",
}


def archive_checks(raw, annotation_dir):
    checks = {}
    for name, expected in PUBLISHED_MD5.items():
        path = (raw if name.endswith(".zip") else annotation_dir) / name
        if not path.is_file():
            continue
        if path.suffix == ".json":
            data = path.read_bytes()
            digest = md5(data, usedforsecurity=False).hexdigest()
            normalized = md5(data.replace(b"\r\n", b"\n"), usedforsecurity=False).hexdigest()
        else:
            with path.open("rb") as f:
                digest = md5(usedforsecurity=False)
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
                digest = digest.hexdigest()
            normalized = digest
        checks[name] = {"md5": digest, "matches_published_bytes": digest == expected,
                        "matches_published_after_lf_normalization": normalized == expected}
    return checks


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def density_check(image_id, density, support, count, size):
    mass = float(density.sum(dtype=np.float64))
    difference = mass - count
    support_matches = bool(np.array_equal(support, density > 0.001))
    return dict(image_id=image_id, point_count=count, density_sum=mass,
                difference=difference, shape=list(density.shape), support_matches=support_matches,
                passed=abs(difference) <= 1e-3 and density.shape == (size // 8, size // 8)
                and support_matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/data_audit"))
    args = parser.parse_args()
    root = args.project_root.resolve()
    raw = root / "data/raw"
    annotation_dir = raw if list(raw.glob("*_export*.json")) else raw / "annotations"
    images = list_image_paths(raw / "images")
    annotation = audit_dataset(images, annotation_dir)
    grouped = load_labelbox_exports(annotation_dir)
    raw_points = [rec["points"] for records in grouped.values() for rec in records]
    raw_objects = sum(len((rec["record"].get("Label") or {}).get("objects") or [])
                      for records in grouped.values() for rec in records)
    annotation.update(
        raw_objects=raw_objects,
        unparsed_objects=raw_objects - sum(map(len, raw_points)),
        raw_out_of_bounds_centers=sum(not (0 <= x < 448 and 0 <= y < 448)
                                      for points in raw_points for x, y in points),
        raw_exact_repeated_centers=sum(len(p) - len({tuple(xy) for xy in p}) for p in raw_points),
        orphan_point_count=sum(len(rec["points"]) for entry in annotation["orphan_annotation_ids"]
                               for rec in grouped[entry["external_id"]]),
        selected_overlap_source="LUKE",
        source_files=archive_checks(raw, annotation_dir),
    )
    rebuilt = build_rows([p.relative_to(root) for p in images], annotation_dir, "LUKE")
    luke_total = sum(row["count"] for row in rebuilt)
    overlap_counts = [entry["counts"] for entry in annotation["duplicate_external_ids"]]
    luke_overlap_total = sum(len(next(record["points"] for record in grouped[entry["external_id"]]
                                      if record["source"] == "LUKE"))
                             for entry in annotation["duplicate_external_ids"])
    annotation["selected_luke_total"] = luke_total
    annotation["total_range_if_one_available_record_per_image"] = [
        luke_total - luke_overlap_total + sum(select(counts) for counts in overlap_counts)
        for select in (min, max)
    ]
    annotation["selected_exact_repeated_centers"] = sum(
        row["count"] - len({tuple(point) for point in row["points"]}) for row in rebuilt
    )
    manifest = root / "data/processed/manifest.jsonl"
    rows = read_rows(manifest)
    by_id = {row["image_id"]: row for row in rows}
    image_sizes = Counter()
    image_fingerprints = {}
    unreadable = []
    for path in images:
        try:
            with Image.open(path) as image:
                image.load()
                image_sizes[f"{image.width}x{image.height}"] += 1
                image_fingerprints[path.name] = sha256(image.convert("RGB").tobytes()).hexdigest()
        except OSError:
            unreadable.append(path.relative_to(root).as_posix())
    summary = dict(images=len(images), duplicate_image_filenames=len(images) - len({p.name for p in images}),
                   manifest_rows=len(rows), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                   image_sizes=dict(image_sizes), unreadable_images=unreadable,
                   annotations=sum(row["count"] for row in rows),
                   annotation_sources=dict(Counter(row["annotation_source"] for row in rows)),
                   manifest_matches_raw=rows == rebuilt,
                   invalid_coordinates=sum(not (0 <= x < 448 and 0 <= y < 448)
                                           for row in rows for x, y in row["points"]))

    split_dir = root / "data/splits"
    metadata = json.loads((split_dir / "split_metadata.json").read_text(encoding="utf-8"))
    split = {"metadata": metadata, "splits": {}}
    shuffled = sorted(p.relative_to(root).as_posix() for p in images)
    random.Random(metadata["seed"]).shuffle(shuffled)
    expected = dict(train=shuffled[:446], val=shuffled[446:592], test=shuffled[592:])
    split_ids = {}
    density = dict(sigma=4.0, stride=8, support_threshold=0.001, count_tolerance=0.001,
                   sample_seed=42, checks={})
    rng = random.Random(42)
    random.seed(42)
    for name in expected:
        path = split_dir / f"{name}.jsonl"
        subset = read_rows(path)
        ids = [row["image_id"] for row in subset]
        split_ids[name] = set(ids)
        split["splits"][name] = dict(
            images=len(ids), annotations=sum(row["count"] for row in subset),
            manifest_sha256=sha256(path.read_bytes()).hexdigest(),
            duplicate_ids=len(ids) - len(set(ids)),
            matches_fixed_seed_order=[r["image_path"] for r in subset] == expected[name],
            matches_text_list=ids == (split_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines(),
            matches_full_manifest=all(row == by_id.get(row["image_id"]) for row in subset),
        )
        transform = TrainTransform(256) if name == "train" else EvalTransform()
        checks = []
        for row in rng.sample(subset, min(12, len(subset))):
            with Image.open(root / row["image_path"]) as image:
                image, points = transform(image.convert("RGB"), row["points"])
            density_map, support = make_density_targets(points, height=image.height, width=image.width)
            checks.append(density_check(row["image_id"], density_map, support, len(points),
                                        256 if name == "train" else 448))
        density["checks"][name] = checks
    split["pairwise_intersections"] = {f"{a}_{b}": sorted(split_ids[a] & split_ids[b])
                                       for a, b in combinations(split_ids, 2)}
    pixel_sets = {name: {image_fingerprints[i] for i in ids if i in image_fingerprints}
                  for name, ids in split_ids.items()}
    split["pairwise_identical_rgb_tiles"] = {f"{a}_{b}": len(pixel_sets[a] & pixel_sets[b])
                                             for a, b in combinations(pixel_sets, 2)}
    split["covers_manifest"] = set.union(*split_ids.values()) == set(by_id)
    density["checks"]["synthetic"] = [
        density_check(name, *make_density_targets(points), len(points), 448)
        for name, points in (("empty", []), ("edges", [(0, 0), (447.9, 447.9), (0, 447)]))
    ]
    artifacts = dict(annotation_audit=annotation, manifest_summary=summary, split_audit=split,
                     density_target_checks=density)
    output = root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for name, artifact in artifacts.items():
        (output / f"{name}.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    valid = (
        summary["images"] == summary["manifest_rows"] == 738
        and image_sizes == {"448x448": 738} and summary["manifest_matches_raw"]
        and not summary["duplicate_image_filenames"] and not summary["invalid_coordinates"]
        and not annotation["unparsed_objects"] and split["covers_manifest"]
        and all(entry["matches_published_after_lf_normalization"]
                for entry in annotation["source_files"].values())
        and not any(split["pairwise_intersections"].values())
        and not any(split["pairwise_identical_rgb_tiles"].values())
        and all(s["images"] == n and not s["duplicate_ids"] and s["matches_fixed_seed_order"]
                and s["matches_text_list"] and s["matches_full_manifest"]
                for s, n in zip(split["splits"].values(), (446, 146, 146)))
        and all(check["passed"] for checks in density["checks"].values() for check in checks)
    )
    if not valid:
        raise SystemExit(f"Audit checks failed. See {output}")
    print(f"Verified {len(rows)} images and {summary['annotations']} points. Reports: {output}")


if __name__ == "__main__":
    main()
