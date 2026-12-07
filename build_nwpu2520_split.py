#!/usr/bin/env python3
"""Create all-45-class NWPU data with exact 1680/420/420 split sizes."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path
from build_aid_2100_split import discover_images, pixel_sha256, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/NWPU-RESISC45"))
    parser.add_argument("--output", type=Path, default=Path("data/nwpu2520"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    source = args.source
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'Refusing nonempty output: {out}')
    grouped = discover_images(source)
    classes = sorted(grouped)
    assert len(classes) == 45
    rng = random.Random(args.seed)
    quota_order = classes.copy()
    rng.shuffle(quota_order)
    # Every class contributes 56 total images. Each split differs by at most 1/class.
    extra_train, extra_val = set(quota_order[:15]), set(quota_order[15:30])
    splits = {name: [] for name in ('train', 'val', 'test')}
    seen, skipped_duplicates = set(), []
    for name in classes:
        candidates = list(grouped[name])
        rng.shuffle(candidates)
        selected = []
        for path in candidates:
            digest = pixel_sha256(path)
            if digest in seen:
                skipped_duplicates.append(str(path))
                continue
            seen.add(digest)
            selected.append((path, digest, name))
            if len(selected) == 56:
                break
        assert len(selected) == 56, name
        ntrain = 38 if name in extra_train else 37
        nval = 10 if name in extra_val else 9
        splits['train'].extend(selected[:ntrain])
        splits['val'].extend(selected[ntrain:ntrain+nval])
        splits['test'].extend(selected[ntrain+nval:])
    assert [len(splits[k]) for k in ('train','val','test')] == [1680,420,420]
    rows = []
    for split, images in splits.items():
        rng.shuffle(images)
        directory = out/f'{split}_hr'
        directory.mkdir(parents=True)
        current = []
        for i, (path, digest, name) in enumerate(images):
            filename = f'{split}_{i:04d}{path.suffix.lower()}'
            dest = directory/filename
            dest.symlink_to(path.resolve())
            current.append({'split':split, 'split_position':i, 'filename':filename,
                'relative_path':str(dest), 'source_path':str(path.resolve()),
                'source_relative_path':str(path.relative_to(source)), 'class_id':classes.index(name),
                'class_name':name, 'pixel_sha256':digest, 'exclude_from_eval':False})
        rows.extend(current)
        write_csv(out/f'{split}_manifest.csv', current)
        if split != 'train':
            write_csv(out/f'{split}_eval_manifest.csv', current)
    write_csv(out/'split_manifest.csv', rows)
    summary = {'dataset':'NWPU-RESISC45 balanced 2520-image subset', 'seed':args.seed,
        'source_root':str(source), 'source_images':sum(map(len, grouped.values())),
        'classes':classes, 'num_classes':45, 'num_train_images':1680, 'num_val_images':420,
        'num_test_images':420, 'selected_unique_pixel_hashes':len(seen),
        'skipped_duplicate_paths':skipped_duplicates, 'cross_split_pixel_duplicates':0,
        'class_counts':{s:dict(Counter(r['class_name'] for r in rows if r['split']==s)) for s in splits}}
    (out/'split_manifest_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('NWPU split ready: 45 classes; train=1680, val=420, test=420; no selected pixel duplicates')


if __name__ == '__main__':
    main()
