"""Freeze existing matched samples, measure diversity, and collect blinded human ratings.

python -m evaluation.quality_review prepare
python -m evaluation.quality_review score
"""
import argparse
import csv
import hashlib
import html
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['sky', 'landform', 'ground', 'water', 'objects']
RATINGS = [f'{f}_correct' for f in FIELDS] + ['shape_defect']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    """Use complete rows only; missing ratings never count as successes or failures."""
    groups = defaultdict(list)
    for row in rows:
        values = [row[k].strip() for k in RATINGS]
        if any(v not in ('', '0', '1') for v in values):
            raise ValueError('Ratings must be blank, 0, or 1')
        if not all(values):
            continue
        groups[(row['model'], row['stratum'])].append({**row, **dict(zip(RATINGS,values))})
    return [dict(model=model, stratum=stratum, reviewed=len(items),
                 feature_accuracy={f: sum(int(r[f'{f}_correct']) for r in items)/len(items)
                                   for f in FIELDS},
                 all_features_correct=sum(all(r[f'{f}_correct']=='1' for f in FIELDS)
                                          for r in items)/len(items),
                 shape_defect_rate=sum(int(r['shape_defect']) for r in items)/len(items))
            for (model,stratum),items in sorted(groups.items())]


def prepare(out):
    if out.exists():
        raise ValueError('Output already exists; choose a new directory to preserve reviews')
    manifest_path = ROOT/'dataset/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    rows, diversity, sources = [], [], []
    for batch in ('pixel_model_comparison', 'pixel_model_comparison_extra'):
        folder = ROOT/'runs'/batch
        report = json.loads((folder/'report.json').read_text())
        sources.append(dict(path=str((folder/'report.json').relative_to(ROOT)),
                            sha256=sha(folder/'report.json')))
        for model, identity in report['models'].items():
            for scene_index,scene in enumerate(report['scenes']):
                labels = scene['features']
                counts = {s: sum(e['split']==s and all(e[f]==labels[f] for f in FIELDS)
                                 for e in manifest) for s in ('train','val','test')}
                if counts != scene['split_counts']:
                    raise ValueError('Dataset differs from source comparison')
                stratum = 'unseen_combination' if counts['train']==0 else 'seen_combination'
                pixels = []
                for sample in range(report['samples_per_scene']):
                    path = folder/f'{model}_{scene_index*report["samples_per_scene"]+sample:02d}.png'
                    with Image.open(path) as image:
                        if image.size != (64,64) or image.mode != 'RGB':
                            raise ValueError(f'Expected native RGB64 image: {path}')
                        pixels.append(np.asarray(image).astype(np.float32)/255.)
                    sample_id = hashlib.sha256(f'{batch}/{model}/{scene_index}/{sample}'.encode()).hexdigest()[:12]
                    rows.append(dict(sample_id=sample_id,model=model,stratum=stratum,
                                     scene=' / '.join(labels[f] for f in FIELDS),
                                     image_path=path.relative_to(ROOT).as_posix(),image_sha256=sha(path),
                                     checkpoint_sha256=identity['sha256'],
                                     **{k:'' for k in RATINGS}, reviewer='',notes=''))
                diversity.append(dict(batch=batch,model=model,stratum=stratum,scene=labels,
                    samples=len(pixels), unique_images=len({p.tobytes() for p in pixels}),
                    mean_pairwise_rgb_l1=float(np.mean([np.abs(a-b).mean()
                        for a,b in itertools.combinations(pixels,2)]))))
    # Hash order hides model identity in the review gallery, with no subjective selection.
    rows.sort(key=lambda r:r['sample_id'])
    out.mkdir(parents=True)
    with (out/'ratings.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    provenance=dict(protocol='Retrospective fixed pilot v1; previously inspected outputs, not a pristine final test.',
                    dataset_manifest_sha256=sha(manifest_path),sources=sources,
                    sampling='All samples from both reports; temperature=1, top_k=50, four per scene/model.',
                    samples=rows,diversity=diversity)
    (out/'protocol.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    cards=[]
    import os
    for row in rows:
        image=Path(os.path.relpath(ROOT/row['image_path'],out)).as_posix()
        cards.append(f'<article><h3>{row["sample_id"]}</h3><p>{html.escape(row["scene"])}</p>'
                     f'<img src="{image}"><p>Rate the matching ID in ratings.csv.</p></article>')
    (out/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>Blinded quality review</title>'
        '<style>body{font:16px sans-serif;margin:30px}main{display:flex;flex-wrap:wrap;gap:20px}'
        'article{width:300px;border:1px solid #bbb;padding:12px}img{width:256px;image-rendering:pixelated}</style>'
        '<h1>Fixed pilot: blinded model review</h1><p>Model identity is hidden here. Use the rubric in docs/evaluation.md.</p>'
        '<main>'+''.join(cards)+'</main>',encoding='utf-8')
    print(f'Prepared {len(rows)} samples: {out}')


def score(out):
    protocol=json.loads((out/'protocol.json').read_text())
    if sha(ROOT/'dataset/manifest.json') != protocol['dataset_manifest_sha256']:
        raise ValueError('Dataset manifest changed since evaluation freeze')
    with (out/'ratings.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    frozen={r['sample_id']:r for r in protocol['samples']}
    if len(rows)!=len(frozen) or len({r['sample_id'] for r in rows})!=len(rows):
        raise ValueError('Missing or duplicated sample IDs')
    for row in rows:
        original=frozen[row['sample_id']]
        for key in original.keys()-set(RATINGS)-{'reviewer','notes'}:
            if row[key]!=original[key]: raise ValueError(f'Changed frozen metadata: {key}')
        if sha(ROOT/row['image_path'])!=row['image_sha256']:
            raise ValueError('Changed image bytes')
        if all(row[k].strip() for k in RATINGS) and not row['reviewer'].strip():
            raise ValueError('Complete ratings require a reviewer name or pseudonym')
    result=dict(total=len(rows),complete=sum(all(r[k].strip() for k in RATINGS) for r in rows),
                human_metrics=summarize(rows),diversity=protocol['diversity'],
                limitation='RGB diversity is descriptive, not quality. Four samples per scene; no claim of no memorization.')
    (out/'scores.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Complete reviews: {result["complete"]}/{len(rows)}; saved {out/"scores.json"}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','score'])
    parser.add_argument('--out',type=Path,default=ROOT/'runs/fixed_quality_review_v1')
    args=parser.parse_args()
    {'prepare':prepare,'score':score}[args.action](args.out)
