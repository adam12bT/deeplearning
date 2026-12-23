"""Read-only manifest and sampler association audit; no model fitting."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from training.feature_balance import MASSES, NAMES, group


def main():
    source = Path('dataset_snow_candidate/manifest.json')
    schema = json.loads(source.with_name('schema.json').read_text())
    entries = json.loads(source.read_text())
    train = [e for e in entries if e['split']=='train']
    counts = Counter(group(e) for e in train)
    assert set(counts)==set(range(6))
    mass = [MASSES[group(e)]/counts[group(e)] for e in train]
    out = Path('runs/composition_association_audit_v1')
    out.mkdir(parents=True,exist_ok=True)
    tables = {}
    for field in ('objects','water','landform','sky'):
        rows = []
        for ground in schema['condition_names']['ground']:
            total = sum(e['ground']==ground for e in train)
            weighted_total = sum(w for e,w in zip(train,mass) if e['ground']==ground)
            for value in schema['condition_names'][field]:
                count = sum(e['ground']==ground and e[field]==value for e in train)
                weighted = sum(w for e,w in zip(train,mass) if e['ground']==ground and e[field]==value)
                rows.append(dict(ground=ground,value=value,train_images=count,
                                 raw_percent=100*count/total,
                                 sampler_percent=100*weighted/weighted_total))
        tables[field] = rows
        with (out/f'ground_{field}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    target = dict(Counter(e['split'] for e in entries if e['ground']=='snow' and e['objects']=='campsite'))
    leakage = [e['filename'] for e in entries if e['split'] in ('train','val') and
               any(all(e[k]==v for k,v in rule.items()) for rule in schema['heldout_rules'])]
    assert not target and not leakage
    snow_objects = [r for r in tables['objects'] if r['ground']=='snow']
    only_snow = {}
    for field in ('objects','water'):
        for value in schema['condition_names'][field]:
            grounds = sorted({e['ground'] for e in train if e[field]==value})
            if grounds==['snow']:only_snow[f'{field}={value}']=grounds
    shared = sorted(set(e['objects'] for e in train if e['ground']=='snow') &
                    set(e['objects'] for e in train if e['ground']!='snow'))
    report=dict(manifest_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                train_images=len(train),training_strata=dict(zip(NAMES,[counts[i] for i in range(6)])),
                sampler_masses=dict(zip(NAMES,MASSES)),snow_objects=snow_objects,
                features_exclusive_to_snow=only_snow,objects_shared_across_snow_and_other_ground=shared,
                snow_campsite_counts_all_splits=target,reserved_train_val_leaks=len(leakage),
                interpretation='Associations describe dataset support, not proof of the cause of generation failure. Sampler percentages are expected draw frequencies, not observed minibatch counts.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    lines=['# Composition association audit', '',f'Training images: {len(train):,}. Snow+campsite: zero in every split. Reserved train/validation leaks: zero.',
           '', '| Snow object label | Training images | Raw share | Expected sampler share |',
           '|---|---:|---:|---:|']
    for r in snow_objects:lines.append(f"| {r['value']} | {r['train_images']} | {r['raw_percent']:.1f}% | {r['sampler_percent']:.1f}% |")
    lines += ['', 'The previous suggestion that snowy training images overwhelmingly contain igloos was too strong for the raw dataset: object labels are evenly distributed across four snowy choices. However, half of those choices contain an igloo, and the current sampler raises that share to 60%.',
              '', 'Campsites already span grass, sand and rock, all four skies, all three landforms and the four original water labels, apart from reserved combinations. Simply adding more of those same categorical combinations would not close a missing coverage gap.',
              '', 'Snow has only two shared object labels with other grounds: none and trees. Igloo labels occur exclusively on snow; frozen_lake also occurs exclusively on snow. Snow scenes use a separate rendering path. These are potential background/object shortcuts; counts alone cannot establish causality.',
              '', 'Recommended next controlled pilot: keep the dataset unchanged, preserve the snow+campsite exclusion and existing holdouts, and first test equal mass across the six existing strata (snow igloo share becomes 50% instead of 60%, campsite share rises from 10% to 16.7%). Use a matched control continuation, the same training steps, and fixed development probes. This is a modest sampling ablation, not a promised fix. Select checkpoints using validation; assess campsite presence, snow presence and familiar-scene regressions independently.',
              '', 'For a larger dataset redesign, preview a shared background/prop rendering path and more layouts before adding any images. Avoid adding the target combination. Do not assume rebalancing can remove all ambiguity created by missing combinations.',
              '', 'No images, tokens, model weights, registry entries or sampling settings were changed. No training was started by this audit.']
    (out/'CONCLUSION.md').write_text('\n'.join(lines))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
