"""Separate matched-background dataset; retains the existing categorical schema."""
import hashlib
import argparse
import json
from collections import Counter
from pathlib import Path

from datasets.generate_compositional import make_seed
from datasets.preview_matched_objects import matched_group
from datasets.validate_compositional import validate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('dataset_matched_candidate'))
    parser.add_argument('--per-combination',type=int,default=16)
    parser.add_argument('--seed',type=int,default=732101)
    parser.add_argument('--varied-layouts',action='store_true')
    args=parser.parse_args()
    if args.per_combination<8 or args.per_combination%8:parser.error('Examples per combination must be a positive multiple of eight')
    out=args.output
    out.mkdir(exist_ok=False)
    source=Path('dataset_snow_candidate/manifest.json')
    protected=hashlib.sha256(source.read_bytes()).hexdigest()
    schema=json.loads(source.with_name('schema.json').read_text())
    fields=schema['condition_fields'];background_fields=fields[:-1]
    backgrounds=sorted({tuple(row[f] for f in background_fields) for row in schema['allowed_combinations']})
    allowed={tuple(row[f] for f in fields) for row in schema['allowed_combinations']}
    entries=[];hashes=set();retries=0
    for number,values in enumerate(backgrounds):
        background=dict(zip(background_fields,values))
        reserved=any(all(background.get(k)==v for k,v in rule.items()) for rule in schema['heldout_rules'])
        for index in range(args.per_combination):
            group_id=hashlib.sha256(json.dumps([values,index,args.seed]).encode()).hexdigest()[:20]
            split='test' if reserved or index>=args.per_combination*7//8 else 'val' if index>=args.per_combination*3//4 else 'train'
            for attempt in range(500):
                seed=make_seed(background,index,args.seed+attempt*1000003)
                try:images,masks=matched_group(background,seed,varied_layouts=args.varied_layouts)
                except ValueError:retries+=1;continue
                digests=[hashlib.sha256(im.tobytes()).hexdigest() for im in images.values()]
                if len(set(digests))!=len(digests) or any(h in hashes for h in digests):
                    retries+=1;continue
                break
            else:raise RuntimeError(f'No unique safe matched group: {background}')
            for objects,im in images.items():
                labels={**background,'objects':objects}
                assert tuple(labels[f] for f in fields) in allowed
                assert not (labels['ground']=='snow' and objects=='campsite')
                record_seed=make_seed(labels,index,args.seed)
                name=f'matched_{group_id}_{objects}.png'
                path=Path(split)/group_id/name
                (out/path.parent).mkdir(parents=True,exist_ok=True);im.save(out/path)
                entries.append(dict(schema_version=2,filename=name,path=path.as_posix(),split=split,
                    **labels,seed=record_seed,background_seed=seed,matched_group=group_id,
                    size=[64,64],channels=3,visible_objects=0 if objects=='none' else 1,
                    water_pixels=im.info['water_pixels'],placement_boxes=im.info.get('placement_boxes',[]),
                    placement_checked=True,split_reason='heldout_feature_rule' if reserved else 'matched_background_group'))
            hashes.update(digests)
        if number%10==0:print(f'Backgrounds {number+1}/{len(backgrounds)}; images {len(entries)}',flush=True)
    groups={}
    for e in entries:groups.setdefault(e['matched_group'],set()).add(e['split'])
    assert all(len(s)==1 for s in groups.values())
    schema.update(per_combination=args.per_combination,generator='datasets/build_matched_candidate.py',
                  varied_layouts=args.varied_layouts,matched_seed=args.seed,
                  parent_manifest_sha256=protected,split_unit='matched_background_group')
    (out/'schema.json').write_text(json.dumps(schema,indent=2))
    (out/'manifest.json').write_text(json.dumps(entries,indent=2))
    result=validate(out)
    assert protected==hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'matched_audit.json').write_text(json.dumps(dict(groups=len(groups),split_leaks=0,
        snow_campsite_images=0,retries=retries,splits=dict(Counter(e['split'] for e in entries))),indent=2))
    print(f'Validated {result["images"]} images',flush=True)


if __name__=='__main__':main()
