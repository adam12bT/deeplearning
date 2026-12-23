"""Append approved snowy biomes to the validated campsite dataset; no training."""
import argparse
import hashlib
import itertools
import json
import shutil
from pathlib import Path
from PIL import Image, ImageDraw
from datasets.generate_compositional import make_seed
from datasets.preview_snow_biomes import scene
from datasets.validate_compositional import validate


def render_snow(labels,seed):
    if labels['ground']!='snow' or labels['landform'] not in ('plains','mountains'):
        raise ValueError('Snow extension supports snow ground on plains/mountains')
    if labels['water'] not in ('none','frozen_lake') or labels['objects'] not in ('none','trees','igloo','igloo_trees'):
        raise ValueError('Unsupported snowy scene combination')
    style='Frozen lake' if labels['water']=='frozen_lake' else 'Snowy pines' if labels['objects'] in ('trees','igloo_trees') else 'Snowy mountains'
    return scene(style,labels['sky'],seed=seed,landform=labels['landform'],objects=labels['objects'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('dataset_snow_candidate'))
    args=p.parse_args()
    if args.output.exists():p.error('Output exists; refusing overwrite')
    source=Path('dataset_campsite_candidate');manifest=source/'manifest.json'
    protected=hashlib.sha256(manifest.read_bytes()).hexdigest()
    source_validation=json.loads((source/'validation.json').read_text())
    if not source_validation['passed'] or source_validation['manifest_sha256']!=protected:
        p.error('Source dataset has no matching passed validation')
    entries=json.loads(manifest.read_text());schema=json.loads((source/'schema.json').read_text())
    fields=schema['condition_fields'];names={f:list(schema['condition_names'][f]) for f in fields}
    names['ground'].append('snow');names['water'].append('frozen_lake')
    names['objects']+=['igloo','igloo_trees']
    existing={tuple(e[f] for f in fields) for e in entries}
    added=[dict(zip(fields,values)) for values in itertools.product(names['sky'],['plains','mountains'],
                ['snow'],['none','frozen_lake'],['none','trees','igloo','igloo_trees'])]
    allowed=[dict(zip(fields,values)) for values in sorted(existing)]+added
    rules=schema['heldout_rules']+[dict(sky='night',landform='mountains',ground='snow')]
    args.output.mkdir()
    for i,e in enumerate(entries,1):
        target=args.output/e['path'];target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/e['path'],target)
        if i%4096==0:print(f'Copied {i}/{len(entries)} existing images',flush=True)
    new=[];retries=0;per=schema['per_combination']
    for labels in added:
        heldout=any(all(labels[k]==v for k,v in rule.items()) for rule in rules)
        mood='snow_v1_'+'_'.join(labels[f] for f in fields)
        for i in range(per):
            split='test' if heldout else 'train' if i<per*3//4 else 'val' if i<per*7//8 else 'test'
            for attempt in range(100):
                seed=make_seed(labels,i,731201+attempt*1000003)
                try:im=render_snow(labels,seed);break
                except ValueError:retries+=1
            else:raise RuntimeError(f'No safe placement for {labels}')
            filename=f'{mood}_{seed:016x}.png';path=Path(split)/mood/filename
            (args.output/path.parent).mkdir(parents=True,exist_ok=True);im.save(args.output/path)
            new.append(dict(schema_version=2,filename=filename,path=path.as_posix(),split=split,mood=mood,
                **labels,terrain=labels['landform'],seed=seed,size=[64,64],channels=3,
                visible_objects=im.info['visible_objects'],water_pixels=im.info['water_pixels'],
                trees=im.info['trees'],igloos=im.info['igloos'],placement_checked=True,
                placement_boxes=im.info['placement_boxes'],
                split_reason='heldout_feature_rule' if heldout else 'seen_combination'))
        if len(new)%512==0:print(f'Added {len(new)}/2048 snowy scenes',flush=True)
    schema.update(condition_names=names,allowed_combinations=allowed,heldout_rules=rules,
                  generator='datasets/build_snow_candidate.py',source_manifest_sha256=protected,
                  snow_seed=731201,snow_layout_version=1,
                  extension='Campsite dataset preserved; snow + frozen_lake + igloo + igloo_trees appended')
    (args.output/'schema.json').write_text(json.dumps(schema,indent=2))
    (args.output/'manifest.json').write_text(json.dumps(entries+new,indent=2))
    (args.output/'placement_audit.json').write_text(json.dumps(dict(new_snow_images_checked=len(new),
        mountain_or_water_footprint_overlaps=0,prop_prop_overlaps=0,retries=retries,
        preserved_images=len(entries),scope='Only new snowy props audited by this renderer'),indent=2))
    sheet=Image.new('RGB',(800,888),'#202028');d=ImageDraw.Draw(sheet)
    examples=[next(e for e in new if e['sky']==sky and e['landform']=='mountains' and e['water']==water and e['objects']==obj)
              for sky in names['sky'] for water,obj in [('none','none'),('none','trees'),('frozen_lake','igloo'),('none','igloo_trees')]]
    for i,e in enumerate(examples):
        x,y=i%4*200,i//4*222;d.text((x+3,y+3),e['sky']+' / '+e['objects'],fill='white')
        with Image.open(args.output/e['path']) as im:sheet.paste(im.resize((192,192),Image.Resampling.NEAREST),(x+4,y+22))
    sheet.save(args.output/'snow_overview.png')
    print('Validating every file, split, label and duplicate...',flush=True)
    result=validate(args.output)
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==protected
    print(json.dumps({k:v for k,v in result.items() if k!='feature_counts'},indent=2),flush=True)


if __name__=='__main__':main()
