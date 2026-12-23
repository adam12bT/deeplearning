"""Extend the original dataset with dry-ground tent/fire scenes, preserving originals."""
import argparse
import hashlib
import itertools
import json
import random
import shutil
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from datasets.generate_compositional import FIELDS, render_scene, make_seed, reserved
from datasets.preview_campfires import draw_fire
from datasets.validate_compositional import validate


def nonzero_mask(image):
    bands=image.split()
    maximum=ImageChops.lighter(ImageChops.lighter(bands[0],bands[1]),bands[2])
    return maximum.point(lambda v:255 if v else 0)


def render_campsite(labels,seed):
    base_labels={**labels,'objects':'none'}
    base=render_scene(base_labels,seed,clean_edges=True,foreground_space=True)
    # Only the water drawing differs: all randomness before water is identical.
    dry=render_scene({**base_labels,'water':'none'},seed,clean_edges=True,foreground_space=True)
    water=nonzero_mask(ImageChops.difference(base,dry))
    water=ImageChops.lighter(water,base.info['water_mask'])
    forbidden_water=water.filter(ImageFilter.MaxFilter(3))
    forbidden_terrain=ImageChops.invert(base.info['ground_mask']).filter(ImageFilter.MaxFilter(3))
    forbidden=ImageChops.lighter(forbidden_water,forbidden_terrain)
    # Reserve the full tent, flame, spark and night illumination rectangle.
    candidates=list(itertools.product(range(6,51),range(46,61)))
    random.Random(seed).shuffle(candidates)
    for x,y in candidates:
        footprint=Image.new('L',(64,64))
        ImageDraw.Draw(footprint).rectangle((x-5,y-12,x+12,y+2),fill=255)
        if ImageChops.multiply(footprint,forbidden).getbbox():continue
        image=draw_fire(base.copy(),'Campsite',labels['sky'],labels['ground'],x,y)
        changed=nonzero_mask(ImageChops.difference(image,base))
        if ImageChops.multiply(changed,forbidden).getbbox():
            raise RuntimeError('Campsite overlaps water, mountains, or their one-pixel buffer')
        image.info.update(visible_objects=1,water_pixels=base.info['water_pixels'],
                          placement_checked=True,ground_placement_checked=True,campsite_position=[x,y])
        return image
    raise ValueError('No complete campsite footprint on clear foreground ground')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('dataset_campsite_candidate'))
    p.add_argument('--resume-original-copy',action='store_true',help='Resume only an interrupted original-image copy')
    p.add_argument('--repair-campsites',action='store_true',help='Replace only campsite records and images in an existing candidate')
    args=p.parse_args()
    if args.output.exists() and not (args.resume_original_copy or args.repair_campsites):p.error('Output exists; refusing to overwrite')
    source=Path('dataset');manifest=source/'manifest.json'
    protected=hashlib.sha256(manifest.read_bytes()).hexdigest()
    entries=json.loads(manifest.read_text());schema=json.loads((source/'schema.json').read_text())
    fields={k:list(v) for k,v in schema['condition_names'].items()}
    fields['objects'].append('campsite')
    old_campsites=[]
    if args.repair_campsites:
        old_schema=json.loads((args.output/'schema.json').read_text())
        if old_schema.get('original_manifest_sha256')!=protected:
            p.error('Repair refused: original dataset identity differs')
        previous=json.loads((args.output/'manifest.json').read_text())
        if [e for e in previous if e['objects']!='campsite']!=entries:
            p.error('Repair refused: original entries differ')
        old_campsites=[e for e in previous if e['objects']=='campsite']
    elif args.output.exists():
        allowed={e['path'] for e in entries}
        if any(f.relative_to(args.output).as_posix() not in allowed for f in args.output.rglob('*') if f.is_file()):
            p.error('Resume refused: output contains files other than original images')
    args.output.mkdir(exist_ok=args.resume_original_copy or args.repair_campsites)
    for e in entries:
        dst=args.output/e['path'];dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            if dst.read_bytes()!=(source/e['path']).read_bytes():
                raise ValueError(f'Existing original copy differs: {dst}')
        else:shutil.copy2(source/e['path'],dst)
    print(f'Preserved {len(entries)} original images and split memberships',flush=True)
    new=[];retries=0;per=schema['per_combination']
    for values in itertools.product(*(fields[f] if f!='objects' else ['campsite'] for f in fields)):
        labels=dict(zip(fields,values));mood='v3_'+'_'.join(values)
        for i in range(per):
            split='test' if reserved(labels) else 'train' if i<per*3//4 else 'val' if i<per*7//8 else 'test'
            for attempt in range(100):
                seed=make_seed(labels,i,731102+attempt*1000003)
                try:im=render_campsite(labels,seed);break
                except ValueError:retries+=1
            else:raise RuntimeError(f'No valid campsite for {labels}')
            filename=f'{mood}_{seed:016x}.png';path=Path(split)/mood/filename
            (args.output/path.parent).mkdir(parents=True,exist_ok=True);im.save(args.output/path)
            new.append(dict(schema_version=2,filename=filename,path=path.as_posix(),split=split,mood=mood,
                **labels,terrain=labels['landform'],seed=seed,size=[64,64],channels=3,
                visible_objects=1,water_pixels=im.info['water_pixels'],placement_checked=True,
                campsite_position=im.info['campsite_position'],
                ground_placement_checked=True,
                split_reason='heldout_feature_rule' if reserved(labels) else 'seen_combination'))
        if len(new)%1024==0:print(f'Added {len(new)} campsite images',flush=True)
    schema.update(condition_names=fields,generator='datasets/build_campsite_candidate.py',
        original_manifest_sha256=protected,campsite_seed=731102,
        extension='Original images preserved; campsite appends object ID 3',water_clearance_pixels=1,
        ground_clearance_pixels=1,campsite_layout_version=2)
    # Remove only obsolete campsite paths after their replacements exist.
    new_paths={e['path'] for e in new}
    for e in old_campsites:
        if e['path'] not in new_paths:
            target=(args.output/e['path']).resolve()
            target.relative_to(args.output.resolve())
            if not target.parent.name.endswith('_campsite'):
                raise ValueError('Refusing to delete a non-campsite path')
            target.unlink()
    (args.output/'schema.json').write_text(json.dumps(schema,indent=2))
    (args.output/'manifest.json').write_text(json.dumps(entries+new,indent=2))
    (args.output/'placement_audit.json').write_text(json.dumps(dict(new_campsites_checked=len(new),
        new_campsite_water_overlaps=0,placement_retries=retries,
        new_campsite_mountain_overlaps=0,ground_placement_checked=len(new),
        original_images_preserved=len(entries),original_images_reaudited_for_water=False),indent=2))
    sheet=Image.new('RGB',(800,888),'#202028');d=ImageDraw.Draw(sheet)
    for i,(sky,water) in enumerate(itertools.product(fields['sky'],fields['water'])):
        e=next(e for e in new if e['sky']==sky and e['water']==water and e['ground']=='grass' and e['landform']=='mountains')
        x,y=i%4*200,i//4*222;d.text((x+4,y+3),sky+' / '+water,fill='white')
        with Image.open(args.output/e['path']) as im:sheet.paste(im.resize((192,192),Image.Resampling.NEAREST),(x+4,y+22))
    sheet.save(args.output/'campsite_overview.png')
    print('Checking every image, split and duplicate hash...',flush=True)
    result=validate(args.output)
    assert protected==hashlib.sha256(manifest.read_bytes()).hexdigest()
    print(json.dumps({k:v for k,v in result.items() if k!='feature_counts'},indent=2),flush=True)


if __name__=='__main__':main()
