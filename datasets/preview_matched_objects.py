"""Matched procedural object examples; never renders snow+campsite."""
import json
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from datasets.generate_compositional import render_scene, light, mix
from datasets.build_campsite_candidate import render_campsite, nonzero_mask
from datasets.build_snow_candidate import render_snow


def matched_group(background, seed,*,varied_layouts=False):
    """Return variants with an identical background outside safe prop edits."""
    snow=background['ground']=='snow'
    choices=('none','trees','igloo','igloo_trees') if snow else ('none','trees','settlement','campsite')
    labels={**background,'objects':'none'}
    base=render_snow(labels,seed) if snow else render_scene(labels,seed,clean_edges=True,foreground_space=True)
    forbidden=ImageChops.lighter(ImageChops.invert(base.info['ground_mask']),
                               base.info['water_mask']).filter(ImageFilter.MaxFilter(3))
    variants={};masks={}
    for objects in choices:
        request={**background,'objects':objects}
        if objects=='none':
            im=base.copy()
        elif snow:
            rendered=render_snow(request,seed)
            # Keep the empty scene's stones and texture fixed outside props.
            footprint=Image.new('L',(64,64))
            draw=ImageDraw.Draw(footprint)
            for box in rendered.info['placement_boxes']:draw.rectangle(box,fill=255)
            im=base.copy();im.paste(rendered,(0,0),footprint)
            im.info.update(rendered.info)
        elif objects=='campsite':
            im=render_campsite(request,seed)
        else:
            im=base.copy();draw=ImageDraw.Draw(im);placed=[]
            # Full footprints, rather than just trunk/house anchor points,
            # must fit dry foreground. Keep the established prop palette.
            rng=random.Random(seed ^ 734103)
            target=(rng.randint(12,51),rng.randint(48,60)) if varied_layouts else (30,55)
            candidates=sorted([(x,y) for y in range(46,62) for x in range(7,57)],
                              key=lambda p:abs(p[0]-target[0])+abs(p[1]-target[1]))
            target_count=rng.randint(1,3) if varied_layouts else 2
            for x,y in candidates:
                box=(x-6,y-14,x+6,y+1)
                if forbidden.crop((box[0],box[1],box[2]+1,box[3]+1)).getbbox():continue
                if any(abs(x-px)<15 for px,py in placed):continue
                if objects=='trees':
                    height=rng.randint(7,12) if varied_layouts else 10
                    leaves=light((45,103,64),background['sky'])
                    draw.line((x,y,x,y-height),fill=light((95,72,51),background['sky']))
                    draw.polygon([(x,y-height-2),(x-4,y-4),(x+4,y-4)],fill=leaves)
                    draw.polygon([(x,y-height+1),(x-5,y-2),(x+4,y-2)],fill=mix(leaves,light((103,153,81),background['sky']),.3))
                else:
                    draw.rectangle((x-3,y-6,x+3,y),fill=light((195,178,139),background['sky']))
                    draw.polygon([(x-4,y-6),(x,y-10),(x+4,y-6)],fill=light((141,77,61),background['sky']))
                    draw.rectangle((x,y-2,x+1,y),fill=light((79,69,57),background['sky']))
                placed.append((x,y))
                if len(placed)==target_count:break
            if not placed:raise ValueError('No safe prop placement')
        changed=nonzero_mask(ImageChops.difference(im,base))
        if ImageChops.multiply(changed,forbidden).getbbox():
            raise ValueError('Object edits touch water or mountain clearance')
        if objects!='none' and not changed.getbbox():raise ValueError('Requested object not visible')
        variants[objects]=im;masks[objects]=changed
    union=Image.new('L',(64,64))
    for mask in masks.values():union=ImageChops.lighter(union,mask)
    outside=ImageChops.invert(union)
    for im in variants.values():
        assert not ImageChops.multiply(nonzero_mask(ImageChops.difference(im,base)),outside).getbbox()
    return variants,masks


def main():
    out=Path('runs/matched_object_preview_v1');out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():raise SystemExit('Completed preview already exists')
    scenes=[('day','mountains','grass','river'),('night','plains','grass','none'),
            ('sunset','mountains','sand','lake'),('dawn','volcano','rock','none'),
            ('day','mountains','snow','frozen_lake'),('night','plains','snow','none')]
    fields=('sky','landform','ground','water')
    sheet=Image.new('RGB',(1040,6*290+40),'#202028');draw=ImageDraw.Draw(sheet)
    draw.text((8,8),'PROCEDURAL MATCHED PREVIEWS - NOT MODEL OUTPUTS | same background within each row',fill='white')
    report=[]
    for row,values in enumerate(scenes):
        background=dict(zip(fields,values))
        for attempt in range(200):
            seed=732001+row*1000+attempt
            try:variants,masks=matched_group(background,seed);break
            except ValueError:continue
        else:raise RuntimeError(f'Cannot place all variants: {background}')
        for col,(objects,im) in enumerate(variants.items()):
            name='_'.join(values)+'_'+objects
            im.save(out/f'{name}.png');masks[objects].save(out/f'{name}_edit_mask.png')
            x,y=col*260,row*290+40
            draw.text((x+4,y),'/'.join(values)+' / '+objects,fill='white')
            sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+24))
            report.append(dict(**background,objects=objects,seed=seed,matched_group=row,
                               filename=f'{name}.png',attempts=attempt+1))
    assert not any(e['ground']=='snow' and e['objects']=='campsite' for e in report)
    sheet.save(out/'overview.png')
    (out/'manifest.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Matched object previews</h1><p>Procedural previews, not model outputs. Same background within each row. Snow+campsite excluded. Active dataset unchanged.</p><img style="max-width:100%" src="overview.png"></body></html>')
    print(f'{len(report)} previews: {out / "index.html"}')


if __name__=='__main__':main()
