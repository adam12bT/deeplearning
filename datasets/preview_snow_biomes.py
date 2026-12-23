"""Snow biome art proposals at native 64x64 resolution; no dataset edits."""
from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageChops, ImageFilter
from datasets.generate_compositional import render_scene, light, mix


def scene(style,sky,*,seed=92731,landform='mountains',objects=None):
    labels=dict(sky=sky,landform=landform,ground='rock',
                water='lake' if style=='Frozen lake' else 'none',objects='none')
    im=render_scene(labels,seed,clean_edges=True,foreground_space=True)
    ground=im.info['ground_mask'];water=im.info['water_mask']
    d=ImageDraw.Draw(im);r=random.Random(seed ^ 7411)
    snow=light((219,229,226),sky)
    blue_snow=light((169,193,206),sky)
    snowshade=light((143,169,188),sky)
    # Repaint only foreground ground, preserving mountain/sky silhouettes.
    for y in range(64):
        for x in range(64):
            if ground.getpixel((x,y)) and not water.getpixel((x,y)):
                im.putpixel((x,y),mix(snow,blue_snow,.15 if y<46 else .35))
    for _ in range(90):
        x,y=r.randrange(63),r.randrange(30,64)
        if ground.getpixel((x,y)) and not water.getpixel((x,y)):
            for xx in range(x,min(64,x+r.choice([1,2,3]))):
                if ground.getpixel((xx,y)) and not water.getpixel((xx,y)):
                    d.point((xx,y),fill=r.choice([blue_snow,snow]))
    # Snowy ridges follow the existing peak geometry rather than white triangles
    # pasted over sky: recolor only actual mountain pixels above the ground.
    for x in range(64):
        for y in range(12,39):
            if ground.getpixel((x,y)):continue
            pixel=im.getpixel((x,y))
            # Existing light rock snowcaps are already part of the source art.
            if sky=='day' and min(pixel)>130 and max(pixel)-min(pixel)<65:
                im.putpixel((x,y),mix(pixel,snow,.45))
    if style=='Frozen lake':
        ice=light((139,195,214),sky)
        shimmer=light((206,228,230),sky)
        for y in range(64):
            for x in range(64):
                if water.getpixel((x,y)):im.putpixel((x,y),mix(ice,blue_snow,.17 if y%4 else .32))
        # Clip every crack/reflection to the lake, preventing stray lines on snow.
        details=Image.new('RGB',(64,64));dd=ImageDraw.Draw(details)
        left,top,right,bottom=water.getbbox()
        cx,cy=(left+right)//2,(top+bottom)//2
        dd.line([(cx-8,top+1),(cx-3,cy-1),(cx-1,cy),(cx-2,bottom-1)],fill=snowshade)
        dd.line([(cx-1,cy),(cx+4,cy-1),(cx+8,cy+1)],fill=snowshade)
        dd.line((left+4,cy+1,left+10,cy+1),fill=shimmer)
        dd.line((cx+5,cy+2,cx+10,cy+2),fill=shimmer)
        marks=ImageChops.lighter(ImageChops.lighter(*details.split()[:2]),details.split()[2]).point(lambda v:255 if v else 0)
        im.paste(details,(0,0),ImageChops.multiply(marks,water))
    forbidden=ImageChops.lighter(ImageChops.invert(ground),water).filter(ImageFilter.MaxFilter(3))
    occupied=[]
    def safe(box):
        a,b,c,e=box
        if a<0 or b<0 or c>63 or e>63:return False
        if forbidden.crop((a,b,c+1,e+1)).getbbox():return False
        return not any(not (c<aa or a>cc or e<bb or b>ee) for aa,bb,cc,ee in occupied)
    # A low dome and projecting entrance tunnel, with soft blue block seams.
    want_igloo=objects is None or objects in ('igloo','igloo_trees')
    target=(31,55) if objects is None else (r.randint(16,45),r.randint(48,58))
    for x,y in sorted([(x,y) for y in range(43,61) for x in range(9,52)] if want_igloo else [],
                      key=lambda p:abs(p[0]-target[0])+abs(p[1]-target[1])):
        box=(x-8,y-9,x+11,y+2)
        if not safe(box):continue
        d.ellipse((x-8,y-1,x+11,y+2),fill=blue_snow)
        d.polygon([(x-7,y),(x-6,y-3),(x-4,y-6),(x-2,y-7),(x+2,y-7),
                   (x+5,y-5),(x+7,y-2),(x+7,y)],fill=blue_snow)
        d.polygon([(x-6,y-1),(x-5,y-3),(x-3,y-5),(x-1,y-6),(x+2,y-6),
                   (x+4,y-4),(x+4,y-1)],fill=snow)
        seam=mix(blue_snow,snowshade,.25)
        d.line((x-4,y-4,x+4,y-4),fill=seam)
        d.line((x-6,y-1,x+5,y-1),fill=seam)
        d.point((x,y-5),fill=seam);d.line((x-2,y-3,x-2,y-2),fill=seam)
        d.point((x+3,y-2),fill=seam)
        d.polygon([(x+3,y),(x+3,y-2),(x+5,y-4),(x+8,y-4),(x+10,y-2),(x+10,y)],fill=snow)
        d.polygon([(x+6,y),(x+6,y-2),(x+7,y-3),(x+8,y-2),(x+9,y)],fill=light((70,101,121),sky))
        d.line((x+3,y+1,x+10,y+1),fill=blue_snow)
        occupied.append(box)
        break
    igloos=len(occupied)
    want_trees=(style in ('Snowy pines','Frozen lake')) if objects is None else objects in ('trees','igloo_trees')
    if want_trees:
        desired=[(8,43,7),(52,43,8),(15,49,9),(44,52,10),(7,60,13),(56,61,14),(28,61,9)]
        if style=='Frozen lake':desired=[(8,44,7),(54,45,8),(8,60,12),(55,61,12)]
        placed=[]
        for px,py,h in desired:
            h=max(11,h)
            w=4 if h<13 else 5
            candidates=sorted([(x,y) for y in range(h+30,63) for x in range(w+1,63-w)],
                              key=lambda p:abs(p[0]-px)+abs(p[1]-py))
            for x,y in candidates:
                box=(x-w-1,y-h-2,x+w+1,y+1)
                if not safe(box):continue
                if any(abs(x-a)<w+aw+1 and abs(y-b)<6 for a,b,aw in placed):continue
                foliage=light((43,83,79),sky)
                d.ellipse((x-w,y,x+w,y+1),fill=blue_snow)
                d.line((x,y-h,x,y),fill=light((101,87,70),sky))
                # Overlapping evergreen tiers keep a continuous silhouette;
                # snow rests on upper branch surfaces, not the entire outline.
                d.polygon([(x,y-h),(x-w,y-2),(x+w,y-2)],fill=foliage)
                for top,base,width in [(y-h,y-h+5,w-2),(y-h+3,y-h+8,w-1),(y-h+6,y-1,w)]:
                    d.polygon([(x,top),(x-width,base),(x+width,base)],fill=foliage)
                    d.polygon([(x,top),(x-width+1,base-2),(x+width-1,base-2)],fill=snow)
                    d.point((x+width-1,base),fill=light((72,112,104),sky))
                placed.append((x,y,w));occupied.append(box);break
    else:
        for x,y in [(12,49),(48,52),(16,59),(55,45)]:
            if not safe((x-2,y-3,x+3,y+1)):continue
            d.polygon([(x-2,y),(x-1,y-2),(x+2,y-2),(x+3,y)],fill=snowshade)
            d.line((x-1,y-2,x+1,y-2),fill=snow)
    trees=len(occupied)-igloos
    if want_igloo and not igloos:raise ValueError('No complete dry-ground footprint for igloo')
    if want_trees and trees<2:raise ValueError('Not enough dry-ground footprints for snowy pines')
    im.info.update(props_checked=len(occupied),visible_objects=len(occupied),igloos=igloos,trees=trees,
                   placement_boxes=occupied,placement_checked=True)
    return im


def main():
    out=Path('runs/snow_proposals_v2');out.mkdir(parents=True,exist_ok=True)
    styles=['Snowy mountains','Frozen lake','Snowy pines']
    sheet=Image.new('RGB',(816,640),'#202028');d=ImageDraw.Draw(sheet)
    d.text((9,9),'SNOW + IGLOOS | fuller pines | native 64x64 | 4x zoom | procedural previews',fill='white')
    for row,sky in enumerate(['day','night']):
        for col,style in enumerate(styles):
            im=scene(style,sky);assert im.size==(64,64)
            im.save(out/f'{sky}_{style.lower().replace(" ","_")}_64.png')
            x,y=col*272+8,row*302+36
            d.text((x,y),f'{col+1}. {style} / {sky}',fill='white')
            sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+20))
    sheet.save(out/'snow_biome_options.png')
    print(out/'snow_biome_options.png')


if __name__=='__main__':main()
