"""Castle composed into terrain at native resolution; preview only."""
from pathlib import Path
from PIL import Image, ImageDraw
from datasets.generate_compositional import render_scene, light, mix


def scene(sky, *, enriched=False):
    im=render_scene(dict(sky=sky,landform='mountains',ground='grass',water='river',objects='none'),92731,clean_edges=True)
    d=ImageDraw.Draw(im)
    # Right hillside, away from the river; compact midground architecture.
    x,y=46,43
    ground=light((91,136,76),sky)
    stone=mix(light((146,153,137),sky),ground,.22)
    shade=mix(stone,light((80,99,87),sky),.40)
    face=mix(stone,light((189,185,153),sky),.18)
    opening=light((69,78,69),sky)
    # The mound belongs to the landscape, rather than an outlined foundation.
    d.polygon([(33,47),(37,43),(41,42),(45,40),(50,41),(55,43),(60,47)],fill=ground)
    d.polygon([(47,41),(52,42),(60,47),(48,46)],fill=mix(ground,light((63,93,61),sky),.23))
    d.rectangle((x-5,y-4,x+5,y),fill=stone)
    d.rectangle((x-1,y-8,x+2,y-2),fill=stone)
    d.line((x+2,y-7,x+2,y-2),fill=shade)
    for xx in (x-1,x+2):d.point((xx,y-9),fill=face)
    for center in (x-5,x+5):
        d.rectangle((center-1,y-6,center+1,y),fill=stone)
        d.line((center+1,y-5,center+1,y),fill=shade)
        d.point((center-1,y-7),fill=face)
        d.point((center+1,y-7),fill=face)
        d.point((center,y-4),fill=opening)
    d.rectangle((x,y-2,x+1,y),fill=opening)
    d.point((x,y-6),fill=(199,164,93) if sky=='night' else opening)
    # Irregular grass overlaps wall feet, softening the architectural silhouette.
    for xx,yy in [(39,44),(42,43),(45,44),(49,43),(52,44),(54,45)]:
        d.line((xx,yy,xx+2,yy),fill=ground)
    # Shrubs frame the structure in the same subdued palette as the terrain.
    shrub=light((56,104,65),sky)
    for xx,yy in [(36,44),(55,45)]:
        d.polygon([(xx-2,yy),(xx-1,yy-2),(xx,yy-3),(xx+2,yy-1),(xx+2,yy+1)],fill=shrub)
    for xx,yy in [(40,46),(46,46),(51,47)]:
        d.line((xx,yy,xx+1,yy),fill=mix(ground,stone,.30))
    if enriched:
        # A narrow approach follows the right bank without crossing the river.
        path=mix(ground,light((181,164,118),sky),.48)
        d.line([(47,44),(49,47),(46,50),(48,54),(44,59),(44,63)],fill=path,width=2)
        foliage=light((45,103,64),sky)
        lit_foliage=mix(foliage,light((103,153,81),sky),.28)
        trunk=light((95,72,51),sky)
        for tx,ty,h in [(8,44,6),(15,47,7),(6,57,10),(57,50,7),(56,61,10),(34,57,7)]:
            d.line((tx,ty-h,tx,ty),fill=trunk)
            w=2 if h<8 else 3
            d.polygon([(tx,ty-h-1),(tx-w,ty-3),(tx+w,ty-3)],fill=foliage)
            d.polygon([(tx,ty-h+2),(tx-w-1,ty-1),(tx+w,ty-1)],fill=foliage)
            d.line((tx,ty-h+2,tx-w,ty-2),fill=lit_foliage)
        # Low boulders echo the mountain palette, with restrained highlights.
        for rx,ry in [(11,53),(37,49),(53,56),(29,62)]:
            d.polygon([(rx-1,ry),(rx,ry-2),(rx+2,ry-1),(rx+3,ry)],fill=shade)
            d.line((rx,ry-1,rx+1,ry-1),fill=stone)
        # Small warm-roofed cottage beside the approach, below the castle.
        cx,cy=55,55
        d.rectangle((cx-2,cy-3,cx+2,cy),fill=mix(stone,light((181,157,117),sky),.35))
        d.polygon([(cx-3,cy-3),(cx,cy-6),(cx+3,cy-3)],fill=light((126,76,60),sky))
        d.rectangle((cx,cy-1,cx,cy),fill=opening)
        d.point((cx-1,cy-2),fill=(223,177,95) if sky=='night' else opening)
    return im


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--enriched',action='store_true')
    args=parser.parse_args()
    out=Path('runs/object_proposals')/('castle_enriched' if args.enriched else 'castle_integrated')
    out.mkdir(parents=True,exist_ok=True)
    sheet=Image.new('RGB',(552,326),'#202028');d=ImageDraw.Draw(sheet)
    d.text((10,8),'HILLSIDE CASTLE | native 64x64 | 4x nearest-neighbor zoom',fill='white')
    for i,sky in enumerate(['day','night']):
        im=scene(sky,enriched=args.enriched);im.save(out/f'{sky}_castle_64.png')
        x=10+i*276;d.text((x,32),sky,fill='white')
        sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,50))
    d.text((10,312),'Procedural scene proposal - not a trained-model output',fill='white')
    sheet.save(out/'castle_integrated_preview.png')
    print(out/'castle_integrated_preview.png')


if __name__=='__main__':main()
