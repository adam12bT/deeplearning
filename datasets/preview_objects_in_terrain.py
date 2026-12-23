"""Native 64px source-generator proposals, not samples from the trained model."""
from pathlib import Path
from PIL import Image, ImageDraw
from datasets.generate_compositional import render_scene, light


def scene(kind, sky):
    water = 'river' if kind=='Bridge' else 'lake' if kind=='Boat' else 'none'
    labels=dict(sky=sky,landform='mountains',ground='grass',water=water,objects='none')
    im=render_scene(labels,92731,clean_edges=True)
    d=ImageDraw.Draw(im)
    stone,dark,wood,roof,cream=[light(c,sky) for c in
        [(183,178,160),(68,74,78),(152,115,78),(145,78,64),(229,215,166)]]
    window=(246,196,98) if sky=='night' else (84,132,151)
    x,y=22,54
    if kind=='Bridge':
        wc=light((51,126,159),sky)
        # Cross both banks on a row containing the actual river fill.
        y=48
        xs=[xx for xx in range(64) if im.getpixel((xx,y))==wc]
        assert xs, 'Expected a river at bridge row'
        a,b=max(1,min(xs)-3),min(62,max(xs)+3)
        d.rectangle((a,y-1,b,y+1),fill=wood)
        for xx in (a+1,b-1):d.line((xx,y-4,xx,y+3),fill=dark)
        d.line((a,y-4,b,y-4),fill=wood)
    elif kind=='Tower':
        d.rectangle((x-3,y-12,x+3,y),fill=stone)
        d.line((x+3,y-12,x+3,y),fill=dark)
        for xx in (x-4,x,x+3):d.rectangle((xx,y-15,xx+1,y-12),fill=stone)
        d.point((x,y-9),fill=window);d.point((x,y-6),fill=window)
        d.rectangle((x,y-3,x+1,y),fill=dark)
    elif kind=='Cabin':
        d.rectangle((x-5,y-6,x+5,y),fill=wood)
        d.line((x-4,y-3,x+4,y-3),fill=dark)
        d.rectangle((x+3,y-10,x+4,y-6),fill=stone)
        d.polygon([(x-6,y-6),(x,y-11),(x+6,y-6)],fill=roof)
        d.rectangle((x,y-3,x+1,y),fill=dark)
        d.point((x-3,y-4),fill=window);d.point((x+3,y-4),fill=window)
    elif kind=='Windmill':
        d.polygon([(x-2,y-11),(x+2,y-11),(x+4,y),(x-4,y)],fill=stone)
        d.polygon([(x-3,y-11),(x,y-15),(x+3,y-11)],fill=roof)
        d.rectangle((x,y-3,x+1,y),fill=dark)
        for dx,dy in [(-6,-6),(6,6),(-6,6),(6,-6)]:
            d.line((x,y-11,x+dx,y-11+dy),fill=wood)
            xx,yy=x+dx,y-11+dy
            d.rectangle((xx-1,yy-1,xx+1,yy+1),fill=cream)
        d.point((x,y-11),fill=dark)
    elif kind=='Boat':
        wc=light((51,126,159),sky)
        candidates=[]
        for yy in range(40,59):
            for xx in range(7,57):
                if all(im.getpixel((px,yy))==wc for px in range(xx-5,xx+6)):
                    candidates.append((xx,yy))
        assert candidates,'Expected room for boat hull'
        x,y=min(candidates,key=lambda p:abs(p[0]-32)+abs(p[1]-49))
        d.polygon([(x-5,y),(x+5,y),(x+3,y+2),(x-3,y+2)],fill=wood)
        d.line((x,y-9,x,y),fill=dark)
        d.polygon([(x-1,y-8),(x-1,y-1),(x-5,y-1)],fill=cream)
        d.polygon([(x+1,y-6),(x+4,y-1),(x+1,y-1)],fill=stone)
    elif kind=='Ruins':
        d.rectangle((x-5,y-8,x-3,y),fill=stone)
        d.rectangle((x+3,y-10,x+5,y),fill=stone)
        d.line((x+1,y-10,x+5,y-10),fill=stone,width=2)
        for xx,yy in [(x-1,y),(x+1,y+2),(x-6,y+2)]:d.line((xx,yy,xx+2,yy),fill=stone)
        d.point((x-4,y-3),fill=light((80,111,61),sky))
    assert im.size==(64,64)
    return im


def main():
    out=Path('runs/object_proposals/terrain');out.mkdir(parents=True,exist_ok=True)
    sheet=Image.new('RGB',(6*204,2*240+40),'#202028');d=ImageDraw.Draw(sheet)
    d.text((8,8),'Native 64x64 terrain proposals | day / night | 3x nearest-neighbor display | NOT model outputs',fill='white')
    for row,sky in enumerate(['day','night']):
        for col,kind in enumerate(['Bridge','Tower','Cabin','Windmill','Boat','Ruins']):
            im=scene(kind,sky);im.save(out/f'{sky}_{kind.lower()}_64.png')
            x,y=col*204+6,row*240+40
            d.text((x,y),f'{sky} / {kind}',fill='white')
            sheet.paste(im.resize((192,192),Image.Resampling.NEAREST),(x,y+20))
    sheet.save(out/'terrain_objects_preview.png')
    print(out/'terrain_objects_preview.png')


if __name__=='__main__':main()
