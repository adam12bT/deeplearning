"""Campfire design proposals on native 64px terrain; no dataset changes."""
from pathlib import Path
from PIL import Image, ImageDraw
from datasets.generate_compositional import render_scene, light, mix


def scene(style,sky):
    im=render_scene(dict(sky=sky,landform='mountains',ground='grass',water='river',objects='none'),92731,clean_edges=True)
    return draw_fire(im,style,sky,'grass',47,54)


def draw_fire(im,style,sky,ground_name,x,y):
    d=ImageDraw.Draw(im)
    ground=light({'grass':(91,136,76),'sand':(197,158,96),'rock':(122,127,126)}[ground_name],sky)
    # Local ground illumination uses a few subdued pixels, not a blurred halo.
    if sky=='night':
        d.ellipse((x-5,y-1,x+5,y+2),fill=mix(ground,(143,95,43),.17))
        d.ellipse((x-3,y-1,x+3,y+1),fill=mix(ground,(172,109,46),.27))
    stone=light((130,133,118),sky);wood=light((102,69,44),sky)
    if style=='Stone ring':
        for dx,dy in [(-3,0),(-2,2),(0,2),(2,2),(3,0),(2,-1),(-2,-1)]:
            d.line((x+dx,y+dy,x+dx+1,y+dy),fill=stone)
    if style=='Campsite':
        # A small canvas tent off to the side; the fire stays the focal point.
        tx,ty=x+6,y-5
        canvas=light((178,151,97),sky)
        d.polygon([(tx-5,ty),(tx,ty-7),(tx+6,ty)],fill=canvas)
        d.polygon([(tx,ty-7),(tx+6,ty),(tx+2,ty)],fill=light((126,110,77),sky))
        d.polygon([(tx,ty-4),(tx-2,ty),(tx+2,ty)],fill=light((65,68,55),sky))
        d.line((tx-5,ty,tx+6,ty),fill=light((91,80,57),sky))
    d.line((x-2,y,x+2,y+1),fill=wood)
    d.line((x-2,y+1,x+2,y),fill=wood)
    d.polygon([(x-2,y-1),(x-2,y-3),(x-1,y-5),(x,y-3),(x+1,y-6),
               (x+2,y-3),(x+2,y-1),(x,y)],fill=(211,83,37))
    d.polygon([(x-1,y-1),(x-1,y-3),(x,y-4),(x+1,y-2),(x+1,y-1)],fill=(255,169,55))
    d.point((x,y-2),fill=(255,225,133))
    if style=='Campsite':d.point((x+1,y-8),fill=(214,134,61))
    return im


def main():
    out=Path('runs/campfire_proposals');out.mkdir(parents=True,exist_ok=True)
    styles=['Small fire','Stone ring','Campsite']
    sheet=Image.new('RGB',(3*272,2*302+36),'#202028');d=ImageDraw.Draw(sheet)
    d.text((10,9),'CAMPFIRE IDEAS | native 64x64 scenes | 4x pixel zoom | procedural previews',fill='white')
    for row,sky in enumerate(['day','night']):
        for col,style in enumerate(styles):
            im=scene(style,sky);assert im.size==(64,64)
            im.save(out/f'{sky}_{style.lower().replace(" ","_")}_64.png')
            x,y=col*272+8,row*302+36
            d.text((x,y),f'{col+1}. {style} / {sky}',fill='white')
            sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+20))
    sheet.save(out/'campfire_options.png')
    print(out/'campfire_options.png')


if __name__=='__main__':main()
