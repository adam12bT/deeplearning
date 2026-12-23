"""More detailed object proposals drawn directly at native scene resolution."""
from pathlib import Path
from PIL import Image, ImageDraw
from datasets.generate_compositional import render_scene, light


def scene(kind,sky):
    water='river' if kind=='Bridge' else 'lake' if kind=='Boat' else 'none'
    im=render_scene(dict(sky=sky,landform='mountains',ground='grass',water=water,objects='none'),92731,clean_edges=True)
    d=ImageDraw.Draw(im)
    def c(rgb):return light(rgb,sky)
    outline=c((52,51,48)); stone=c((166,169,152)); bright=c((211,207,174))
    shadow=c((111,123,119)); wood=c((141,92,53)); trim=c((207,159,91))
    roof=c((132,58,47)); tile=c((185,92,59)); moss=c((72,102,55))
    glow=(255,205,105) if sky=='night' else (123,174,181)
    x,y=25,56
    if kind not in ('Bridge','Boat'):
        d.ellipse((x-10,y-1,x+11,y+2),fill=c((65,89,54)))
        for a,b in [(x-1,y+2),(x+1,y+4),(x+2,y+6)]:d.line((a,b,a+2,b),fill=c((171,157,113)))
    if kind=='Castle':
        # Compact keep with two defensive towers, shaded masonry and gate.
        d.rectangle((x-11,y-10,x+11,y),fill=outline)
        d.rectangle((x-9,y-10,x+9,y-1),fill=stone)
        d.rectangle((x-4,y-17,x+4,y-5),fill=shadow)
        d.rectangle((x-3,y-17,x+2,y-6),fill=stone)
        for xx in (x-4,x,x+3):
            d.rectangle((xx,y-20,xx+1,y-17),fill=stone)
            d.point((xx,y-20),fill=bright)
        for center in (x-9,x+9):
            d.rectangle((center-3,y-15,center+3,y),fill=outline)
            d.rectangle((center-2,y-15,center+1,y-1),fill=stone)
            d.line((center-2,y-14,center-2,y-1),fill=bright)
            d.line((center+2,y-14,center+2,y-1),fill=shadow)
            for xx in (center-3,center,center+2):
                d.rectangle((xx,y-18,xx+1,y-15),fill=stone)
                d.point((xx,y-18),fill=bright)
            for yy in (y-12,y-7):
                d.point((center,yy),fill=outline)
                d.point((center,yy+1),fill=glow)
            for yy in (y-10,y-5):d.point((center-1,yy),fill=shadow)
        for xx in (x-5,x+4):d.rectangle((xx,y-12,xx+1,y-9),fill=stone)
        d.polygon([(x-3,y),(x-3,y-5),(x-2,y-7),(x+1,y-7),(x+3,y-5),(x+3,y)],fill=outline)
        d.rectangle((x-2,y-4,x+2,y),fill=wood)
        for xx in (x-1,x+1):d.line((xx,y-4,xx,y),fill=outline)
        d.line((x-3,y+1,x+3,y+1),fill=bright)
        d.point((x,y-14),fill=glow)
        d.line((x,y-21,x,y-25),fill=outline)
        d.polygon([(x+1,y-25),(x+5,y-24),(x+1,y-22)],fill=tile)
    elif kind=='Cabin':
        # A small gabled log cabin with a side wall, eaves, porch and chimney.
        d.rectangle((x+4,y-15,x+6,y-9),fill=shadow)
        d.point((x+4,y-16),fill=bright)
        d.rectangle((x-7,y-8,x+7,y),fill=outline)
        d.rectangle((x-6,y-7,x+3,y-1),fill=wood)
        d.polygon([(x+4,y-7),(x+7,y-8),(x+7,y-1),(x+4,y-1)],fill=c((104,73,49)))
        for yy in (y-6,y-3):d.line((x-6,yy,x+3,yy),fill=trim)
        d.polygon([(x-9,y-8),(x-2,y-16),(x+9,y-9),(x+3,y-7)],fill=outline)
        d.polygon([(x-8,y-9),(x-2,y-15),(x+7,y-9),(x+3,y-8)],fill=roof)
        for a,b,cc in [(x-5,y-12,x),(x-7,y-10,x+4)]:d.line((a,b,cc,b+1),fill=tile)
        d.line((x-2,y-15,x+7,y-9),fill=trim)
        d.rectangle((x-5,y-5,x-2,y-2),fill=outline)
        d.rectangle((x-4,y-5,x-3,y-3),fill=glow)
        d.rectangle((x,y-5,x+2,y),fill=outline)
        d.point((x+1,y-3),fill=trim)
        d.line((x-1,y+1,x+4,y+1),fill=shadow)
    elif kind=='Tower':
        # Round watchtower, masonry seams and a tapered slate roof.
        d.rectangle((x-5,y-15,x+5,y-1),fill=outline)
        d.rectangle((x-4,y-15,x+3,y-1),fill=stone)
        d.line((x-4,y-14,x-4,y-1),fill=bright)
        d.rectangle((x+3,y-14,x+4,y-1),fill=shadow)
        for yy in range(y-12,y,4):
            d.line((x-3,yy,x+3,yy),fill=shadow)
            d.point((x+(1 if yy%8 else -1),yy-1),fill=shadow)
        d.polygon([(x-7,y-15),(x,y-24),(x+7,y-15)],fill=outline)
        d.polygon([(x-5,y-16),(x,y-22),(x+4,y-16)],fill=c((68,103,120)))
        d.line((x,y-22,x-4,y-16),fill=c((122,154,159)))
        d.line((x,y-25,x,y-28),fill=outline)
        d.polygon([(x+1,y-28),(x+5,y-27),(x+1,y-25)],fill=tile)
        for yy in (y-12,y-7):
            d.rectangle((x-1,yy,x+1,yy+2),fill=outline);d.point((x,yy+1),fill=glow)
        d.rectangle((x-1,y-3,x+1,y),fill=outline)
        d.line((x-6,y,x+6,y),fill=bright)
    elif kind=='Windmill':
        d.polygon([(x-3,y-16),(x+3,y-16),(x+6,y),(x-6,y)],fill=outline)
        d.polygon([(x-2,y-15),(x+2,y-15),(x+4,y-1),(x-4,y-1)],fill=bright)
        d.polygon([(x+2,y-15),(x+4,y-1),(x+2,y-1)],fill=shadow)
        d.polygon([(x-5,y-15),(x,y-21),(x+5,y-15)],fill=roof)
        d.point((x,y-8),fill=glow);d.rectangle((x-1,y-3,x+1,y),fill=wood)
        # Long lattice sails, rather than four disconnected square tips.
        cy=y-15
        for dx,dy in [(-1,-1),(1,-1),(-1,1),(1,1)]:
            d.line((x,cy,x+dx*9,cy+dy*9),fill=outline)
            d.line((x+dx*3,cy+dy*4,x+dx*8,cy+dy*9),fill=trim,width=2)
            for t in (4,6,8):d.line((x+dx*(t-1),cy+dy*(t+1),x+dx*(t+1),cy+dy*(t-1)),fill=bright)
        d.rectangle((x-1,cy-1,x+1,cy+1),fill=wood);d.point((x,cy),fill=trim)
    elif kind=='Ruins':
        # Broken stone gateway, recognizable open arch and mossy rubble.
        d.rectangle((x-8,y-12,x-4,y),fill=shadow)
        d.rectangle((x+4,y-11,x+8,y),fill=shadow)
        d.polygon([(x-8,y-12),(x-5,y-17),(x-1,y-19),(x+4,y-17),(x+7,y-14),(x+4,y-12),(x+1,y-15),(x-2,y-15),(x-4,y-12)],fill=stone)
        d.line((x-7,y-13,x-4,y-16,x,y-17),fill=bright)
        d.rectangle((x-8,y-10,x-6,y-1),fill=stone)
        d.rectangle((x+4,y-9,x+6,y-1),fill=stone)
        for yy in (y-9,y-5):
            d.line((x-8,yy,x-4,yy),fill=outline);d.line((x+4,yy,x+7,yy),fill=outline)
        for xx,yy in [(x-10,y),(x-2,y+1),(x+5,y+2)]:
            d.rectangle((xx,yy,xx+3,yy+1),fill=stone);d.point((xx,yy),fill=bright)
        for xx,yy in [(x-7,y-4),(x+5,y-8),(x-4,y+1)]:d.line((xx,yy,xx+2,yy+1),fill=moss,width=2)
    elif kind=='Bridge':
        wc=c((51,126,159));yy=49
        xs=[a for a in range(64) if im.getpixel((a,yy))==wc]
        a,b=max(1,min(xs)-3),min(62,max(xs)+3)
        # Raised stone span with a shallow arch: only overwrite bridge pixels.
        d.polygon([(a,yy-3),(a+3,yy-5),(b-3,yy-5),(b,yy-3),(b,yy+1),(b-3,yy+1),(b-4,yy-1),(a+4,yy-1),(a+3,yy+1),(a,yy+1)],fill=shadow)
        d.line((a,yy-4,a+3,yy-6,b-3,yy-6,b,yy-4),fill=bright,width=2)
        d.line((a+3,yy-3,b-3,yy-3),fill=stone)
        for xx in range(a+3,b-2,3):d.point((xx,yy-4),fill=shadow)
        for xx in (a,b):
            d.rectangle((xx-1,yy-7,xx+1,yy-3),fill=stone)
            d.point((xx,yy-7),fill=glow)
    elif kind=='Boat':
        wc=c((51,126,159))
        candidates=[(xx,yy) for yy in range(40,57) for xx in range(9,55)
            if all(im.getpixel((px,yy))==wc for px in range(xx-6,xx+7))]
        x,y=min(candidates,key=lambda p:abs(p[0]-32)+abs(p[1]-49))
        d.polygon([(x-7,y),(x+7,y),(x+4,y+3),(x-4,y+3)],fill=outline)
        d.line((x-5,y+1,x+5,y+1),fill=wood)
        d.line((x-6,y,x+6,y),fill=trim)
        d.line((x,y-14,x,y),fill=outline)
        d.polygon([(x-1,y-13),(x-6,y-2),(x-1,y-2)],fill=bright)
        d.polygon([(x+1,y-11),(x+6,y-2),(x+1,y-2)],fill=c((207,190,145)))
        d.line((x-1,y-12,x-5,y-3),fill=c((244,230,184)))
        d.line((x+1,y-14,x+4,y-13),fill=tile)
        d.line((x-5,y+4,x-2,y+4),fill=c((139,179,175)))
    return im


def main():
    out=Path('runs/object_proposals/terrain_v2');out.mkdir(parents=True,exist_ok=True)
    sheet=Image.new('RGB',(6*268,2*302+44),'#202028');d=ImageDraw.Draw(sheet)
    d.text((10,10),'DESIGN V2 | drawn at native 64x64 | 4x pixel zoom | proposed dataset art, not model generations',fill='white')
    for row,sky in enumerate(['day','night']):
        for col,kind in enumerate(['Bridge','Tower','Cabin','Windmill','Boat','Ruins']):
            im=scene(kind,sky);assert im.size==(64,64)
            im.save(out/f'{sky}_{kind.lower()}_64.png')
            x,y=col*268+6,row*302+44
            d.text((x,y),f'{kind} / {sky}',fill='white')
            sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+20))
    sheet.save(out/'terrain_objects_v2.png')
    print(out/'terrain_objects_v2.png')


if __name__=='__main__':main()
