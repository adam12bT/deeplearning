"""Native 64x64 layered landscapes with five independent condition labels.

Build in a staging directory, inspect previews, then explicitly replace old data.
No AI image service, copied scene crops, or antialiased resizing is involved.
"""
import argparse
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

FIELDS = {
    'sky': ['dawn', 'day', 'night', 'sunset'],
    'landform': ['plains', 'mountains', 'volcano', 'floating'],
    'ground': ['grass', 'sand', 'rock', 'marsh', 'autumn', 'jungle'],   # new values go last: old indices never move
    'water': ['none', 'river', 'lake', 'ocean'],
    'objects': ['none', 'trees', 'settlement'],
}
HOLDOUTS = [dict(sky='night',landform='volcano',ground='sand'),
            dict(sky='sunset',landform='mountains',ground='grass')]
# Combinations that make no sense and are never generated (a swamp sits on flat land).
EXCLUDED = [dict(ground='marsh',landform='mountains'), dict(ground='marsh',landform='volcano')]
# Words people type for each value. The text interpreter (LLM) is built from FIELDS, EXCLUDED
# and WORDS, so a new biome added here is understood without touching the backend.
WORDS = {
    'night': ['moon', 'moonlight', 'stars'], 'sunset': ['dusk', 'evening'], 'dawn': ['sunrise', 'morning'],
    'mountains': ['hills', 'peaks'], 'volcano': ['lava', 'eruption'],
    'floating': ['sky platform', 'floating island', 'sky island', 'floating islands', 'islands in the sky'],
    'autumn': ['fall', 'autumnal', 'golden leaves', 'orange leaves'],
    'jungle': ['rainforest', 'tropical forest', 'tropics'],
    'sand': ['desert', 'beach', 'dunes'], 'rock': ['stone', 'rocky', 'barren'],
    'marsh': ['swamp', 'bog', 'wetland', 'bayou', 'fen', 'mire'],
    'ocean': ['sea', 'coast'], 'lake': ['pond'], 'river': ['stream', 'creek'],
    'trees': ['forest', 'woods'], 'settlement': ['village', 'houses', 'town'],
}
SIZE = 64
GROUND_COLORS = {'grass':(91,136,76),'sand':(197,158,96),'rock':(122,127,126),'marsh':(96,108,62),
                 'autumn':(166,108,54),'jungle':(46,100,50)}


def mix(a,b,t):
    return tuple(max(4,min(255,round(x*(1-t)+y*t))) for x,y in zip(a,b))


def light(color,sky):
    if sky=='night': return mix(tuple(round(c*.49) for c in color),(25,32,65),.30)
    if sky=='sunset': return mix(color,(177,101,94),.20)
    if sky=='dawn': return mix(color,(169,148,161),.16)
    return color


def ridge(r,base,amplitude,step=8):
    return [(x,base+r.randint(-amplitude,amplitude)) for x in range(-4,73,step)]


def swamp_backdrop(image,draw,seed,sky,horizon,haze):
    """Far cypress line and a mist band. Own RNG, so the main random stream is untouched."""
    s=random.Random(seed^0x5A4A11)
    tree=mix(light((48,78,62),sky),haze,.28)
    x=s.randint(-2,3)
    while x<66:
        h=s.randint(3,9); w=s.randint(2,4); base=horizon+6
        draw.line((x,base,x,base-h),fill=tree)
        draw.ellipse((x-w,base-h-2,x+w,base-h+1),fill=tree)
        draw.ellipse((x-w+1,base-4,x+w-1,base),fill=tree)
        x+=s.randint(4,8)
    mist=mix(light((198,212,194),sky),haze,.45)
    for y,t in ((horizon+4,.22),(horizon+5,.45),(horizon+6,.55),(horizon+7,.30)):
        for x in range(64):
            image.putpixel((x,y),mix(image.getpixel((x,y)),mist,t))


def swamp_surface(image,draw,seed,sky,horizon,water_mask,haze):
    """Mud banks, shallow pools, lily pads and cattails (marsh only).

    Pools are decoration: they stay out of water_mask so the water label and
    water_pixels keep their meaning. They are kept small when water='none'.
    """
    s=random.Random(seed^0xB06)
    wet=lambda x,y: water_mask.getpixel((x,y))>0
    mud=light((70,66,42),sky); moss=light((118,132,58),sky)
    pool=mix(light((50,82,70),sky),haze,.10); glint=mix(pool,haze,.40)
    for _ in range(10):
        x,y=s.randrange(64),s.randint(horizon+9,63); w=s.randint(2,5)
        color=s.choice([mud,moss])
        for xx in range(max(0,x-w),min(64,x+w)):
            if not wet(xx,y): draw.point((xx,y),fill=color)
    for _ in range(s.randint(1,2)):
        x,y=s.randint(4,59),s.randint(horizon+11,61); w=s.randint(3,6)
        for dy,half in ((-1,w-2),(0,w),(1,w-1)):
            for xx in range(max(0,x-half),min(64,x+half+1)):
                if y+dy<64 and not wet(xx,y+dy): draw.point((xx,y+dy),fill=pool)
        for xx in range(max(0,x-1),min(64,x+2)):
            if not wet(xx,y): draw.point((xx,y),fill=glint)
    # lily pads, only fully inside labelled water
    spots=[(x,y) for y in range(horizon+10,63) for x in range(2,62)
           if all(wet(xx,y) for xx in range(x-2,x+3)) and wet(x,y+1)]
    pad=light((92,148,66),sky); shade=light((48,92,52),sky); bloom=light((238,190,205),sky)
    done=[]
    s.shuffle(spots)
    for x,y in spots:
        if len(done)>=3: break
        if any(abs(x-a)<6 and abs(y-b)<3 for a,b in done): continue
        done.append((x,y))
        draw.line((x-1,y,x+1,y),fill=pad); draw.line((x,y+1,x+1,y+1),fill=shade)
        if len(done)%3==1: draw.point((x,y-1),fill=bloom)
    # cattails along shores, or in tufts on open mud
    shore=[(x,y) for y in range(horizon+10,63) for x in range(2,62)
           if not wet(x,y) and wet(x,y+1)]
    if not shore:
        shore=[(x,y) for y in range(horizon+12,63) for x in range(2,62) if not wet(x,y)]
    reed=light((150,166,80),sky); reed_dark=light((86,112,54),sky); head=light((112,68,36),sky)
    for x,y in sorted(s.sample(shore,min(len(shore),s.randint(2,3))),key=lambda p:p[1]):
        draw.line((x-1,y,x-2,y-3),fill=reed_dark); draw.line((x+1,y,x+2,y-3),fill=reed_dark)
        h=s.randint(4,6)
        draw.line((x,y,x,y-h),fill=reed)
        draw.line((x,y-h,x,y-h+1),fill=head)
    if sky=='night':
        for _ in range(s.randint(9,14)):
            x,y=s.randint(2,61),s.randint(horizon+2,58)
            for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
                image.putpixel((x+dx,y+dy),mix(image.getpixel((x+dx,y+dy)),(196,226,92),.25))
            image.putpixel((x,y),(226,250,128))


def autumn_backdrop(image,draw,seed,sky,horizon,haze):
    """A far line of round autumn trees in warm colours, softened by haze. Own RNG."""
    s=random.Random(seed^0xA07A)
    colors=[light(c,sky) for c in ((196,92,44),(220,150,54),(168,60,40),(204,124,48))]
    x=s.randint(-3,2)
    while x<67:
        w=s.randint(2,4); h=s.randint(2,4); base=horizon+6
        color=mix(s.choice(colors),haze,.35)
        draw.ellipse((x-w,base-h-w,x+w,base),fill=color)
        x+=s.randint(3,6)


def autumn_surface(image,draw,seed,sky,horizon,water_mask):
    """Fallen leaves on the ground, with a few small piles. Own RNG."""
    s=random.Random(seed^0xFA11)
    wet=lambda x,y: water_mask.getpixel((x,y))>0
    leaves=[light(c,sky) for c in ((206,70,42),(232,178,64),(222,124,46),(150,58,36))]
    for _ in range(s.randint(45,70)):
        x,y=s.randrange(64),s.randint(horizon+9,63)
        if not wet(x,y): draw.point((x,y),fill=s.choice(leaves))
    for _ in range(s.randint(1,3)):
        x,y=s.randint(3,60),s.randint(horizon+12,62)
        for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(-2,0),(2,0)):
            if 0<=x+dx<64 and not wet(x+dx,y+dy): draw.point((x+dx,y+dy),fill=s.choice(leaves))


def jungle_backdrop(image,draw,seed,sky,horizon,haze):
    """A dense far canopy with a few tall emergent trees, under a light mist. Own RNG."""
    s=random.Random(seed^0x1A6E)
    dark=mix(light((30,78,44),sky),haze,.30); mid=mix(light((48,104,54),sky),haze,.30)
    x=s.randint(-4,0)
    while x<68:
        w=s.randint(3,5); base=horizon+7; h=s.randint(3,6)
        draw.ellipse((x-w,base-h-2,x+w,base+1),fill=s.choice([dark,mid]))
        x+=s.randint(3,5)
    for _ in range(s.randint(1,3)):
        x=s.randint(4,59); h=s.randint(8,12); base=horizon+5
        draw.line((x,base,x,base-h),fill=dark)
        draw.ellipse((x-5,base-h-2,x+5,base-h+2),fill=mid)
        draw.line((x-4,base-h-2,x+3,base-h-2),fill=mix(mid,haze,.2))
    mist=mix(light((206,222,204),sky),haze,.40)
    for y,t in ((horizon+6,.18),(horizon+7,.30),(horizon+8,.15)):
        for x in range(64):
            image.putpixel((x,y),mix(image.getpixel((x,y)),mist,t))


def jungle_surface(image,draw,seed,sky,horizon,water_mask):
    """Ferns, broad-leaf bushes and a few bright flowers. Own RNG."""
    s=random.Random(seed^0x7E44)
    wet=lambda x,y: water_mask.getpixel((x,y))>0
    fern=light((86,160,70),sky); bush=light((34,86,44),sky); bush_top=light((64,128,58),sky)
    flowers=[light(c,sky) for c in ((232,64,84),(246,170,54),(222,96,180))]
    for _ in range(s.randint(4,7)):   # bushes
        x,y=s.randint(2,61),s.randint(horizon+10,62); w=s.randint(2,4)
        if any(wet(xx,y) for xx in range(max(0,x-w),min(64,x+w+1))): continue
        draw.ellipse((x-w,y-2,x+w,y+1),fill=bush); draw.line((x-w+1,y-2,x+w-1,y-2),fill=bush_top)
        if s.random()<.5: draw.point((x+s.randint(-w+1,w-1),y-1),fill=s.choice(flowers))
    for _ in range(s.randint(5,9)):   # ferns: little fans of leaves
        x,y=s.randint(2,61),s.randint(horizon+10,63)
        if wet(x,y): continue
        for dx,dy in ((-2,-2),(0,-3),(2,-2),(-3,-1),(3,-1)):
            draw.line((x,y,x+dx,y+dy),fill=fern)


def draw_prop(draw,r,x,y,ground,objects,sky):
    """One tree or house standing at (x, y). Uses r in the same order as before the move."""
    if objects=='trees' and ground=='marsh':
        # Mangrove: a round canopy held up on three arching roots.
        root=light((96,70,46),sky); leaves=light((52,104,58),sky); top_leaves=light((88,140,72),sky)
        lift=r.randint(4,5); top=y-lift
        for dx in (-3,0,3):
            draw.line([(x,top),(x+dx,y)],fill=root)
        rad=r.randint(4,5)
        dark=light((34,72,46),sky); moss=light((140,156,112),sky)
        draw.line((x,top,x,top-2),fill=root,width=2)
        for ox,oy,s_ in ((-3,-2,rad-1),(3,-3,rad-1),(0,-5,rad)):
            draw.ellipse((x+ox-s_,top+oy-s_+1,x+ox+s_,top+oy+s_-2),fill=dark)
            draw.ellipse((x+ox-s_+1,top+oy-s_+1,x+ox+s_-1,top+oy),fill=leaves)
            draw.line((x+ox-1,top+oy-s_+2,x+ox+1,top+oy-s_+2),fill=top_leaves)
        for mx,ml in ((-4,2),(4,2)):
            draw.line((x+mx,top-1,x+mx,top-1+ml),fill=moss)
    elif objects=='trees' and ground=='autumn':
        # Round broadleaf tree in red, orange or yellow.
        height=r.randint(6,9); trunk=light((96,66,44),sky)
        tone=r.choice([(204,70,42),(230,150,48),(214,104,40),(236,190,66)])
        leaves=light(tone,sky); dark=light(tuple(round(c*.72) for c in tone),sky)
        top_leaves=mix(leaves,light((250,224,140),sky),.35)
        draw.line((x,y,x,y-height),fill=trunk)
        draw.ellipse((x-4,y-height-5,x+4,y-height+2),fill=dark)
        draw.ellipse((x-4,y-height-5,x+3,y-height+1),fill=leaves)
        draw.line((x-2,y-height-4,x+1,y-height-4),fill=top_leaves)
        for _ in range(2):
            draw.point((x+r.randint(-6,6),y-r.randint(0,height)),fill=leaves)
    elif objects=='trees' and ground=='jungle':
        # Tall rainforest tree: wide two-tone canopy with hanging vines.
        height=r.randint(9,13); trunk=light((84,64,44),sky)
        dark=light((26,70,40),sky); leaves=light((50,118,56),sky); top_leaves=light((96,160,72),sky)
        vine=light((60,110,48),sky); w=r.randint(5,7)
        draw.line((x,y,x,y-height),fill=trunk)
        draw.line((x-1,y,x-2,y+1),fill=trunk); draw.line((x+1,y,x+2,y+1),fill=trunk)
        draw.ellipse((x-w,y-height-4,x+w,y-height+2),fill=dark)
        draw.ellipse((x-w+1,y-height-4,x+w-1,y-height),fill=leaves)
        draw.line((x-w+3,y-height-4,x+w-3,y-height-4),fill=top_leaves)
        for vx in (x-w+1,x+w-1):
            draw.line((vx,y-height+1,vx,y-height+1+r.randint(2,4)),fill=vine)
    elif objects=='trees':
        height=r.randint(7,12)
        trunk=light((95,72,51),sky)
        draw.line((x,y,x,y-height),fill=trunk,width=1)
        leaves=light((45,103,64),sky)
        if ground=='sand':
            for dx,dy in [(-6,-1),(-4,-3),(5,-2),(6,1)]:
                draw.line((x,y-height,x+dx,y-height+dy),fill=leaves,width=1)
        else:
            draw.polygon([(x,y-height-2),(x-4,y-4),(x+4,y-4)],fill=leaves)
            draw.polygon([(x,y-height+1),(x-5,y-2),(x+4,y-2)],fill=mix(leaves,light((103,153,81),sky),.3))
    elif ground=='marsh':
        # Stilt hut: a plain wooden box on three legs, straw roof.
        w,h=r.randint(6,8),4; lift=3
        wall=light((128,94,60),sky); roof=light((176,150,86),sky); leg=light((70,52,34),sky)
        for lx in (x-w//2,x,x+w//2): draw.line((lx,y,lx,y-lift),fill=leg)
        draw.rectangle((x-w//2,y-lift-h,x+w//2,y-lift),fill=wall)
        draw.polygon([(x-w//2-2,y-lift-h),(x,y-lift-h-4),(x+w//2+2,y-lift-h)],fill=roof)
        draw.rectangle((x-1,y-lift-2,x,y-lift-1),fill=(246,196,98) if sky=='night' else (60,44,30))
    elif ground=='jungle':
        # Round hut with a tall thatched cone roof.
        w=r.randint(5,7); h=3
        wall=light((168,138,84),sky); roof=light((150,118,58),sky); roof_dark=light((112,84,42),sky)
        draw.rectangle((x-w//2,y-h,x+w//2,y),fill=wall)
        draw.polygon([(x-w//2-2,y-h),(x,y-h-6),(x+w//2+2,y-h)],fill=roof)
        draw.line((x,y-h-6,x+w//2+2,y-h),fill=roof_dark)
        draw.rectangle((x-1,y-2,x,y),fill=(246,196,98) if sky=='night' else (60,44,30))
    else:
        w,h=r.randint(4,6),r.randint(4,7)
        wall=light((195,178,139),sky); roof=light((141,77,61),sky)
        draw.rectangle((x-w//2,y-h,x+w//2,y),fill=wall)
        draw.polygon([(x-w//2-1,y-h),(x,y-h-4),(x+w//2+1,y-h)],fill=roof)
        draw.rectangle((x,y-2,x+1,y),fill=light((79,69,57),sky))
        draw.point((x-1,y-h+2),fill=(246,196,98) if sky=='night' else (77,122,139))


def render_floating(image,draw,r,seed,labels,bottom):
    """Sky platforms: a big floating island carrying the ground, water and props, with small
    islands around it. A river pours off the edge as a waterfall, a lake is a pond on top, and
    the ocean lies far below; without water a sea of clouds fills the bottom."""
    sky,land,ground,water,objects=(labels[k] for k in FIELDS)
    base=light(GROUND_COLORS[ground],sky); lip_color=mix(base,(40,55,48),.25)
    earth=light((128,96,66),sky); earth_dark=light((84,62,48),sky); stone=light((120,116,110),sky)
    root=light((96,70,46),sky); vine=light((60,110,48),sky)
    cloud=mix(bottom,(237,224,208),.50) if sky!='night' else (58,66,94)
    cloud_dark=mix(cloud,(120,130,150),.25) if sky!='night' else (44,52,80)
    ground_mask=Image.new('L',(64,64)); gd=ImageDraw.Draw(ground_mask)
    water_mask=Image.new('L',(64,64)); wd=ImageDraw.Draw(water_mask)
    wc=light({'marsh':(56,98,90),'jungle':(40,128,132)}.get(ground,(51,126,159)),sky)
    foam=mix(wc,light((222,236,236),sky),.55)
    # distant islets in the haze
    for _ in range(r.randint(2,4)):
        x,y,w=r.randint(0,63),r.randint(18,32),r.randint(2,5)
        c=mix(earth_dark,bottom,.60)
        draw.polygon([(x-w,y),(x+w,y),(x+1,y+w+2)],fill=c); draw.line((x-w,y,x+w,y),fill=mix(base,bottom,.55))
    # far below: ocean or a sea of clouds
    if water=='ocean':
        sea=r.randint(54,57); deep=mix(wc,bottom,.30)
        draw.rectangle((0,sea,63,63),fill=deep); wd.rectangle((0,sea,63,63),fill=255)
        draw.line((0,sea,63,sea),fill=mix(deep,bottom,.45))
        for _ in range(18):
            x,y=r.randrange(64),r.randint(sea+1,63)
            draw.line((x,y,min(63,x+r.randint(1,3)),y),fill=mix(deep,foam,.35))
    else:
        for _ in range(14):
            x,y,w=r.randint(-4,66),r.randint(55,62),r.randint(5,10)
            draw.ellipse((x-w,y-3,x+w,y+6),fill=cloud_dark); draw.ellipse((x-w+1,y-3,x+w-1,y+3),fill=cloud)
    def island(cx,half,top,depth,drop):
        """Surface rows top..top+depth, underside hanging down to top+depth+drop. Returns the surface polygon."""
        lip=top+depth
        up=[(x,top+r.randint(-1,0)) for x in range(cx-half+2,cx+half-1,4)]
        surface=[(cx-half,top+2)]+up+[(cx+half,top+2),(cx+half,lip),(cx-half,lip)]
        tip=(cx+r.randint(-half//4,half//4),lip+drop)
        under=[(cx-half,lip),(cx-half*3//4,lip+drop//3+r.randint(0,2)),(cx-half*2//5,lip+drop*2//3+r.randint(-1,1)),tip,
               (cx+half*2//5,lip+drop*2//3+r.randint(-1,1)),(cx+half*3//4,lip+drop//3+r.randint(0,2)),(cx+half,lip)]
        draw.polygon(under,fill=earth)
        draw.polygon([(cx+half//5,lip),(cx+half,lip),under[-2],under[-3],tip],fill=earth_dark)
        for y in range(lip+2,lip+drop,3):   # rock strata
            xs=[x for x in range(cx-half,cx+half+1) if image.getpixel((x%64,y))==earth] if 0<=y<64 else []
            for x in xs[::2]:
                if 0<=x<64 and r.random()<.35: draw.point((x,y),fill=stone)
        draw.polygon(surface,fill=base); gd.polygon(surface,fill=255)
        draw.line((cx-half,lip,cx+half,lip),fill=lip_color)
        draw.line((cx-half+1,lip+1,cx+half-1,lip+1),fill=earth_dark)
        for _ in range(max(2,half//4)):   # dangling roots or vines
            x=r.randint(cx-half*2//3,cx+half*2//3); y=lip+r.randint(2,drop//2)
            draw.line((x,y,x,y+r.randint(2,5)),fill=vine if ground in ('jungle','marsh') else root)
        return surface,lip
    # small side islands, behind the main one
    side=[]
    for _ in range(r.randint(1,2)):
        half=r.randint(4,7); cx=r.choice([r.randint(half,14),r.randint(50,63-half)]); top=r.randint(18,30)
        if any(abs(cx-a)<half+b+2 for a,b,_ in side): continue
        _,lip=island(cx,half,top,2,r.randint(6,10)); side.append((cx,half,top))
    # the main island
    cx=r.randint(26,38); half=r.randint(19,25); top=r.randint(38,43); depth=r.randint(6,8)
    surface,lip=island(cx,half,top,depth,r.randint(10,15))
    left,right=cx-half,cx+half
    for _ in range(40):   # ground marks
        x,y=r.randint(left+1,right-1),r.randint(top+2,lip-1)
        shade=mix(base,r.choice([(205,196,158),(48,73,59),(151,139,108)]),.23)
        draw.line((x,y,min(right-1,x+r.randint(0,2)),y),fill=shade)
    if water=='river':
        x0=r.randint(left+8,right-8); x1=max(left+3,min(right-4,x0+r.randint(-6,6)))
        for y in range(top+1,lip+1):
            t=(y-top)/max(1,lip-top); x=round(x0+(x1-x0)*t); w=1+round(t*2)
            draw.line((x-w,y,x+w,y),fill=wc); wd.line((x-w,y,x+w,y),fill=255)
        for y in range(lip+1,64):   # the waterfall
            draw.line((x1-3,y,x1+3,y),fill=wc); wd.line((x1-3,y,x1+3,y),fill=255)
            if r.random()<.6: draw.point((x1+r.randint(-3,3),y),fill=foam)
        for _ in range(8):
            mx=x1+r.randint(-7,7); my=r.randint(58,63); draw.ellipse((mx-2,my-1,mx+2,my+1),fill=cloud)
    elif water=='lake':
        w=r.randint(6,10); x=r.randint(left+w+3,right-w-3); y=r.randint(top+3,lip-2)
        draw.ellipse((x-w,y-2,x+w,y+2),fill=lip_color); draw.ellipse((x-w+1,y-1,x+w-1,y+1),fill=wc)
        wd.ellipse((x-w+1,y-1,x+w-1,y+1),fill=255)
        draw.line((x-w//2,y,x-w//2+2,y),fill=foam)
    s=random.Random(seed^0xF10A7)   # ground details, own RNG
    wet=lambda x,y: water_mask.getpixel((x,y))>0
    detail={'autumn':[(206,70,42),(232,178,64),(222,124,46)],'jungle':[(86,160,70),(232,64,84)],
            'marsh':[(70,66,42),(118,132,58)],'grass':[(120,166,90),(236,222,120)],
            'sand':[(218,186,124),(170,134,80)],'rock':[(150,152,148),(96,100,100)]}[ground]
    for _ in range(s.randint(14,22)):
        x,y=s.randint(left+1,right-1),s.randint(top+2,lip-1)
        if 0<=x<64 and not wet(x,y) and ground_mask.getpixel((x,y)): draw.point((x,y),fill=light(s.choice(detail),sky))
    placed=[]
    if objects!='none':
        want=r.randint(2,4)
        for _ in range(200):
            if len(placed)>=want: break
            x,y=r.randint(left+5,right-5),r.randint(top+3,lip-1)
            if any(water_mask.getpixel((xx,yy)) for xx,yy in [(x,y),(x-3,y),(x+3,y),(x,y-2)]): continue
            if any(abs(x-px)<8 and abs(y-py)<4 for px,py in placed): continue
            placed.append((x,y))
        for cxs,hs,ts in side:   # a small prop on a side island now and then
            if objects=='trees' and r.random()<.6: placed.append((cxs,ts+1))
        if not placed: raise ValueError(f'No dry ground for requested objects: {labels}, seed={seed}')
        for x,y in sorted(placed,key=lambda p:p[1]):
            draw_prop(draw,r,x,y,ground,objects,sky)
    image.info['visible_objects']=len(placed)
    image.info['water_pixels']=sum(bool(p) for p in water_mask.tobytes())
    image.info['ground_mask']=ground_mask
    image.info['water_mask']=water_mask
    return image


def render_scene(labels,seed,*,clean_edges=False,foreground_space=False,river_style=None,geometry_ground=None):
    r=random.Random(seed)
    sky,land,ground,water,objects=(labels[k] for k in FIELDS)
    for field,value in labels.items():
        if field not in FIELDS or value not in FIELDS[field]:
            raise ValueError(f'Invalid feature {field}={value}')
    if excluded(labels): raise ValueError(f'Combination is not generated: {labels}')
    palettes={
        'day':((56,133,190),(191,223,224)),
        'night':((12,18,43),(63,71,101)),
        'dawn':((91,91,139),(243,190,158)),
        'sunset':((100,68,124),(248,164,103)),
    }
    top,bottom=palettes[sky]
    horizon=r.randint(24,26) if foreground_space else r.randint(31,38)
    image=Image.new('RGB',(64,64),bottom)
    draw=ImageDraw.Draw(image)
    # Quantized bands, without the former high-contrast checkerboard pattern.
    for y in range(64):
        t=min(1.,y/max(horizon+6,1))
        draw.line((0,y,63,y),fill=mix(top,bottom,round(t*18)/18))
    if sky=='night':
        for _ in range(r.randint(16,30)):
            x,y=r.randrange(64),r.randint(1,27)
            draw.point((x,y),fill=r.choice([(163,181,204),(214,219,215),(125,150,183)]))
    cx,cy=r.randint(8,55),r.randint(6,15)
    radius=r.choice([3,4,5])
    if clean_edges:
        # Keep celestial silhouettes clear of mountains drawn from y=12.
        cy=max(radius+1,min(cy,10-radius))
    if sky=='night':
        moon=Image.new('L',(64,64)); md=ImageDraw.Draw(moon)
        md.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),fill=255)
        if r.random()<.45:
            md.ellipse((cx-radius+3,cy-radius-1,cx+radius+3,cy+radius-1),fill=0)
        image.paste((232,229,195),(0,0),moon)
    else:
        draw.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),fill=(255,229,155))
        draw.line((cx-radius+1,cy+radius,cx+radius-1,cy+radius),fill=(251,190,124))
    for _ in range(r.randint(1,4)):
        x,y=r.randint(-5,56),r.randint(4,22)
        width=r.randint(6,16)
        cloud=mix(bottom,(237,224,208),.48) if sky!='night' else (52,61,87)
        if clean_edges and (x <= cx+radius+2 and x+width >= cx-radius-2
                            and y-1 <= cy+radius+2 and y+1 >= cy-radius-2):
            continue
        draw.rectangle((x,y,min(63,x+width),y+1),fill=cloud)
        draw.rectangle((x+2,y-1,min(63,x+width-2),y+1),fill=cloud)
    if land=='floating':
        return render_floating(image,draw,r,seed,labels,bottom)
    # Every layer draws over a complete backdrop; no untouched black canvas.
    base=light(GROUND_COLORS[ground],sky)
    far=mix(light((110,128,129),sky),bottom,.30)
    draw.polygon(ridge(r,horizon,3)+[(68,64),(-4,64)],fill=far)
    ground_mask=Image.new('L',(64,64)); gd=ImageDraw.Draw(ground_mask)
    middle=ridge(r,horizon+5,3)+[(68,64),(-4,64)]
    draw.polygon(middle,fill=base);gd.polygon(middle,fill=255)
    foreground=ridge(r,horizon+17,3,12)+[(68,64),(-4,64)]
    draw.polygon(foreground,fill=mix(base,(40,55,48),.13));gd.polygon(foreground,fill=255)
    if land=='mountains':
        for layer in range(2):
            color=light((87+layer*20,103+layer*13,112+layer*6),sky)
            for x in range(-10,76, r.randint(14,22)):
                peakx=x+r.randint(7,16); peaky=r.randint(12,25)+layer*6
                width=r.randint(16,26); foot=horizon+8+layer*3
                draw.polygon([(peakx-width,foot),(peakx,peaky),(peakx+width,foot)],fill=color)
                gd.polygon([(peakx-width,foot),(peakx,peaky),(peakx+width,foot)],fill=0)
                draw.polygon([(peakx,peaky),(peakx+width,foot),(peakx+3,foot)],fill=mix(color,(28,39,58),.25))
                gd.polygon([(peakx,peaky),(peakx+width,foot),(peakx+3,foot)],fill=0)
                if (geometry_ground or ground)=='rock' or r.random()<.45:
                    cap=light((210,216,210),sky)
                    if clean_edges:
                        cap_points=[(peakx-4,peaky+5),(peakx,peaky),(peakx+4,peaky+5),
                                    (peakx+1,peaky+4),(peakx,peaky+5),(peakx-1,peaky+4)]
                    else:
                        cap_points=[(peakx-4,peaky+6),(peakx,peaky),(peakx+5,peaky+7),(peakx+1,peaky+5)]
                    draw.polygon(cap_points,fill=cap);gd.polygon(cap_points,fill=0)
    elif land=='volcano':
        peakx=r.randint(16,48); peaky=r.randint(18,27)
        foot=horizon+r.randint(5,10); half=r.randint(14,23)
        if clean_edges:
            peakx=max(half+1,min(peakx,62-half))
        color=light((81,78,79),sky)
        draw.polygon([(peakx-half,foot),(peakx-4,peaky+2),(peakx+3,peaky),(peakx+half,foot)],fill=color)
        gd.polygon([(peakx-half,foot),(peakx-4,peaky+2),(peakx+3,peaky),(peakx+half,foot)],fill=0)
        draw.polygon([(peakx,peaky+2),(peakx+half,foot),(peakx+4,foot)],fill=mix(color,(35,34,49),.30))
        gd.polygon([(peakx,peaky+2),(peakx+half,foot),(peakx+4,foot)],fill=0)
        draw.line((peakx-3,peaky+2,peakx+3,peaky+1),fill=(255,181,67),width=2)
        points=[(peakx,peaky+2),(peakx+r.randint(-3,3),peaky+7),
                (peakx+r.randint(-6,6),foot-1)]
        draw.line(points,fill=(231,78,44),width=2)
        draw.line(points,fill=(255,182,67),width=1)
        drift=r.choice([-1,1])
        for j in range(r.randint(3,6)):
            x=peakx+drift*j; y=peaky-3-j*2
            shade=mix(light((133,128,129),sky),bottom,min(.7,j*.13))
            draw.rectangle((x-2,y,x+2+j//2,y+2),fill=shade)
    # Sparse, low-contrast ground marks rather than dense noise.
    if ground=='marsh':
        swamp_backdrop(image,draw,seed,sky,horizon,bottom)
    elif ground=='autumn':
        autumn_backdrop(image,draw,seed,sky,horizon,bottom)
    elif ground=='jungle':
        jungle_backdrop(image,draw,seed,sky,horizon,bottom)
    for _ in range(95):
        x,y=r.randrange(64),r.randint(horizon+9,63)
        shade=mix(base,r.choice([(205,196,158),(48,73,59),(151,139,108)]),.23)
        draw.line((x,y,min(63,x+r.randint(0,2)),y),fill=shade)
    water_mask=Image.new('L',(64,64)); wd=ImageDraw.Draw(water_mask)
    wc=light({'marsh':(56,98,90),'jungle':(40,128,132)}.get(ground,(51,126,159)),sky)   # marsh: teal-brown; jungle: turquoise
    edge=light({'sand':(190,179,125),'marsh':(72,58,40),'autumn':(122,90,56),'jungle':(58,70,36)}.get(ground,(99,126,95)),sky)
    if water=='river':
        start=r.randint(18,46); bend=r.randint(-15,15)
        bend_amplitude=r.choice([3,4]); foreground_width=r.randint(9,13)
        frequency=1.3
        if river_style is not None:
            start=river_style['start'];bend=river_style['bend']
            bend_amplitude=river_style['amplitude'];foreground_width=river_style['width']
            frequency=river_style['frequency']
        centers=[]; left=[]; right=[]
        begin=horizon+7
        for y in range(begin,64):
            t=(y-begin)/max(1,63-begin)
            x=start+bend*t+math.sin(t*math.pi*frequency)*bend_amplitude
            width=1+t*foreground_width
            centers.append((x,y)); left.append((round(x-width),y)); right.append((round(x+width),y))
        polygon=left+right[::-1]
        draw.polygon(polygon,fill=wc); wd.polygon(polygon,fill=255)
        draw.line(left,fill=edge,width=1); draw.line(right,fill=edge,width=1)
    elif water=='lake':
        x,y=r.randint(17,45),r.randint(horizon+11,54)
        w,h=r.randint(12,22),r.randint(4,7)
        box=(max(0,x-w),y-h,min(63,x+w),min(63,y+h))
        draw.ellipse(box,fill=edge)
        inner=(box[0]+1,box[1]+1,box[2]-1,box[3]-1)
        draw.ellipse(inner,fill=wc); wd.ellipse(inner,fill=255)
    elif water=='ocean':
        coast=ridge(r,58 if foreground_space else max(horizon+15,52) if clean_edges else max(horizon+9,46),2,8)
        polygon=coast+[(68,64),(-4,64)]
        draw.polygon(polygon,fill=wc); wd.polygon(polygon,fill=255)
        draw.line(coast,fill=edge,width=1)
    if water!='none':
        for _ in range(65):
            x,y=r.randrange(64),r.randint(horizon+7,63)
            if water_mask.getpixel((x,y)):
                color=mix(wc,light((192,213,205),sky),r.uniform(.15,.38))
                for xx in range(x,min(64,x+r.randint(2,5))):
                    if water_mask.getpixel((xx,y)): draw.point((xx,y),fill=color)
    if ground=='marsh':
        swamp_surface(image,draw,seed,sky,horizon,water_mask,bottom)
    elif ground=='autumn':
        autumn_surface(image,draw,seed,sky,horizon,water_mask)
    elif ground=='jungle':
        jungle_surface(image,draw,seed,sky,horizon,water_mask)
    # Place props on ground only, with foreground depth controlled by y.
    placed=[]
    if objects!='none':
        for _ in range(100):
            if len(placed)>=r.randint(4,7): break
            x,y=r.randint(5,58),r.randint(max(horizon+4,39) if clean_edges else max(horizon+7,41),61)
            if clean_edges:
                # Reserve the whole prop footprint, including the roof/canopy.
                if any(water_mask.getpixel((xx,yy)) for xx in range(x-5,x+6)
                       for yy in range(y-12,y+1)):
                    continue
                if any(abs(x-px)<11 and abs(y-py)<13 for px,py in placed):
                    continue
            if any(water_mask.getpixel((xx,yy)) for xx,yy in [(x,y),(x-3,y),(x+3,y),(x,y-2)]): continue
            if any(abs(x-px)<7 and abs(y-py)<5 for px,py in placed): continue
            placed.append((x,y))
        if not placed:
            # Rare: a low horizon plus ocean leaves only a thin dry strip and every random try
            # landed in water. Scan that strip instead. Scenes that placed props never get here,
            # so they render exactly as before.
            low=max(horizon+4,39) if clean_edges else horizon+7
            spots=[(x,y) for y in range(low,62) for x in range(5,59)
                   if not any(water_mask.getpixel((xx,yy)) for xx,yy in [(x,y),(x-3,y),(x+3,y),(x,y-2)])]
            for x,y in r.sample(spots,len(spots)):
                if len(placed)>=4: break
                if any(abs(x-px)<7 and abs(y-py)<5 for px,py in placed): continue
                placed.append((x,y))
        if not placed:
            raise ValueError(f'No dry ground for requested objects: {labels}, seed={seed}')
        for x,y in sorted(placed,key=lambda p:p[1]):
            draw_prop(draw,r,x,y,ground,objects,sky)
    image.info['visible_objects']=len(placed)
    image.info['water_pixels']=sum(bool(p) for p in water_mask.tobytes())
    image.info['ground_mask']=ground_mask
    image.info['water_mask']=water_mask
    return image


def excluded(labels):
    return any(all(labels.get(key)==value for key,value in rule.items()) for rule in EXCLUDED)


def combinations():
    """Every generated label combination, in a stable order."""
    choices=[dict(zip(FIELDS,values)) for values in itertools.product(*FIELDS.values())]
    return [labels for labels in choices if not excluded(labels)]


def reserved(labels):
    return any(all(labels[key]==value for key,value in rule.items()) for rule in HOLDOUTS)


def make_seed(labels,index,master):
    text=json.dumps([master,list(labels.values()),index],separators=(',',':'))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'big')


def plan_images(choices,per_combination,master,fixed_test=0):
    """Return (labels, split, seed) for every image, without rendering.

    With fixed_test, test images come from their own seed stream and count, so
    raising per_combination only appends train/validation images: no test image
    ever moves into training. Validation is every eighth index, so existing
    train/validation assignments never change either.
    """
    rows=[]
    for labels in choices:
        held=reserved(labels)
        if fixed_test:
            rows+=[(labels,'test',make_seed(labels,i,f'fixed-test:{master}')) for i in range(fixed_test)]
            if not held:
                rows+=[(labels,'val' if i%8==7 else 'train',make_seed(labels,i,master)) for i in range(per_combination)]
            continue
        train_count=per_combination*3//4; val_count=per_combination//8
        for index in range(per_combination):
            split=('test' if held else 'train' if index<train_count else
                   'val' if index<train_count+val_count else 'test')
            rows.append((labels,split,make_seed(labels,index,master)))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',default='dataset_v2_build')
    parser.add_argument('--per-combination',type=int,default=32)
    parser.add_argument('--preview-only',action='store_true')
    parser.add_argument('--clean-edges',action='store_true')
    parser.add_argument('--seed',type=int,default=92731)
    parser.add_argument('--fixed-test-per-combination',type=int,default=0,
                        help='Fixed test images per combination from a separate seed stream (0 = legacy index split)')
    args=parser.parse_args()
    if args.fixed_test_per_combination<0: raise SystemExit('--fixed-test-per-combination must be nonnegative')
    root=Path(args.output_dir)
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f'Refusing to overwrite nonempty directory: {root}')
    root.mkdir(parents=True,exist_ok=True)
    preview=root/'previews'; preview.mkdir()
    choices=combinations()
    # Show deliberate scenes, including moon + sand + volcano and river.
    examples=[
        ('day','mountains','grass','river','trees'),
        ('night','volcano','sand','river','none'),
        ('sunset','plains','sand','ocean','trees'),
        ('dawn','mountains','rock','lake','settlement'),
        ('night','plains','grass','lake','settlement'),
        ('day','volcano','rock','none','none'),
        ('sunset','mountains','grass','river','trees'),
        ('dawn','plains','sand','none','settlement'),
        ('dawn','plains','marsh','lake','trees'),
    ]
    sheet=Image.new('RGB',(6*132,len(examples)*154),(25,25,30)); draw=ImageDraw.Draw(sheet)
    for row,values in enumerate(examples):
        labels=dict(zip(FIELDS,values))
        draw.text((4,row*154+4),' / '.join(values))
        for col in range(6):
            image=render_scene(labels,make_seed(labels,col,args.seed),clean_edges=args.clean_edges)
            image.save(preview/f'example_{row}_{col}.png')
            sheet.paste(image.resize((128,128),Image.Resampling.NEAREST),(col*132,row*154+22))
    sheet.save(preview/'overview.png')
    schema={'schema_version':2,'size':[64,64],'condition_fields':list(FIELDS),
            'condition_names':FIELDS,'heldout_rules':HOLDOUTS,'seed':args.seed,
            'clean_edges':args.clean_edges,
            'per_combination':args.per_combination,'generator':'datasets/generate_compositional.py',
            'excluded_rules':EXCLUDED,'allowed_combinations':choices}
    if args.fixed_test_per_combination:
        schema.update(fixed_test_per_combination=args.fixed_test_per_combination,split_scheme='fixed_test_v1')
    (root/'schema.json').write_text(json.dumps(schema,indent=2))
    if args.preview_only:
        print(f'Preview saved: {preview / "overview.png"}'); return
    if args.per_combination<8 or args.per_combination%8:
        raise SystemExit('--per-combination must be a positive multiple of 8, at least 8')
    manifest=[]
    plan=plan_images(choices,args.per_combination,args.seed,args.fixed_test_per_combination)
    for number,(labels,split,seed) in enumerate(plan,1):
        name='v2_'+'_'.join(labels.values())
        filename=f'{name}_{seed:016x}.png'
        path=Path(split)/name/filename
        (root/path.parent).mkdir(parents=True,exist_ok=True)
        image=render_scene(labels,seed,clean_edges=args.clean_edges)
        image.save(root/path,format='PNG')
        manifest.append({'schema_version':2,'filename':filename,'path':path.as_posix(),
                         'split':split,'mood':name,**labels,'terrain':labels['landform'],
                         'seed':seed,'size':[64,64],'channels':3,
                         'visible_objects':image.info['visible_objects'],
                         'water_pixels':image.info['water_pixels'],
                         'split_reason':'heldout_feature_rule' if reserved(labels) else 'fixed_test' if split=='test' and args.fixed_test_per_combination else 'seen_combination'})
        if number%1024==0: print(f'Generated {number}/{len(plan)}',flush=True)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Completed {len(manifest)} images in {root}',flush=True)


if __name__=='__main__':
    main()
