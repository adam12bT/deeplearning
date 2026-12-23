"""Waterfall concepts rendered in native 64x64 terrain; preview only."""
from pathlib import Path
from PIL import Image, ImageDraw
from datasets.generate_compositional import render_scene, light, mix


def scene(style,sky):
    im=render_scene(dict(sky=sky,landform='mountains',ground='grass',water='none',objects='none'),
                    92731,clean_edges=True,foreground_space=True)
    d=ImageDraw.Draw(im)
    rock=light((104,120,116),sky);shade=light((75,95,97),sky)
    edge=light((145,157,140),sky);grass=light((91,136,76),sky)
    water=light((57,135,166),sky)
    stream=mix(water,light((173,213,212),sky),.47)
    foam=light((218,230,213),sky)
    # A rock outcrop belongs to the terrain and supports the upper stream.
    d.polygon([(7,44),(9,34),(17,30),(27,29),(37,31),(47,34),(53,46),(46,49),(16,48)],fill=rock)
    d.polygon([(33,31),(45,34),(53,46),(46,49),(36,46)],fill=shade)
    d.line([(11,35),(18,32),(26,31),(33,32)],fill=edge)
    for x,y in [(15,37),(21,41),(42,38),(47,44),(18,45)]:
        d.line((x,y,x+3,y+1),fill=shade)
    d.polygon([(7,46),(17,47),(23,48),(25,50),(14,50),(5,48)],fill=grass)
    d.polygon([(43,47),(50,45),(56,48),(53,50),(43,49)],fill=grass)
    # Receiving pool, shore, then downstream river. Always physically connected.
    d.ellipse((19,45,47,54),fill=mix(grass,edge,.45))
    d.ellipse((20,46,46,53),fill=water)
    d.polygon([(31,51),(38,51),(40,56),(36,60),(35,63),(24,63),(28,59),(33,55)],fill=water)
    d.line([(30,55),(28,58),(26,61)],fill=stream)
    if style=='Woodland cascade':
        d.line([(19,30),(25,31),(30,33)],fill=water,width=3)
        d.polygon([(28,32),(32,32),(33,39),(37,40),(37,48),(32,49),(32,42),(29,40)],fill=water)
        d.line([(30,33),(31,39),(34,41),(34,48)],fill=stream,width=2)
        d.line((29,40,33,40),fill=foam)
        d.line((32,49,37,49),fill=foam)
        # Sparse trees stay beside the cliff and outside the water corridor.
        for x,y,h in [(8,48,9),(54,54,11)]:
            d.line((x,y-h,x,y),fill=light((95,72,51),sky))
            leaves=light((45,103,64),sky)
            d.polygon([(x,y-h-2),(x-4,y-3),(x+4,y-3)],fill=leaves)
            d.polygon([(x,y-h+2),(x-4,y-1),(x+4,y-1)],fill=leaves)
    elif style=='Single drop':
        d.line([(18,30),(24,31),(31,32)],fill=water,width=3)
        d.polygon([(29,32),(34,32),(35,47),(33,49),(29,47)],fill=water)
        d.line((31,33,31,46),fill=stream,width=2)
        d.line((33,35,33,45),fill=foam)
        d.line((28,48,37,48),fill=foam)
    else:
        d.line([(19,30),(26,31),(34,32),(39,33)],fill=water,width=3)
        for x,top in [(27,32),(37,33)]:
            d.polygon([(x,top),(x+3,top),(x+3,47),(x+1,49),(x-1,47)],fill=water)
            d.line((x+1,top+1,x+1,47),fill=stream)
            d.line((x-1,49,x+4,49),fill=foam)
    for x,y in [(23,50),(39,51),(34,58),(27,62)]:d.line((x,y,x+3,y),fill=stream)
    for x,y in [(28,47),(37,47),(32,50)]:d.point((x,y),fill=foam)
    return im


def main():
    out=Path('runs/waterfall_proposals');out.mkdir(parents=True,exist_ok=True)
    styles=['Woodland cascade','Single drop','Twin falls']
    sheet=Image.new('RGB',(816,640),'#202028');d=ImageDraw.Draw(sheet)
    d.text((9,9),'WATERFALL IDEAS | native 64x64 | 4x nearest-neighbor zoom | procedural previews',fill='white')
    for row,sky in enumerate(['day','night']):
        for col,style in enumerate(styles):
            im=scene(style,sky);assert im.size==(64,64)
            im.save(out/f'{sky}_{style.lower().replace(" ","_")}_64.png')
            x,y=col*272+8,row*302+36
            d.text((x,y),f'{col+1}. {style} / {sky}',fill='white')
            sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+20))
    sheet.save(out/'waterfall_options.png')
    print(out/'waterfall_options.png')


if __name__=='__main__':main()
