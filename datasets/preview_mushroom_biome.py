"""Native-resolution mushroom biome concepts; preview only, no data changes."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageChops, ImageFilter
from datasets.generate_compositional import render_scene, light, mix


def scene(style,sky):
    im=render_scene(dict(sky=sky,landform='mountains',ground='grass',water='river',objects='none'),
                    92731,clean_edges=True,foreground_space=True)
    d=ImageDraw.Draw(im)
    ground=im.info['ground_mask']
    forbidden=ImageChops.lighter(ImageChops.invert(ground),im.info['water_mask']).filter(ImageFilter.MaxFilter(3))
    # Recolor only actual dry foreground, keeping water and mountains intact.
    for y in range(64):
        for x in range(64):
            if ground.getpixel((x,y)) and not forbidden.getpixel((x,y)):
                color=im.getpixel((x,y))
                target=(82,102,88) if style=='Glowing grove' else (123,112,82) if style=='Autumn caps' else (77,121,76)
                im.putpixel((x,y),mix(color,light(target,sky),.34))
    def mushroom(x,y,size):
        w,h=(3,5) if size=='small' else (5,9) if size=='medium' else (7,13)
        box=(x-w-1,y-h-1,x+w+1,y+1)
        if box[0]<0 or box[2]>63 or box[1]<0 or box[3]>63:return False
        if forbidden.crop((box[0],box[1],box[2]+1,box[3]+1)).getbbox():return False
        stem=light((210,192,150),sky)
        stemshade=light((150,141,113),sky)
        if style=='Glowing grove':
            cap=(80,183,172) if sky=='night' else (74,151,151)
            shade=(48,115,131) if sky=='night' else (50,114,127)
            highlight=(167,230,196) if sky=='night' else (145,204,178)
            if sky=='night':
                for yy in range(y-1,y+2):
                    for xx in range(x-w,x+w+1):
                        if not forbidden.getpixel((xx,yy)):
                            im.putpixel((xx,yy),mix(im.getpixel((xx,yy)),(69,139,115),.20))
        else:
            cap=light((177,68,56) if style=='Redcap meadow' else (189,122,58),sky)
            shade=light((126,53,49) if style=='Redcap meadow' else (137,87,48),sky)
            highlight=light((235,209,161),sky)
        d.rectangle((x-1,y-h//2,x+1,y),fill=stem)
        d.line((x+1,y-h//2,x+1,y),fill=stemshade)
        d.polygon([(x-w,y-h//2),(x-w+1,y-h+3),(x-2,y-h),(x+2,y-h),
                   (x+w-1,y-h+3),(x+w,y-h//2)],fill=cap)
        d.line((x-w,y-h//2,x+w,y-h//2),fill=shade)
        d.line((x-w+1,y-h//2+1,x+w-1,y-h//2+1),fill=stemshade)
        for dx,dy in [(-2,2),(1,1),(3,4)]:
            if abs(dx)<w:d.point((x+dx,y-h+dy),fill=highlight)
        d.point((x-1,y),fill=light((96,124,76),sky))
        return True
    # Back-to-front props: all bounding boxes checked against terrain and river.
    placed=[]
    for size,preferred in [('small',(12,43)),('small',(51,44)),('medium',(48,57)),
                           ('large',(10,60)),('small',(42,61))]:
        w,h=(3,5) if size=='small' else (5,9) if size=='medium' else (7,13)
        px,py=preferred
        candidates=sorted([(x,y) for y in range(40,62) for x in range(w+1,63-w)],
                          key=lambda p:abs(p[0]-px)+abs(p[1]-py))
        for x,y in candidates:
            bbox=(x-w-1,y-h-1,x+w+1,y+1)
            if any(not (bbox[2]<a or bbox[0]>c or bbox[3]<b or bbox[1]>e) for a,b,c,e in placed):continue
            if mushroom(x,y,size):placed.append(bbox);break
    return im


def main():
    out=Path('runs/mushroom_proposals');out.mkdir(parents=True,exist_ok=True)
    styles=['Redcap meadow','Autumn caps','Glowing grove']
    sheet=Image.new('RGB',(816,640),'#202028');d=ImageDraw.Draw(sheet)
    d.text((9,9),'MUSHROOM BIOME IDEAS | native 64x64 | 4x pixel zoom | procedural previews',fill='white')
    for row,sky in enumerate(['day','night']):
        for col,style in enumerate(styles):
            im=scene(style,sky);assert im.size==(64,64)
            im.save(out/f'{sky}_{style.lower().replace(" ","_")}_64.png')
            x,y=col*272+8,row*302+36
            d.text((x,y),f'{col+1}. {style} / {sky}',fill='white')
            sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+20))
    sheet.save(out/'mushroom_biome_options.png')
    print(out/'mushroom_biome_options.png')


if __name__=='__main__':main()
