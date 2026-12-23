"""Render proposed procedural objects only; never alters the training dataset."""
from pathlib import Path
from PIL import Image, ImageDraw


def preview(kind):
    im = Image.new('RGB', (64,64), '#9acbd7')
    d = ImageDraw.Draw(im)
    d.rectangle((0,35,63,63), fill='#789658')
    stone, dark, wood, roof = '#b7b2a0', '#525965', '#98734e', '#914e40'
    if kind in ('Bridge','Boat'):
        d.rectangle((0,39,63,54), fill='#397f9b')
        for x,y in [(3,43),(19,49),(43,45),(52,51)]:
            d.line((x,y,x+7,y),fill='#73acb9')
    if kind=='Bridge':
        d.rectangle((8,35,55,40),fill=wood)
        d.rectangle((10,40,14,54),fill=dark)
        d.rectangle((49,40,53,54),fill=dark)
        for x in range(9,56,9):d.rectangle((x,28,x+1,37),fill='#705037')
        d.line((9,29,55,29),fill=wood,width=2)
        d.line((9,33,55,33),fill=wood)
    elif kind=='Tower':
        d.rectangle((23,16,41,50),fill=stone)
        d.rectangle((36,16,41,50),fill='#929589')
        for x in (21,29,37):d.rectangle((x,12,x+5,19),fill=stone)
        for y in (25,35):d.rectangle((30,y,33,y+5),fill=dark)
        d.rectangle((29,43,35,50),fill='#665b4c')
        for y in (22,32,41):d.line((24,y,40,y),fill='#a1a394')
    elif kind=='Cabin':
        d.rectangle((17,31,47,49),fill=wood)
        for y in range(34,49,4):d.line((18,y,46,y),fill='#71583f')
        d.rectangle((39,20,42,29),fill=stone)
        d.polygon([(12,32),(31,18),(51,32)],fill=roof)
        d.line((14,31,31,19,49,31),fill='#b66e4c',width=2)
        d.rectangle((29,37,35,49),fill='#504b40')
        for x in (20,39):d.rectangle((x,36,x+5,41),fill='#e7cd86')
    elif kind=='Windmill':
        d.polygon([(27,26),(37,26),(42,51),(22,51)],fill=stone)
        d.polygon([(24,26),(32,17),(40,26)],fill=roof)
        d.rectangle((29,43,34,51),fill=dark)
        for end in [(17,15),(47,45),(17,45),(47,15)]:
            d.line((32,30,*end),fill='#685d4a',width=2)
        for box in [(17,15,22,23),(41,37,46,45),(17,37,22,45),(41,15,46,23)]:
            d.rectangle(box,fill='#e4d9ad')
        d.rectangle((30,28,34,32),fill=wood)
    elif kind=='Boat':
        d.polygon([(16,43),(48,43),(42,49),(23,49)],fill='#79563f')
        d.line((32,22,32,43),fill='#68523f',width=2)
        d.polygon([(30,24),(30,40),(18,40)],fill='#eee0af')
        d.polygon([(34,26),(44,40),(34,40)],fill='#d2ca9f')
    elif kind=='Ruins':
        d.rectangle((17,28,23,49),fill=stone)
        d.rectangle((40,24,46,49),fill=stone)
        d.polygon([(17,28),(17,21),(21,21),(21,25),(26,25),(26,28)],fill=stone)
        d.rectangle((34,22,46,27),fill=stone)
        d.rectangle((17,45,27,49),fill='#929589')
        for box in [(29,47,34,50),(37,52,44,55),(14,52,19,54)]:d.rectangle(box,fill=stone)
        for x,y in [(18,39),(41,33),(21,47)]:d.line((x,y,x+3,y+3),fill='#617850',width=2)
    return im


def main():
    out=Path('runs/object_proposals');out.mkdir(parents=True,exist_ok=True)
    sheet=Image.new('RGB',(840,650),'#f4f5f7');d=ImageDraw.Draw(sheet)
    d.text((20,12),'PROPOSED OBJECTS - procedural pixel previews, not model outputs',fill='#18253a')
    for i,kind in enumerate(['Bridge','Tower','Cabin','Windmill','Boat','Ruins']):
        x=20+(i%3)*280;y=48+(i//3)*300
        im=preview(kind);im.save(out/f'{kind.lower()}.png')
        sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y))
        d.text((x,y+265),kind,fill='#18253a')
    sheet.save(out/'objects_preview.png')
    print(out/'objects_preview.png')


if __name__=='__main__':main()
