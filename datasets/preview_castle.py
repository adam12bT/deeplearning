"""Preview a castle in the existing terrain; no training data modifications."""
from pathlib import Path
from PIL import Image, ImageDraw
from datasets.preview_objects_v2 import scene


def main():
    out=Path('runs/object_proposals/castle');out.mkdir(parents=True,exist_ok=True)
    sheet=Image.new('RGB',(552,326),'#202028');d=ImageDraw.Draw(sheet)
    d.text((10,8),'CASTLE | native 64x64 scenes | 4x pixel zoom',fill='white')
    for i,sky in enumerate(['day','night']):
        im=scene('Castle',sky)
        assert im.size==(64,64) and im.mode=='RGB'
        im.save(out/f'{sky}_castle_64.png')
        x=10+i*276
        d.text((x,32),sky,fill='white')
        sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,50))
    d.text((10,312),'Procedural design preview - not a trained-model output',fill='white')
    sheet.save(out/'castle_preview.png')
    print(out/'castle_preview.png')


if __name__=='__main__':main()
