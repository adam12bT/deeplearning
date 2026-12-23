"""Side-by-side comparison of two fixed, identically selected crop audits."""
import json
from pathlib import Path
from PIL import Image,ImageDraw


def main():
    old=Path('runs/campsite_codec_audit');new=Path('runs/campsite_codec_candidate_audit')
    a=json.loads((old/'report.json').read_text());b=json.loads((new/'report.json').read_text())
    assert [(e['filename'],e['crop_xyxy']) for e in a['examples']]==[(e['filename'],e['crop_xyxy']) for e in b['examples']]
    summary={key:dict(old=a['summary'][key],candidate=b['summary'][key],
        reduction_percent=100*(1-b['summary'][key]/a['summary'][key]))
        for key in ('crop_mse','crop_mae_8bit','source_edge_gradient_mae')}
    (new/'comparison_metrics.json').write_text(json.dumps(summary,indent=2))
    html=['<html><head><style>body{background:#202028;color:white;font:16px sans-serif}section{display:grid;grid-template-columns:repeat(2,minmax(320px,1fr));gap:16px}article{border:1px solid #555;padding:10px}.images{display:flex;gap:8px}.images img{width:31%;image-rendering:pixelated}figure{margin:0}</style></head><body><h1>Original / current tokenizer / detail candidate</h1><p>Same validation crops throughout. Candidate fitted with training images only. Existing generators have not been retrained or switched.</p><section>']
    for sky in ('dawn','day','sunset','night'):
        board=Image.new('RGB',(720,6*230+30),'#202028');draw=ImageDraw.Draw(board)
        draw.text((5,7),sky+' | SOURCE / CURRENT 3072 / CANDIDATE 4096',fill='white')
        row=0
        for ground in ('grass','sand','rock'):
            for i in (1,2):
                tag=f'{sky}_{ground}_{i}'
                paths=[old/f'{tag}_crop_source.png',old/f'{tag}_crop_reconstruction.png',new/f'{tag}_crop_reconstruction.png']
                html.append(f'<article><h2>{tag}</h2><div class="images">')
                for col,(label,path) in enumerate(zip(('source','current','candidate'),paths)):
                    with Image.open(path) as image:
                        x,y=col*240+5,30+row*230;draw.text((x,y),f'{ground} #{i} {label}',fill='white')
                        scale=min(10,224//image.width,196//image.height)
                        board.paste(image.resize((image.width*scale,image.height*scale),Image.Resampling.NEAREST),(x,y+24))
                    relative='../campsite_codec_audit/'+path.name if col<2 else path.name
                    html.append(f'<figure><img style="width:100%" src="{relative}"><figcaption>{label}</figcaption></figure>')
                html.append('</div></article>');row+=1
        board.save(new/f'{sky}_three_way.png')
    (new/'comparison.html').write_text('\n'.join(html)+'</section></body></html>')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
