"""Bounded sixteen-example diagnostic, with separate familiar validation images."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from datasets.build_campsite_candidate import render_campsite
from training.train_diffusion_inserter import RGBCampsitePairs
from transformer.anchored_rgba import AnchoredRGBA


def examples(split, device):
    data = RGBCampsitePairs(split)
    rows = []; metadata = []
    for i in [j * len(data) // 16 for j in range(16)]:
        entry = data.entries[i]
        rendered = render_campsite({k: entry[k] for k in
            ('sky', 'landform', 'ground', 'water', 'objects')}, entry['background_seed'])
        assert np.array_equal(np.asarray(rendered), data.targets[i].permute(1, 2, 0).numpy())
        x, y = rendered.info['campsite_position']
        bg = data.backgrounds[i].float() / 127.5 - 1
        target = data.targets[i].float() / 127.5 - 1
        # Padding permits anchors near the image edge; invalid pixels never enter loss.
        def crop(t):
            return F.pad(t[None], (24, 24, 20, 20), mode='replicate')[0,
                :, y-14+20:y+6+20, x-8+24:x+16+24]
        valid = crop(torch.ones_like(bg))[:1]
        yy, xx = torch.meshgrid(torch.arange(y-14, y+6), torch.arange(x-8, x+16), indexing='ij')
        valid[0] = ((yy >= 0) & (yy < 64) & (xx >= 0) & (xx < 64))
        local_bg, local_target = crop(bg), crop(target)
        edit = (local_bg != local_target).any(0, keepdim=True) & valid.bool()
        assert int(edit.sum()) == int(data.edits[i].sum()), 'Object outside anchored canvas'
        rows.append((bg, local_bg, local_target, edit.float(), valid,
                     torch.tensor(['dawn', 'day', 'night', 'sunset'].index(entry['sky']))))
        metadata.append(dict(index=i, matched_group=entry['matched_group'],
                             sky=entry['sky'], ground=entry['ground'], anchor=[x, y]))
    return [torch.stack([r[k] for r in rows]).to(device) for k in range(6)], metadata


@torch.inference_mode()
def assess(model, batch):
    bg, crop, target, edit, valid, sky = batch
    prediction, alpha = model.composite(bg, crop, sky)
    mae = ((prediction-target).abs().mean(1, keepdim=True)*edit).sum((1,2,3)) / edit.sum((1,2,3)).clamp_min(1)*127.5
    truth = edit.bool(); alpha = alpha & valid.bool()
    iou = (alpha & truth).sum((1,2,3)) / (alpha | truth).sum((1,2,3)).clamp_min(1)
    return prediction.cpu(), dict(object_mae_255=mae.tolist(), alpha_iou=iou.tolist())


def main():
    torch.set_num_threads(4); torch.manual_seed(739001)
    run = Path('runs/anchored_rgba_pilot'); run.mkdir(exist_ok=False)
    out = Path('checkpoints/anchored_rgba_pilot'); out.mkdir(exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    def status(**kw): (run/'status.json').write_text(json.dumps(kw, indent=2))
    status(status='loading')
    train, tm = examples('train', device); val, vm = examples('val', device)
    assert {r['matched_group'] for r in tm}.isdisjoint({r['matched_group'] for r in vm})
    model = AnchoredRGBA().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    history=[]
    for step in range(1, 2001):
        bg, crop, target, edit, valid, sky = train
        rgb, logits = model(bg, crop, sky)
        foreground = ((rgb-target).abs()*edit).sum()/(3*edit.sum())
        alpha_loss = (F.binary_cross_entropy_with_logits(logits, edit, reduction='none')*valid).sum()/valid.sum()
        composite = rgb*logits.sigmoid()+crop*(1-logits.sigmoid())
        pixel = ((composite-target).abs()*valid).sum()/(3*valid.sum())
        edge = sum((torch.diff(composite,dim=d)-torch.diff(target,dim=d)).abs().mean() for d in (2,3))
        loss = foreground+alpha_loss+pixel+.25*edge
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if step % 100 == 0:
            _, metrics = assess(model, train)
            history.append(dict(step=step, loss=float(loss.detach()), **metrics))
            status(status='running', step=step, max_steps=2000)
            print(f"Step {step}/2000 | loss {float(loss.detach()):.5f} | object MAE {np.mean(metrics['object_mae_255']):.3f}/255 | alpha IoU {np.mean(metrics['alpha_iou']):.4f}", flush=True)
            if max(metrics['object_mae_255']) < 1 and min(metrics['alpha_iou']) > .99: break
    report=dict(training_examples=tm, validation_examples=vm, history=history,
        protocol='From scratch; sixteen train images only. Original RGB targets. Alpha supervises changed pixels including illumination, not physical transparency. Exact fire anchor and sky control supplied. No snow+campsite training; no tokenizer, diffusion, feathering or pasted source sprites. Validation does not select weights or stop training.')
    html=['<html><body style="background:#202128;color:white;font-family:Arial"><h1>Anchored RGB + alpha: 16-example diagnostic</h1><p>Background | original target | learned layer. All images enlarged with nearest-neighbor. Validation is separate familiar scenery.</p>']
    for name, batch in [('train',train),('validation',val)]:
        pred, metrics=assess(model,batch);report[name]=metrics
        sheet=Image.new('RGB',(3*256,16*210),'#202128');draw=ImageDraw.Draw(sheet)
        for i in range(16):
            x,y=(tm if name=='train' else vm)[i]['anchor']
            predicted=batch[0][i].cpu().clone()
            left,top=x-8,y-14
            for cy in range(20):
                for cx in range(24):
                    if 0<=top+cy<64 and 0<=left+cx<64: predicted[:,top+cy,left+cx]=pred[i,:,cy,cx]
            target_full=batch[0][i].cpu().clone()
            for cy in range(20):
                for cx in range(24):
                    if 0<=top+cy<64 and 0<=left+cx<64:target_full[:,top+cy,left+cx]=batch[2][i,:,cy,cx].cpu()
            for col,tensor in enumerate((batch[0][i].cpu(),target_full,predicted)):
                im=Image.fromarray(((tensor.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
                sheet.paste(im.resize((192,192),Image.Resampling.NEAREST),(col*256,i*210+18))
            draw.text((0,i*210),f"{name} {i+1} | object MAE {metrics['object_mae_255'][i]:.2f} | alpha IoU {metrics['alpha_iou'][i]:.3f}",fill='white')
        sheet.save(run/f'{name}.png');html.append(f'<h2>{name}</h2><img src="{name}.png">')
    (run/'index.html').write_text(''.join(html)+'</body></html>')
    (run/'report.json').write_text(json.dumps(report,indent=2))
    torch.save(dict(model_state=model.state_dict(),config=dict(width=64),training_examples=tm),out/'model.pt')
    status(status='completed',step=step,gallery=str(run/'index.html'))
    print('Completed. Gallery:',run/'index.html',flush=True)


if __name__=='__main__':main()
