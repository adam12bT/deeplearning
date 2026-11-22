"""Direct whole-image diffusion demo; no renderer, tokenizer or pasted objects."""
import secrets
import threading
import time
from pathlib import Path

import gradio as gr
import spaces
import torch
from PIL import Image
from transformer.landscape_diffusion import LandscapeDiffusion

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)
bundle = torch.load(ROOT / 'model.pt', map_location='cpu', weights_only=True)
version = bundle.get('release_version', 'diffusion-controls-v1')
model = LandscapeDiffusion(**bundle['config']).eval()
model.load_state_dict(bundle['model_state'], strict=True)
fields = bundle['conditions_metadata']['condition_fields']
names = bundle['conditions_metadata']['condition_names']
lock = threading.Lock()


@spaces.GPU(duration=60)
def generate(sky, landform, ground, water, objects, seed, keep_seed):
    values = dict(zip(('sky', 'landform', 'ground', 'water', 'objects'),
                      (sky, landform, ground, water, objects)))
    if any(values[f] not in names[f] for f in fields):
        raise gr.Error('Choose supported scene controls.')
    if not keep_seed:
        seed = secrets.randbelow(2147483648)
    if seed is None or not 0 <= float(seed) <= 2147483647 or int(seed) != seed:
        raise gr.Error('Seed must be an integer between 0 and 2147483647.')
    with lock, torch.inference_mode():
        began = time.perf_counter()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        conditions = torch.tensor([[names[f].index(values[f]) for f in fields]], device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            result = model.sample(conditions, seed=int(seed), sampling_steps=100, guidance=2.)
        pixels = ((result[0].float().permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).round().astype('uint8')
        image = Image.fromarray(pixels)
        info = dict(model_version=version, epoch=bundle['epoch'],
                    checkpoint_sha256=bundle['source_checkpoint_sha256'],
                    features=values, seed=int(seed), steps=100, guidance=2.,
                    seconds=round(time.perf_counter() - began, 2))
        return image, image.resize((512, 512), Image.Resampling.NEAREST), info, int(seed)


with gr.Blocks(title='Pixel Landscape Diffusion') as demo:
    gr.Markdown('# Pixel Landscape Diffusion\nDirect 64×64 generation from scene controls and noise. '
                'Experimental combinations may omit or replace requested features.')
    with gr.Row():
        defaults = dict(sky='night', landform='mountains', ground='snow', water='frozen_lake', objects='igloo')
        controls = [gr.Dropdown(names[f], value=defaults[f], label=f.title()) for f in fields]
    seed = gr.Number(value=759301, precision=0, label='Seed')
    keep_seed = gr.Checkbox(value=False, label='Keep seed (otherwise random)')
    button = gr.Button('Generate', variant='primary')
    preview = gr.Image(label='Nearest-neighbor preview', type='pil', format='png')
    native = gr.Image(label='Native 64×64 PNG', type='pil', format='png')
    details = gr.JSON(label='Model version and generation details')
    button.click(generate, inputs=controls + [seed, keep_seed],
                 outputs=[native, preview, details, seed], api_name='generate', concurrency_limit=1)

demo.queue(max_size=10, default_concurrency_limit=1)

def model_info():
    return dict(model_version=version, epoch=bundle['epoch'],
                checkpoint_sha256=bundle['source_checkpoint_sha256'], resolution=[64, 64])

# A quota-free endpoint lets deployment checks verify the loaded checkpoint.
with demo:
    info_button = gr.Button('Model information', visible=False)
    info_output = gr.JSON(visible=False)
    info_button.click(model_info, outputs=info_output, api_name='model_info', queue=False)

if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', ssr_mode=False)
