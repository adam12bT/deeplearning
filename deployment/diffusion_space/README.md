---
title: Pixel Landscape Diffusion
emoji: 🌙
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
python_version: '3.10'
---

Whole-image RGB diffusion: scene controls → Gaussian noise → complete 64×64 image.
No tokenizer, procedural layout, or object insertion is used during generation.

Release: diffusion-controls-v1, best fine-tuning epoch 10 (12 completed),
initialized from landscape_diffusion_v1 best epoch 29.
Uses 100 DDIM steps and classifier-free guidance 2.
The source checkpoint SHA-256 is returned with every generation.

This is the selected experimental diffusion checkpoint, not a universally best
model on every prompt. Familiar scenes generally work better than unseen
combinations. Snow + volcano and snow + campfire remain unreliable; snow + river
often fails. Enlarging the preview does not add resolution.

The previous Transformer application and its model release are preserved.
