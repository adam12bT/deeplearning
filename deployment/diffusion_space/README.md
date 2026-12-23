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

Release: landscape-diffusion-general-v1, original whole-image diffusion best
epoch 29 (35 epochs completed). Selected for general demo use after the full
local checkpoint inventory, 126-image screening and 208-output finalist review.
Uses 100 DDIM steps and classifier-free guidance 2.
The source checkpoint SHA-256 is returned with every generation.

This is a qualitative deployment choice, not a statistically proven winner
on every prompt. Familiar scenes generally work better than unseen
combinations. Snow + volcano and snow + campfire remain unreliable; snow + river
often fails. Enlarging the preview does not add resolution.

Old local checkpoints were deleted in the user-approved disk cleanup. Previous
deployed releases remain in Hugging Face commit history. The fine-tune occasionally generates
snow campsites; Transformers sometimes generate snow volcanoes better, but
these special cases did not make them consistently stronger across all scenes.
