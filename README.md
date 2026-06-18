# livemorph

A proof of concept that turns a live webcam feed into a real-time "demon morph"
using image-to-image diffusion. A live face gradually transforms into a demon, the
kind of generative stage visual seen at modern metal shows (such as Bring Me The
Horizon's "AmEN"). Everything runs locally on Apple Silicon through PyTorch's MPS
backend, with no CUDA and no cloud.

Every webcam frame becomes the starting image for an SD-Turbo img2img pass under a
fixed prompt. Because the real frame acts as the seed, the output follows the
subject's actual pose and movement instead of drifting off on its own. The goal is
an interactive and convincing result, not a perfectly smooth one.

![Demo: live input on the left, AI demon morph on the right](diffusion_demo.png)

## Requirements

- An Apple Silicon Mac and Python 3.11.
- A webcam, with camera access granted in System Settings, Privacy & Security,
  Camera.
- No CUDA, TensorRT, or xformers anywhere.

The models download automatically on first run:
`stabilityai/sd-turbo` and the tiny VAE `madebyollin/taesd`.

## Setup and run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python realtime_morph.py
```

The first run downloads the models, and the first frame is slow while Metal
compiles its kernels. This is the warmup, not a hang. Pressing `v` once the app is
running shows the live input next to the morph.

## Live controls

The video window must be focused first, then:

| Key     | Action                              |
| ------- | ----------------------------------- |
| `[` `]` | strength down / up                  |
| `;` `'` | feedback down / up                  |
| `r`     | cycle resolution (256, 384, 512)    |
| `v`     | toggle side-by-side view            |
| `q`     | quit                                |

## Key parameters (top of `realtime_morph.py`)

- `STRENGTH` (`0.6`): how much of the real face survives. `0.0` keeps it, `1.0`
  ignores it, and `0.5` to `0.65` is the sweet spot.
- `FEEDBACK` (`0.05`): blends the previous frame into the next one. Values of `0.2`
  to `0.4` produce a smoother, continuous morph.
- `SIZE` (`384`): lower resolution yields more fps. This can also be changed live
  with `r`.
- `DTYPE` (`torch.float16`): if the output is all black, switch this to
  `torch.float32`.

## How it works

The pipeline uses image-to-image (img2img) diffusion, not text-to-image. Rather
than denoising from pure noise, it encodes the live frame into latent space, adds a
controlled amount of noise, and denoises back. The original frame survives as
low-frequency structure, so the demon texture is synthesized on top of the
subject's real silhouette, pose, and motion.

- **Strength and steps.** `STRENGTH` is the fraction of the diffusion trajectory
  traversed: low values keep the real face, high values approach text-to-image. The
  scheduler runs `int(num_inference_steps * strength)` effective steps, which can
  round to zero. `steps_for(strength)` picks the smallest step count that still
  yields one effective step, keeping cost minimal while `STRENGTH` varies freely.
- **SD-Turbo, no guidance.** SD-Turbo is adversarially distilled to one step, and
  trained without classifier-free guidance, so `guidance_scale=0.0`. That drops the
  unconditional pass and any need for negative-prompt embeddings.
- **VAE bottleneck.** On MPS the per-frame VAE encode/decode dominates, not the
  denoise step. Swapping in TAESD (`madebyollin/taesd`), a tiny distilled
  autoencoder, is the largest real-time gain. SD-Turbo is SD 2.1 based, so `taesd`
  is correct and `taesdxl` is not.
- **Temporal stability.** Re-seeding to a fixed `SEED` before each inference holds
  the noise pattern constant and reduces flicker. The generator runs on CPU because
  MPS RNG does not reproduce seeds reliably. `FEEDBACK` blends part of the previous
  output into the next init for a smoother, continuous morph.
- **Per-frame trims.** The prompt is encoded once at startup, the diffusers
  progress bar is disabled, and fp16 halves memory bandwidth (with fp32 as the
  all-black fallback).

## Troubleshooting

- Camera will not open: grant camera access to the terminal or IDE, then run again.
- First frame takes a long time: Metal is compiling kernels during the warmup.
- Output is all black: set `DTYPE = torch.float32`.
- `q` does nothing: ensure the video window is focused.
