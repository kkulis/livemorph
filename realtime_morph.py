#!/usr/bin/env python3
"""Real-time webcam -> AI 'demon morph' POC for Apple Silicon (M3 Pro).

Phase 3: webcam -> SD-Turbo img2img -> side-by-side display, with an fps meter
and LIVE keyboard controls for strength / feedback / resolution.

Keys (focus the video window first):
  [ / ]   strength down / up
  ; / '   feedback down / up
  r       cycle resolution (256 -> 384 -> 512)
  q       quit
"""

import math
import time

import cv2
import numpy as np
import torch
from PIL import Image
from diffusers.pipelines.auto_pipeline import AutoPipelineForImage2Image
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny

# ------------------------------- config -------------------------------------
PROMPT = (
    "a terrifying demon, monstrous face, cracked charred skin, "
    "glowing eyes, horns, dark fantasy horror, "
    "cinematic lighting, highly detailed"
)
SIZE = 384  # starting resolution; cycle live with 'r' (256/384/512)
STRENGTH = 0.6  # 0.0 = keep real face, 1.0 = ignore it (0.5-0.65 sweet spot)
SEED = 1234  # fixed seed each frame -> steadier output (less flicker)
FEEDBACK = 0.05  # 0.0 = off; blends previous output into next init (smoother morph)
DEVICE = "mps"
DTYPE = torch.float16  # if output is all black, switch to torch.float32
CAMERA_INDEX = 0

SIZES = [256, 384, 512]  # resolutions the 'r' key cycles through
# ----------------------------------------------------------------------------


def steps_for(strength):
    """Smallest num_inference_steps that yields >= 1 effective img2img step.

    SD-Turbo runs int(steps * strength) actual steps; below 1 the pipeline errors.
    Returning ceil(1/strength) keeps it at exactly 1 step (fastest) for any
    strength, so STRENGTH can range freely without a fixed STEPS constant.
    """
    return max(1, math.ceil(1.0 / max(strength, 1e-3)))


def load_pipeline():
    pipe = AutoPipelineForImage2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=DTYPE,
        safety_checker=None,  # skip the per-frame NSFW CLIP pass (big speedup)
        requires_safety_checker=False,
    ).to(DEVICE)
    # Tiny VAE (TAESD) — the biggest real-time win on Mac. SD-Turbo is SD2.1-based,
    # so 'taesd' is correct here (NOT 'taesdxl').
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=DTYPE)
    # .to() is resolved through nn.Module.__getattr__ in the type stubs, so Pylance
    # mis-types this call; it is correct at runtime.
    pipe.vae = vae.to(DEVICE)  # type: ignore[arg-type]
    pipe.set_progress_bar_config(disable=True)
    return pipe


def frame_to_pil(frame, size):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size))
    return Image.fromarray(rgb)


def pil_to_frame(img):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main():
    print("Loading SD-Turbo (first run downloads the model)...")
    pipe = load_pipeline()
    # MPS RNG quirk: build the generator on CPU for reproducibility, re-seed each
    # frame for temporal stability.
    generator = torch.Generator(device="cpu")

    # Encode the (fixed) prompt ONCE instead of every frame. guidance_scale=0 means
    # no classifier-free guidance, so we don't need negative embeddings.
    prompt_embeds, _ = pipe.encode_prompt(
        prompt=PROMPT,
        device=DEVICE,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open the camera. Grant access in "
            "System Settings > Privacy & Security > Camera "
            "(to your terminal / IDE), then re-run."
        )

    # Live-tunable state (start from the config constants).
    strength = STRENGTH
    feedback = FEEDBACK
    size = SIZE
    show_both = False  # False = morph only; press 'v' for side-by-side

    def diffuse(init_img, strength):
        generator.manual_seed(SEED)
        return pipe(
            prompt_embeds=prompt_embeds,  # precomputed once; skips the text encoder
            image=init_img,
            num_inference_steps=steps_for(strength),
            strength=strength,
            guidance_scale=0.0,  # Turbo models use no classifier-free guidance
            generator=generator,
        ).images[0]

    ok, frame = cap.read()
    if ok:
        print("Warming up (compiling Metal kernels; this frame is slow)...")
        _ = diffuse(frame_to_pil(frame, size), strength)

    print("Running. Focus the window. Keys: [ ] strength  ; ' feedback  r res  q quit")
    prev_out = None
    t_prev = time.time()
    fps = 0.0

    win = "input (left) | AI morph (right)"
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        cam = frame_to_pil(frame, size)  # raw camera, shown on the left
        init = cam
        if feedback > 0.0 and prev_out is not None:
            # prev_out may be a different size if 'r' was just pressed; match it.
            if prev_out.size != cam.size:
                prev_out = prev_out.resize(cam.size)
            init = Image.blend(cam, prev_out, feedback)

        out = diffuse(init, strength)
        prev_out = out
        out_frame = pil_to_frame(out)

        now = time.time()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # HUD: fps + current knob values + keybindings.
        cv2.putText(
            out_frame,
            f"{fps:4.1f} fps  {size}px",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            out_frame,
            f"str {strength:.2f}  fb {feedback:.2f}",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            out_frame,
            "[ ] str   ; ' fb   r res   v view   q quit",
            (10, out_frame.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )

        view = np.hstack([pil_to_frame(cam), out_frame]) if show_both else out_frame
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("["):
            strength = max(0.10, round(strength - 0.05, 2))
        elif key == ord("]"):
            strength = min(1.00, round(strength + 0.05, 2))
        elif key == ord(";"):
            feedback = max(0.00, round(feedback - 0.05, 2))
        elif key == ord("'"):
            feedback = min(0.95, round(feedback + 0.05, 2))
        elif key == ord("r"):
            size = SIZES[(SIZES.index(size) + 1) % len(SIZES)] if size in SIZES else 384
        elif key == ord("v"):
            show_both = not show_both

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
