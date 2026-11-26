# SetVisionAI 🎬

**AI-powered sketch-to-render and film-set previsualization studio.**

SetVisionAI helps film and theatre creators turn rough set sketches into cinematic image previews and explore room layouts, camera shots, walkthroughs, design revisions, and early-stage production planning.

> **Project status:** Academic prototype. The main rendering workflow uses **pretrained Stable Diffusion 1.5 + ControlNet**. Outputs from image-to-3D, budget, and safety tools are approximations and are **not construction-ready measurements or certified assessments**.

## What it does

| Feature | Description |
| --- | --- |
| **Sketch → render** | Clean a hand sketch and guide photorealistic image generation with ControlNet. |
| **Director assistant** | Translate plain-language instructions into scene, lighting, mood and camera presets; optional LLM support. |
| **Edit region** | Regenerate a selected image region via inpainting. |
| **Photo-aware walkthrough** | Recognize sketch-like images, estimate depth and assemble an approximate navigable scene. |
| **Image → room** | Estimate a simplified, box-based layout from an existing image; not an exact reconstruction. |
| **3D planning** | Build meshes from structured JSON layouts, explore virtual camera angles, and export OBJ / GLB / Blender files. |
| **Budget and safety** | Run rule-based, preliminary estimates and clearance checks using placeholder prices. |
| **3D and video** | Produce previews, walkthroughs, orbit views and camera-motion effects. |
| **Review and learning** | Save version history and reviews; recommend settings using historical approval rates. |
| **Night / dusk grading** | Apply image-processing corrections to bright windows and room lighting after generation. |

## Technology stack

**Python**, **Gradio**, **PyTorch**, **Hugging Face Diffusers**, **Stable Diffusion 1.5**, **ControlNet**, **OpenCV**, **NumPy**, **Pillow**. Optional and feature-specific components include **Transformers**, **Depth Anything V2**, **CLIP**, **BLIP**, **SAM**, and **Swin2SR**.

The main renderer uses the pretrained Stable Diffusion 1.5 checkpoint and defaults to the Scribble ControlNet. Other supported ControlNet inputs include MLSD, Lineart, Canny, and Depth.

## Quick start: Google Colab (recommended for image generation)

1. Open [`colab_setd.ipynb`](colab_setd.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (when available).
3. The bundled notebook's setup cell expects an uploaded archive named like `setd_render*.zip`, which extracts to `/content/setd_render`. If running directly from this GitHub repository instead, replace that archive-extraction cell with:

   ```python
   !git clone https://github.com/YOUR_USERNAME/SetVisionAi.git /content/setd_render
   %cd /content/setd_render
   ```

   Replace `YOUR_USERNAME` with the repository owner. Do **not** run both extraction and clone in the same session.
4. Run the dependency installation cell; Colab already supplies a GPU-compatible PyTorch build.
5. Launch the app in the next cell:

   ```python
   !python app.py --share --preload
   ```

6. Open the temporary `gradio.live` URL printed in the Colab output.

**Notes:** Downloading pretrained models can require several gigabytes of disk/network transfer. The Colab runtime and public link are temporary. Stop the running app cell before attempting any optional GPU fine-tuning.

## Local setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

For NVIDIA GPUs, install an appropriate CUDA-enabled PyTorch build for your environment before installing the remaining requirements. Image generation is significantly more demanding than CPU planning.

A temporary public demo can be started with:

```bash
python app.py --share --preload
```

**Security:** The current rendering pipeline disables its default safety checker. Use appropriate access controls and filtering before any public/production deployment. Do not share private images or expose the unauthenticated collaboration server on the public internet.

## Run set-planning tools without a GPU

```bash
python scripts/plan_scene.py --layout examples/detective_office.json --out plan_out --suggest 4 --walkthrough
```

This produces planning information and, where supported by the local dependencies, 3D exports and preview files under `plan_out/`.

## Folder structure

```text
SetVisionAi/
├── app.py                 # Launches the Gradio app
├── colab_setd.ipynb       # Colab setup, launch, optional fine-tuning
├── requirements.txt
├── setd/                  # Core AI, UI, geometry and planning modules
│   ├── renderer.py        # Stable Diffusion + ControlNet
│   ├── sketch.py          # Sketch preprocessing
│   ├── ui.py              # Application tabs and event handlers
│   ├── photo_match.py     # Photo/sketch detection and image helpers
│   ├── room_from_image.py # Approximate room from a picture
│   ├── nightgrade.py      # Night and dusk post-processing
│   └── ...
├── examples/              # Bundled sketches and room layouts
├── scripts/               # CLI, data preparation and evaluation
├── tests/                 # Automated tests
└── deploy/                # Deployment configuration samples
```

## Tests

Run the included CPU-oriented test scripts:

```bash
python tests/test_core.py
python tests/test_features.py
python tests/test_director.py
python tests/test_walkable.py
python tests/test_nightgrade.py
python tests/test_ui.py
```

Test coverage does not establish that every GPU-dependent feature or public deployment configuration works in a new environment. Run the app and verify the workflows you intend to demonstrate.

## Optional fine-tuning and evaluation

The Colab notebook includes an **optional** ControlNet fine-tuning process that gathers room photographs and creates synthetic sketch/photo pairs. That workflow is **not needed** to run the pretrained renderer. Do not report fine-tuning metrics without a completed training and evaluation run.

The repository also contains evaluation scripts for image/edge alignment and other metrics. Results depend on the test dataset and should be recorded only when actually measured.

## Limitations

- Generated images may change details or positions despite structural conditioning.
- Single-image depth and 3D reconstruction estimate, rather than measure, hidden geometry and physical scale.
- Set safety findings are not regulatory compliance checks; budget prices are illustrative.
- Multi-view AI appearance can drift between viewpoints or frames.
- A temporary Gradio sharing link is not a production deployment.

## Credits

Academic film-set design prototype. Main generative model and supporting checkpoints are third-party pretrained models; consult their respective licenses before redistribution or commercial use.

**Licensing:** No open-source license has been selected for this repository. Add a license only after confirming the team agrees and you have checked the rights for included code, images, and model dependencies.
