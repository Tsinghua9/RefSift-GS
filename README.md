<div align="center">
  <p>
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/static/wordmark-dark.svg">
      <img src="docs/static/wordmark.svg" width="264" alt="RefSift-GS">
    </picture><br>
    <strong>Reference Sifting in 3D Gaussian Splatting for Novel View Synthesis Under Challenging Illumination</strong><br>
    <strong>AAAI 2027</strong> · <a href="https://arxiv.org/pdf/2612.21736">PDF with technical appendix</a>
  </p>
  <p>Qinghua Zhang, Bing Li<sup>✉</sup>, Tong Jin, Haiguang Wang, Jingzheng Li, Sean Du, Wuqi Wang, Yunpeng Liu</p>
  <p>
    <a href="https://arxiv.org/abs/2612.21736"><img src="https://img.shields.io/badge/arXiv-2612.21736-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv 2612.21736"></a>
    <a href="https://tsinghua9.github.io/RefSift-GS/"><img src="https://img.shields.io/badge/Project_Page-2563EB?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Project Page"></a>
    <a href="https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data"><img src="https://img.shields.io/badge/RealRef--15-334155?style=for-the-badge&amp;logo=huggingface&amp;logoColor=white" alt="RealRef-15 Dataset"></a>
    <a href="https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RefSift-GS-demo.zip"><img src="https://img.shields.io/badge/Demo-334155?style=for-the-badge&amp;logo=pytorch&amp;logoColor=white" alt="Demo Checkpoint"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=for-the-badge&amp;logo=apache&amp;logoColor=white" alt="License Apache-2.0"></a>
  </p>
  <p><strong>RefSift-GS learns which pixels to trust in well-exposed reference images. It recovers scene details in difficult lighting while suppressing objects that appear only in a reference.</strong></p>
  <p>If you find our work useful, please consider giving this repository a star ⭐ and <a href="#citation">citing our paper</a>.</p>
  <p><a href="#quick-start">Quick start</a> · <a href="docs/data.md">Data and weights</a> · <a href="docs/reproduction.md">Reproduction</a> · <a href="#citation">Citation</a></p>
</div>

![Figure 1. Low light and overexposure hide details of the chairs. Dense supervision copies the cat from the reference into the reconstruction. RefGuard and PG-Trust reduce its influence.](assets/motivation.png)

**Figure 1.** The cat appears only in the reference. Dense supervision copies it into the novel view. RefSift-GS recovers the chairs and suppresses the cat. [Enlarge](assets/motivation.png)

## Results

**PSNR ↑ (dB) / SSIM ↑ / LPIPS ↓** from [Tables 1, 2 and 4](https://arxiv.org/pdf/2612.21736). Luminance-GS† uses the same training inputs as RefSift-GS and supervises every reference pixel.

| Benchmark | Setting | Luminance-GS† | RefSift-GS | Δ PSNR |
| --- | --- | ---: | ---: | ---: |
| LOM low-light | Mild, 5 scenes | 20.10 / 0.809 / 0.271 | **23.62 / 0.854 / 0.231** | **+3.52 dB** |
| LOM overexposure | Mild, 5 scenes | 19.62 / 0.809 / 0.274 | **23.10 / 0.858 / 0.234** | **+3.48 dB** |
| Mip-NeRF360-varying | Severe, 3 scenes | 18.71 / 0.708 / 0.274 | **21.57 / 0.747 / 0.237** | **+2.86 dB** |
| RealRef-15 | Real handheld, 15 captures | 17.32 / 0.841 / 0.304 | **21.65 / 0.874 / 0.245** | **+4.33 dB** |

The LOM rows use held-out PSNR for run and checkpoint selection. See [evaluation scope](docs/reproduction.md#evaluation-scope) for the selection protocol and fixed-step comparisons.

### LOM

![Low-light buu and overexposed shrub. Four columns compare the native Luminance-GS, the input-matched dense baseline, RefSift-GS and the clean ground truth. Yellow boxes mark the enlarged regions.](assets/lom_qualitative.png)

**Low-light buu** (top) and **overexposed shrub** (bottom). Each crop enlarges the yellow box above it. Luminance-GS uses its native supervision. GT is the clean test view. [Enlarge](assets/lom_qualitative.png)

### RealRef-15

![A yellow toy beside a snow-covered e-bicycle and a beige case on a mechanical keyboard appear in the reference and dense baseline. RefSift-GS suppresses both in the held-out view.](assets/teaser_realref15.png)

Look for the **yellow toy** and the **beige case**. The first two columns show training images from independent poses. The last three share a test camera. Raw means use RGB values on a 0–1 scale. [Enlarge](assets/teaser_realref15.png)

> [!TIP]
> **+4.33 dB on RealRef-15** · Table 4 reports 21.65 dB for RefSift-GS and 17.32 dB for Luminance-GS† across 15 captures and 210 test views, with equal weight per capture.

See the [reproduction guide](docs/reproduction.md) for evaluation protocols, checkpoint selection and the nine Table 3 ablations.

## How it works

![The two appearance branches share Gaussian geometry. RefGuard filters references in image space. PG-Trust accumulates evidence on Gaussians and projects it back to uncertain pixels.](assets/framework.png)

1. **[RefGuard](refsift/refguard.py)** compares the render and the reference at the reference camera. It combines RGB residuals with semantic agreement from frozen DINOv2 features. Paired runs also calibrate the mask for each reference.
2. **[PG-Trust](refsift/pg_trust.py)** learns a trust value for each Gaussian from confident pixels. Its projection reduces the weight of uncertain regions while keeping geometry detached from the trust loss.
3. **[Supervision](refsift/target.py)** weights the L1 loss and replaces unreliable parts of the SSIM target with a detached prediction. The handheld setup also uses the frozen anchors.

## Repository Structure

`train.py` trains, renders and evaluates scenes from LOM, Mip-NeRF360-varying and RealRef-15. The same trainer runs all nine Table 3 ablations.

```text
RefSift-GS/
├── train.py                   # Training, rendering and evaluation
├── refsift/
│   ├── __init__.py            # Package entry point
│   ├── refguard.py            # Pixel reliability and per-reference calibration
│   ├── pg_trust.py            # Learn and project per-Gaussian trust across views
│   ├── target.py              # Detached targets and frozen anchors for handheld data
│   ├── dino.py                # Frozen DINOv2 features and cosine similarity
│   ├── gaussians.py           # Initialize, optimize and densify Gaussians
│   ├── render.py              # Render captured and enhanced RGB with shared geometry
│   ├── tone.py                # Per-camera tone adjustment
│   ├── data.py                # Cameras, image loading and train/test splits
│   ├── controls.py            # Alternative trust updates for ablations
│   ├── checkpoint.py          # Validate and load fitted scenes, including the demo
│   ├── losses.py              # Histogram and spatial consistency losses
│   ├── normalize.py           # Normalize camera poses and point clouds
│   └── cuda/                  # Rasterization kernels and Python bindings
├── configs/
│   ├── lom_low.json           # LOM low light
│   ├── lom_over.json          # LOM overexposure
│   ├── mip360.json            # Mip-NeRF360-varying
│   ├── realref15.json         # Independent handheld trajectories
│   ├── ablations/             # Nine Table 3 configurations
│   ├── controls/              # Dense and residual-trimming comparisons
│   └── placements/            # Occluder positions by dataset and severity
├── scripts/                   # Check data, generate occlusions, score and summarize
├── patches/
│   └── lita_reference.patch   # Adapt the external LITA-GS baseline
├── docs/
│   ├── .nojekyll              # Serve the static site directly
│   ├── data.md                # Environment and data preparation
│   ├── reproduction.md        # Training schedules and evaluation protocols
│   ├── index.html             # GitHub Pages project site
│   └── static/                # Site images, styles and comparison sliders
├── assets/                    # README figures
├── README.md                  # Overview and quick start
├── .gitattributes             # Preserve upstream patch context
├── .gitignore                 # Exclude local datasets, weights and outputs
├── requirements.txt           # Dependencies after installing PyTorch
├── CITATION.cff               # Citation metadata
├── LICENSE                    # Apache-2.0 license for the code
├── NOTICE                     # Third-party attributions
└── licenses/                  # Bundled third-party licenses
```

Use [check_data.py](scripts/check_data.py) to validate a scene. Generate occluded references in [2D](scripts/prepare_2d_references.py) or [3D](scripts/prepare_3d_references.py), [evaluate pixel reliability](scripts/evaluate_reliability.py) and [summarize scene metrics](scripts/summarize.py).

## Quick Start

### Paper and downloads

Accepted at AAAI 2027. The [arXiv preprint](https://arxiv.org/abs/2612.21736) includes the [full paper and technical appendix](https://arxiv.org/pdf/2612.21736). Explore the [interactive comparisons](https://tsinghua9.github.io/RefSift-GS/) or start with the scene 09 demo below. The three archives are hosted on [Hugging Face](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data).

| Archive | Use |
| --- | --- |
| [`RefSift-GS-demo.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RefSift-GS-demo.zip) | [Render scene 09 without training](#render-the-snow-scene-without-training) |
| [`RealRef-15.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RealRef-15.zip) | [Train on 15 handheld captures](#train-on-realref-15) |
| [`LOM_Mip360_occluded_refs.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/LOM_Mip360_occluded_refs.zip) | [Add paired training references and masks](#train-with-occluded-references) |

### Install

Use Linux, Python 3.10, Git, curl, unzip, an NVIDIA GPU, a compatible CUDA toolkit with `nvcc`, a C++ compiler and GLM headers (Ubuntu package `libglm-dev`). The bundled rasterizer builds with Ninja on first use. Start from a clean environment and run commands from the repository root.

```bash
git clone https://github.com/Tsinghua9/RefSift-GS.git
cd RefSift-GS
conda create -n refsift-gs python=3.10 pip -y
conda activate refsift-gs
```

For CUDA 12.6, install the following PyTorch pair. Skip this step if you already have compatible CUDA builds of PyTorch and torchvision.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
```

Check the active build, then install the remaining dependencies. `requirements.txt` leaves the PyTorch and torchvision versions to your environment.

```bash
python -c "import torch, torchvision
print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m pip install -r requirements.txt
python train.py --help
```

The version check should end in `True` on the GPU machine. Training loads frozen DINOv2 features and AlexNet weights for LPIPS via PyTorch Hub. Scored evaluation uses AlexNet only. The `--render_only` mode needs just the scene and its fitted checkpoint. See [offline caches and compiler settings](docs/data.md#environment).

### Render the snow scene without training

The 33.8 MiB [demo archive](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RefSift-GS-demo.zip) contains the scene 09 cameras, observations, references, test views, fitted checkpoint and expected scores. No additional scene data is required. From the repository root, download the archive once and check it before extracting.

```bash
curl -fL --retry 3 -o RefSift-GS-demo.zip \
  https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RefSift-GS-demo.zip
echo '282ecd608b9ba45dd0ff151c849cfb4d07c4a8af20c3de72dbf3b35109b073d6  RefSift-GS-demo.zip' | sha256sum -c -
unzip -n RefSift-GS-demo.zip -d data
python scripts/check_data.py --config configs/realref15.json \
  --data_dir data/RefSift-GS-demo/scene_09/training
```

The CPU check should find 20 observations, 20 independent references and 14 test views. Render the test split and compute the scores on the GPU.

```bash
python train.py --config configs/realref15.json \
  --data_dir data/RefSift-GS-demo/scene_09/training \
  --evaluate data/RefSift-GS-demo/realref15_09.pt --output_dir outputs/demo09
```

Look for 14 enhanced images and 14 low-light images in `outputs/demo09/renders/`. The expected scene means in `outputs/demo09/metrics.json` are approximately **21.7831 dB PSNR, 0.89742 SSIM and 0.26786 LPIPS**. The full per-view reference is `data/RefSift-GS-demo/expected.json`. Append `--render_only` to skip scoring. Use a fresh output directory for each run.

### Train on the demo scene

This six-step smoke test starts from the point cloud in the same demo. Two warm-up updates precede four reference updates. The run tests the training path and saves a new checkpoint. For benchmark scores use the [full training schedule](#train-on-realref-15).

```bash
python train.py --config configs/realref15.json \
  --data_dir data/RefSift-GS-demo/scene_09/training \
  --output_dir outputs/smoke09 --steps 6 --warmup_steps 2 --trust_start 2
python train.py --config configs/realref15.json \
  --data_dir data/RefSift-GS-demo/scene_09/training \
  --evaluate outputs/smoke09/scene.pt --render_only --output_dir outputs/reload09
```

Check `outputs/smoke09/training.json` for `reference_calls` and `trust_updates`. The reloaded checkpoint should reproduce the short run's images.

### Try paired training on LOM

With [LOM](docs/data.md#paired-scenes) under `data/LOM_full`, this short run adds a procedural 3D sphere to the clean references and fits the scene for six updates. It exercises both phases of training. Expect an undertrained image.

```bash
python scripts/prepare_3d_references.py --data-root data/LOM_full --scenes buu \
  --object-type sphere --out-name sphere --seed 42
python train.py --config configs/lom_low.json --data_dir data/LOM_full/buu \
  --reference_dir sphere/high --output_dir outputs/try-buu \
  --steps 6 --warmup_steps 2 --trust_start 2
```

Each run needs a fresh output directory. Inspect `renders/*_enh.png` and `renders/*_low.png`, `metrics.json` for per-view scores and means, and `training.json` for the resolved settings and update counts. Reload the fitted Gaussians for evaluation.

If you add `--render_only` to `train.py`, skip the following `summarize.py` command because no `metrics.json` is generated.

```bash
python train.py --config configs/lom_low.json --data_dir data/LOM_full/buu \
  --evaluate outputs/try-buu/scene.pt --output_dir outputs/try-buu-eval
python scripts/summarize.py outputs/try-buu-eval/metrics.json
```

## Datasets

| Setting | Configuration | Training references |
| --- | --- | --- |
| LOM · low light | [lom_low](configs/lom_low.json) | Same camera, low-light observations |
| LOM · overexposure | [lom_over](configs/lom_over.json) | Same camera, overexposed observations |
| Mip-NeRF360-varying | [mip360](configs/mip360.json) | Same camera, varying exposure |
| RealRef-15 · handheld | [realref15](configs/realref15.json) | Independent camera trajectory |

Browse [RefSift-GS-Data on Hugging Face](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data) or download [RealRef-15](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RealRef-15.zip), the [scene 09 demo](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RefSift-GS-demo.zip) or the [occluded references](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/LOM_Mip360_occluded_refs.zip) directly. See [data preparation](docs/data.md) for scene layouts, occluder placement and training commands.

### Train with occluded references

1. Get LOM from [Aleth-NeRF](https://github.com/cuiziteng/Aleth-NeRF) or Mip-NeRF360-varying from [Luminance-GS](https://github.com/cuiziteng/Luminance-GS). Keep the [original scene layout](docs/data.md#paired-scenes) under `data/LOM_full/` or `data/NeRF_360/`.
2. Save [`LOM_Mip360_occluded_refs.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/LOM_Mip360_occluded_refs.zip) in the repository root. Extract once into a clean layout. The patch covers both datasets and all three occlusion levels.
3. Train on `buu` with low-light observations and Mild references.

```bash
mkdir -p data
unzip -n LOM_Mip360_occluded_refs.zip -d data/
python train.py --config configs/lom_low.json --data_dir data/LOM_full/buu \
  --reference_dir mild/high --output_dir outputs/buu-low
```

See the [checksum and reference paths](docs/data.md#precomputed-occluded-references) and the [paper's run and checkpoint selection protocol](docs/reproduction.md#evaluation-scope).

### Train on RealRef-15

Download [`RealRef-15.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RealRef-15.zip) to the repository root, [verify the archive](docs/data.md#downloads), then train the snow scene with the full schedule.

```bash
unzip -n RealRef-15.zip -d data
python train.py --config configs/realref15.json \
  --data_dir data/RealRef-15/scene_09/training --output_dir outputs/snow
```

A single run with seed 42 fits 20 low-light views for 2,000 steps. Before the first reference update, it freezes an exposure-aligned anchor for each of the 20 reference poses. Training continues for 8,000 steps with both signals. The 14 clean test views are reserved for evaluation.

## Citation

If you use RefSift-GS, please cite our AAAI 2027 paper. Bing Li is the corresponding author. Download the [conference BibTeX](docs/static/refsift-gs.bib) or the [2026 arXiv BibTeX](docs/static/refsift-gs-arxiv.bib).

```bibtex
@inproceedings{zhang2027refsiftgs,
  title = {{RefSift-GS}: Reference Sifting in {3D} Gaussian Splatting for Novel View Synthesis Under Challenging Illumination},
  author = {Zhang, Qinghua and Li, Bing and Jin, Tong and Wang, Haiguang and
            Li, Jingzheng and Du, Sean and Wang, Wuqi and Liu, Yunpeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027},
  eprint = {2612.21736},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.21736}
}
```

## Acknowledgments & License

We build on [Luminance-GS](https://github.com/cuiziteng/Luminance-GS), [gsplat](https://github.com/nerfstudio-project/gsplat) and [DINOv2](https://github.com/facebookresearch/dinov2). See the [Apache 2.0 code license](LICENSE) and [attributions](NOTICE). The paper, figures, datasets, model weights and third-party assets have separate terms.
