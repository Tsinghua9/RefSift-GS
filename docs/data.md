# Data and environment

Run all commands from the repository root. Use a new output name for every data variant and a new output directory for every fit or evaluation.

## Environment

The local checks used Python 3.10 on Linux, an RTX 3090, PyTorch 2.8.0+cu126, torchvision 0.23.0+cu126, CUDA toolkit 12.1, GLM, Ninja and xFormers 0.0.32.post2. Prefer a toolkit matching your PyTorch build. Point `CUDA_HOME` to it if necessary. Place GLM in your system include path or the active environment's `include/`. The bundled rasterizer compiles on first use. Set `MAX_JOBS=2` to reduce memory use while building.

Use the versions in [requirements.txt](../requirements.txt). The [pinned pycolmap reader](https://github.com/rmbrualla/pycolmap/tree/cc7ea4b7301720ac29287dbe450952511b32125e) provides `SceneManager`. A package with the same name on PyPI has a different API. The optional xFormers acceleration can affect floating point results.

For offline use, set `DINO_REPO_DIR` to an official [DINOv2](https://github.com/facebookresearch/dinov2) checkout with `hubconf.py`. Cache `dinov2_vits14_reg4_pretrain.pth` and `alexnet-owt-7be5be79.pth` in the PyTorch Hub checkpoints folder (`$TORCH_HOME/hub/checkpoints` when configured). Use a trusted checkout and weights. Evaluation needs AlexNet for LPIPS. Rendering with `--render_only` uses only the fitted checkpoint and scene data. Record your versions when comparing runs.

## Downloads

All three archives are available on [Hugging Face](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data). Download the ZIP you need to the repository root.

| File | Contents |
| --- | --- |
| [`LOM_Mip360_occluded_refs.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/LOM_Mip360_occluded_refs.zip) | [Training references and masks](#precomputed-occluded-references) for the two paired datasets |
| [`RealRef-15.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RealRef-15.zip) | [15 handheld captures](#independent-handheld-cameras) |
| [`RefSift-GS-demo.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RefSift-GS-demo.zip) | [Scene 09 and its checkpoint](../README.md#render-the-snow-scene-without-training) |

To verify a download, run the corresponding line in Bash before extracting. The SHA-256 hashes refer to the ZIP files as distributed.

```bash
echo '282ecd608b9ba45dd0ff151c849cfb4d07c4a8af20c3de72dbf3b35109b073d6  RefSift-GS-demo.zip' | sha256sum -c -
echo '18391c2345c8209e743fd9405a3744637ae21f81445f96981b349ccf8f455343  RealRef-15.zip' | sha256sum -c -
echo 'ac1190c1f18efad19aed87c6d3e098347df81e91c557367acec020ae009f978f  LOM_Mip360_occluded_refs.zip' | sha256sum -c -
```

## Paired scenes

Get LOM from [Aleth-NeRF](https://github.com/cuiziteng/Aleth-NeRF) and the varying-exposure Mip-NeRF360 data from [Luminance-GS](https://github.com/cuiziteng/Luminance-GS). Use their preprocessed COLMAP cameras, image pyramids and split files. Keep the original RGB files in place.

```text
data/
  LOM_full/buu/
    colmap_sparse/0/{cameras.bin,images.bin,points3D.bin}
    transforms_train.json
    transforms_test.json
    low/  over_exp/  high/
  NeRF_360/bicycle/
    sparse/0/{cameras.bin,images.bin,points3D.bin}
    images_8_variance/  images_8/
```

LOM uses `transforms_train.json` (paths under `low/`) for both exposure settings, and `transforms_test.json` (under `high/`) for evaluation. Mip-NeRF360 sorts the registered filenames and holds out zero-based indices 0, 8, 16 and so on. Use the factor-8 pyramid for both observations and targets. A reference is matched to a training camera by its relative filename stem. The trainer applies camera undistortion to both images. `--reference_dir` is relative to the scene unless absolute.

### Precomputed occluded references

Start with the [original scenes](#paired-scenes) for the benchmark you want to run. Download [`LOM_Mip360_occluded_refs.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/LOM_Mip360_occluded_refs.zip) and check its SHA256 before extraction.

```bash
echo 'ac1190c1f18efad19aed87c6d3e098347df81e91c557367acec020ae009f978f  LOM_Mip360_occluded_refs.zip' | sha256sum -c -
```

Extract from the repository root. Use a fresh layout if a scene already has `mild/`, `moderate/` or `severe/` directories. The `-n` flag skips existing files, so reusing a custom variant could mix two sets of references.

```bash
mkdir -p data
unzip -n LOM_Mip360_occluded_refs.zip -d data/
```

The ZIP adds the following folders under each scene. It includes all three levels for each dataset. The two LOM exposure settings share the same references.

| Experiment | Example scene | `--reference_dir` | Masks within the scene |
| --- | --- | --- | --- |
| LOM low light and overexposure · Table 1 | `data/LOM_full/buu` | `mild/high` | `mild/mask` |
| LOM ablations · Table 3 | `data/LOM_full/buu` | `moderate/high` | `moderate/mask` |
| Mip-NeRF360-varying · Table 2 and Appendix C | `data/NeRF_360/bicycle` | `severe/images_8` | `severe/mask` |

The 4,740 pairs cover 5 LOM scenes and 7 Mip-NeRF360-varying scenes. Each training JPEG has a matching grayscale PNG alpha mask. In `room` and `stump`, 139 masks are empty across the three levels because the occluder is outside the visible image. Keep these views for a complete training split. The patch excludes observations, held-out views, camera files and point clouds.

Go straight to [Verify and train](#verify-and-train). The patch already contains the rendered foreground. The construction steps below are for custom variants.

### Construct the references

For a geometry-only trial, use the sphere command in the [quick start](../README.md#try-paired-training-on-lom). For anchored image occluders, provide a foreground with an alpha channel at `data/foreground.png`. The six [placement files](../configs/placements) specify the original world-space center and radius of the card per scene, texture opacity 0.96, seed 42 and the folder layout. They assume the original COLMAP coordinate system. Without a placement file, the script searches for an anchor using the seed and a deterministic scene hash.

```bash
python scripts/prepare_3d_references.py --data-root data/LOM_full \
  --scenes buu chair sofa bike shrub --placement configs/placements/lom_mild.json \
  --asset-image data/foreground.png --out-name mild
python scripts/prepare_3d_references.py --data-root data/NeRF_360 \
  --scenes bicycle bonsai counter garden kitchen room stump \
  --placement configs/placements/mip360_severe.json \
  --asset-image data/foreground.png --out-name severe
```

Mild, Moderate and Severe are nominal 25%, 35% and 45% settings. The placement search uses base ratios 0.15, 0.21 and 0.27, then scales the radius. Actual foreground area varies with pose and the texture's alpha channel. The original cat texture is embedded in the precomputed views. Using a different foreground changes the masks and scores even with identical placement. Inspect the generator's `meta.json`, `preview/`, `mask/` and `depth/`. Only the image subfolder is needed for training. For optional mesh generation, install `python -m pip install "trimesh>=4,<5"` in the same environment.

### View-specific occlusion

For the suitcase, take COCO 2017 validation image 34139, apply instance annotation 1182858 as alpha and crop the RGBA image to the rectangle `(18, 93, 436, 395)` in left, top, right, bottom order. Check the source image terms. The script selects approximately half of each scene's reference files before the training split is applied. With seed 42, it draws a different location and scale per affected view. Use `--target-ratio 0.10` for the second coverage setting.

```bash
python scripts/prepare_transient_references.py --data-root data/LOM_full \
  --scenes buu chair sofa bike shrub --object data/suitcase.png \
  --object-name suitcase --out-name suitcase30 --target-ratio 0.30 \
  --contaminated-view-fraction 0.50 --seed 42
```

For an independent 2D overlay on every reference, use the following utility. The ratio here controls bounding box size. It differs from the alpha-area target above.

```bash
python scripts/prepare_2d_references.py --data-root data/LOM_full \
  --scenes buu --occluder-path data/foreground.png --out-name overlay \
  --bbox-ratio 0.25 --seed 42
```

### Verify and train

The CPU checker loads the full split, validating image dimensions, camera matrices, reference matching, disjoint images and the point cloud. It can take multiple scene directories after `--data_dir`.

```bash
python scripts/check_data.py --config configs/lom_low.json \
  --data_dir data/LOM_full/buu --reference_dir mild/high
python train.py --config configs/lom_low.json --data_dir data/LOM_full/buu \
  --reference_dir mild/high --output_dir outputs/buu-low
python train.py --config configs/lom_over.json --data_dir data/LOM_full/buu \
  --reference_dir mild/high --output_dir outputs/buu-over
python train.py --config configs/mip360.json --data_dir data/NeRF_360/bicycle \
  --reference_dir severe/images_8 --output_dir outputs/bicycle
```

LOM fits for 10,000 updates with a 1,000-step warm-up and saves additional snapshots at 5,000 and 7,000 updates. The Mip-NeRF360 configuration uses 7,000 updates, reference losses after 1,000 and Gaussian trust after 2,000. `--seed` defaults to 42. Supply `high` or `images_8` for a clean-reference control. The loader only attaches reference pixels to training cameras. Clean held-out images supply evaluation targets. The standard training loop never reads contamination masks.

## Independent handheld cameras

Download [`RealRef-15.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RealRef-15.zip) for all 15 captures. To render scene 09 without training, use the standalone [demo checkpoint and scene](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RefSift-GS-demo.zip) with the [demo instructions](../README.md#render-the-snow-scene-without-training).

```text
data/RealRef-15/
  scenes.csv
  SHA256SUMS
  scene_09/training/
    manifest.json
    initial_points.npz
    images/low/         (20)
    images/reference/   (20)
    images/test/        (14)
```

```bash
unzip RealRef-15.zip -d data
(cd data/RealRef-15 && sha256sum -c SHA256SUMS)
python scripts/check_data.py --config configs/realref15.json \
  --data_dir data/RealRef-15/scene_*/training
python train.py --config configs/realref15.json \
  --data_dir data/RealRef-15/scene_09/training --output_dir outputs/scene_09
```

Each `frames` entry has `name`, `image_path`, `role`, `width`, `height`, a 3×3 `K` and a 4×4 `camtoworld` matrix (OpenCV axes). Use each frame's own camera. Frame numbers restart independently in each trajectory. The initial point cloud contains training-derived `xyz` coordinates and uint8 `rgb` from low-light views. The low cameras define the normalization transform, followed by point-cloud axis alignment. Captures 01 and 02 were used for protocol development.

At step 2,000, a robust RGB affine transform aligns each anchor to its reference. The frozen reliability `r` sets the fallback fraction `1 − smoothstep(0.4, 0.6, r)`, with anchor weight 0.4. The online global gate is off. Low-light updates continue throughout the reference phase. Report the fixed 10,000-update endpoint for every scene.

## Metrics

`--evaluate` reads a fitted scene for rendering or scoring. It does not resume optimization. The enhanced RGB output is clamped to [0,1] before computing float PSNR, SSIM and LPIPS (AlexNet). Saved PNGs are quantized for viewing. Evaluate the original tensors to avoid quantization error.

**Single scene.** Summarize the scene 09 run above. Expect 1 scene and 14 views.

```bash
python scripts/summarize.py outputs/scene_09/metrics.json
```

**Full RealRef-15 benchmark.** Run the 15-scene training loop in `docs/reproduction.md`, then average the scene means with equal weight. Check that the summary reports **15 scenes and 210 views**.

```bash
python scripts/summarize.py outputs/real/scene_*/metrics.json
```
