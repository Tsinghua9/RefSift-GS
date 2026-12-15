# Reproducing RefSift-GS

Table and appendix numbers refer to the [arXiv preprint](https://arxiv.org/abs/2612.21736) and its [16-page PDF](https://arxiv.org/pdf/2612.21736). Read [data preparation](data.md) first. Run commands from the repository root in Bash. Use a new output directory per run. The only training inputs in the main recipes are observations, registered references, cameras and initial points. Held-out RGB is read for scoring. A separate diagnostic accepts oracle masks.

## Downloads

Download the archive for your experiment from [RefSift-GS-Data on Hugging Face](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data) and save it in the repository root.

- **Tables 1–3** · [`LOM_Mip360_occluded_refs.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/LOM_Mip360_occluded_refs.zip) adds paired references and masks to the [original LOM and Mip-NeRF360-varying scenes](data.md#paired-scenes). Follow the [patch instructions](data.md#precomputed-occluded-references).
- **Table 4** · [`RealRef-15.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RealRef-15.zip) contains all 15 handheld captures. Follow the [handheld setup](data.md#independent-handheld-cameras).
- **Scene 09 demo** · [`RefSift-GS-demo.zip`](https://huggingface.co/datasets/Qinghua9/RefSift-GS-Data/resolve/main/RefSift-GS-demo.zip) includes the scene and checkpoint for [rendering without training](../README.md#render-the-snow-scene-without-training).

## Evaluation scope

RefSift-GS requires registered cameras and an initial point cloud. A large exposure gap can cause the filter to discard useful reference pixels. Gains vary by scene. The LOM headline scores use held-out PSNR to select runs and checkpoints per scene. A single run at seed 42 follows a different protocol. The sections below distinguish the selected scores from fixed endpoints.

## What has been checked

| Evidence | Scope |
| --- | --- |
| Fresh execution | All four main configurations, the nine Table 3 variants and the additional controls ran for short GPU checks. Checkpoint reload preserved the renders and metrics. A 1,006-step LOM run exercised density changes and the default transition at step 1,000. |
| Evaluation of fitted scenes | The released renderer was tested with archived weights on 15 RealRef-15 captures, 14 views each, for RefSift-GS and Luminance-GS†. The two PSNR means were 21.64729 and 17.31766 dB. |
| Scene 09 demo | The original and portable weights produced identical renders. All 42 view-level metrics matched the archived values in the tested environment. |
| Recomputed aggregates | The selected LOM means, fixed endpoints and all nine Table 3 rows were checked against archived per-scene statistics. |
| Remaining limits | Full training runs were not repeated. Historical datasets, checkpoints, external packages and all foreground textures are not bundled with the code. Some experiments below have protocol descriptions only. |

Exact numbers depend on the image decoder, random draws, compiler and GPU kernels. The archived protocols use the original processed foreground. Substituting artwork tests the method under a different corruption.

## LOM · Table 1 and Appendices A, B and H.1

Extract the [precomputed Mild references](data.md#precomputed-occluded-references). Use the same held-out views for selection and reporting, as specified in the paper. For low light, the original comparison selected each scene separately across four independent full runs and the 5k, 7k and 10k snapshots. This procedure can favor higher scores. A prospectively fixed run is useful when comparing new methods.

| Scene | Low seed | Low snapshot | Overexposure seed | Overexposure snapshot |
| --- | ---: | ---: | ---: | ---: |
| buu | 42 | 5k | 42 | 5k |
| chair | 45 | 5k | 42 | 5k |
| sofa | 43 | 10k | 42 | 5k |
| bike | 47 | 7k | 42 | 5k |
| shrub | 45 | 5k | 42 | 5k |

Fit each scene for the entire 10k schedule. Reducing `--steps` to 5,000 changes the learning-rate schedule. To replay the selected settings for one scene, use the following example. Use the table for the other seeds. To compare multiple runs of that scene, pass their directories together to `--runs`.

```bash
python train.py --config configs/lom_low.json --data_dir data/LOM_full/sofa \
  --reference_dir mild/high --seed 43 --output_dir outputs/low/sofa-43
python scripts/score_checkpoints.py --data_dir data/LOM_full/sofa \
  --runs outputs/low/sofa-43 --output_dir outputs/scores/sofa
```

`selection.json` lists all candidates. `selected.json` stores the winning view scores, and `same_run_final.json` stores the endpoint of the very same fit. Select by PSNR and carry its SSIM and LPIPS together. To compare the two aggregates after all five scenes have been scored, run

```bash
python scripts/summarize.py outputs/scores/*/selected.json
python scripts/summarize.py outputs/scores/*/same_run_final.json
```

Table 1 reports 23.62 dB for low light and 23.10 dB for overexposure. Appendix H.1 returns to those runs at 10k, yielding 22.52 and 21.27 dB. The low-light endpoint still uses mixed seeds. The 80% residual trimming controls use the three `*_trim.json` configurations in [controls](../configs/controls) and fixed final checkpoints.

## Mip-NeRF360-varying · Table 2 and Appendix C

Use the Severe recipe in [data.md](data.md#verify-and-train), seed 42, factor 8 and a fixed 7k endpoint. For Table 2 aggregate `bicycle`, `garden` and `counter`. For Table C.2 add `bonsai`, `kitchen`, `room` and `stump`. Both matched methods use identical references. Use `configs/controls/mip360_dense.json` for Luminance-GS†. Compare one final `metrics.json` per scene. Native 3DGS, NeRF-W, Aleth-NeRF and GS-W in Table 2 use the values from Table 3 of Cui et al., [Luminance-GS](https://github.com/cuiziteng/Luminance-GS). These four rows have no local retraining recipe here.

## Components · Table 3 and Appendix E.3

All nine configurations share [train.py](../train.py). The two stages share the Full RefGuard row. Use low-light LOM, seed 42, Moderate input, 10k training and scene-wise held-out PSNR selection at 5k, 7k and 10k. The last column lists the original selected steps in thousands for buu, chair, sofa, bike and shrub, in that order.

| Configuration | What changes | Selected steps |
| --- | --- | --- |
| [dense](../configs/ablations/dense.json) | Uniform reference weight | 5, 5, 10, 7, 5 |
| [residual](../configs/ablations/residual.json) | Soft RGB residual only | 5, 10, 10, 5, 5 |
| [dino](../configs/ablations/dino.json) | DINOv2 similarity only | 5, 10, 10, 7, 5 |
| [residual_dino](../configs/ablations/residual_dino.json) | Product of cues without calibration | 7, 5, 10, 5, 5 |
| [refguard](../configs/ablations/refguard.json) | Calibrated product | 7, 5, 7, 5, 5 |
| [smooth2d](../configs/ablations/smooth2d.json) | 31×31 average pooling in the uncertainty band | 5, 5, 5, 7, 5 |
| [gaussian_ema](../configs/ablations/gaussian_ema.json) | Visibility-weighted EMA with beta 0.95, no auxiliary gradient update | 7, 5, 5, 5, 5 |
| [pg_unrestricted](../configs/ablations/pg_unrestricted.json) | Learn trust without the uncertainty restriction | 7, 5, 5, 5, 5 |
| [full](../configs/ablations/full.json) | Learn trust with the uncertainty restriction | 5, 5, 7, 7, 5 |

The [same patch](data.md#precomputed-occluded-references) supplies `moderate/high` for all five scenes. For a custom experiment, [generate a separate variant](data.md#construct-the-references) with `configs/placements/lom_moderate.json` and your own foreground.

```bash
for cfg in configs/ablations/*.json; do
  variant=$(basename "$cfg" .json)
  for scene in buu chair sofa bike shrub; do
    root="outputs/table3/$variant"
    python train.py --config "$cfg" --data_dir "data/LOM_full/$scene" \
      --reference_dir moderate/high --output_dir "$root/fits/$scene" || exit 1
    python scripts/score_checkpoints.py --data_dir "data/LOM_full/$scene" \
      --runs "$root/fits/$scene" --output_dir "$root/scores/$scene" || exit 1
  done
  python scripts/summarize.py "$root"/scores/*/selected.json
done
```

The full-method row comes from the original component study (22.60447 dB). A later checkpoint collection with the same nominal seed produces 21.33000 dB under the same selection rule. Those weights cannot stand in for the component-study runs. In the execution check, all nine variants produced distinct mask sequences. Only the two learned trust variants accumulated an auxiliary trust loss. The EMA control changed its logits directly.

## Handheld · Table 4 and Appendix J

Follow the [scene 09 demo](../README.md#render-the-snow-scene-without-training) to score one capture. For all scenes, extract RealRef-15 and run

```bash
for scene in data/RealRef-15/scene_*; do
  python train.py --config configs/realref15.json --data_dir "$scene/training" \
    --output_dir "outputs/real/$(basename "$scene")" || exit 1
done
python scripts/summarize.py outputs/real/scene_*/metrics.json
```

Report 15 scene means with equal weights, each based on the 14 test views at the fixed 10k endpoint. The seed is 42. Reference frame numbers carry no pairing information. The dense control uses [realref15_dense.json](../configs/controls/realref15_dense.json), begins direct supervision at 1k and uses no frozen anchors. Use a separate output tree for the control. Native models use only the low-light trajectory for photometric supervision. The LITA-GS handheld adaptations are not bundled.

The demo archive contains the cameras and images for scene 09, `realref15_09.pt` and `expected.json`. The loader accepts the verified original scene 09 checkpoint, renames its trust tensor and checks the release manifest. Unknown snapshots without configurations are rejected. The portable file stores detached tensors, a zero-based step of 9,999, the configuration and the manifest checksum. The external weights are specific to this capture.

## Contamination · Figure 4 and Appendix D

Use the three LOM placement files with both exposure settings. Compare [lom_low](../configs/lom_low.json) against [dense](../configs/ablations/dense.json), and [lom_over](../configs/lom_over.json) against [lom_over_dense](../configs/controls/lom_over_dense.json). Keep all scheduled evaluations to distinguish selected scores from the fixed endpoints. The complete historical candidate pool is unavailable for some severity levels.

For view-specific references, use the [suitcase generator](data.md#view-specific-occlusion). Choose `suitcase30/high` or `suitcase10/high` as the reference folder and fit the low-light pair. The 30% fixed 10k archives yield 27.20 and 28.83 dB. The 10% generator is available, but the original 10% suitcase runs have not been independently verified. A rectangular reference-patch experiment has a different corruption.

The observation-side stress test inserts a suitcase after undistortion in 11 of 22 training images. For its dense counterpart add `--dense`. Compare the fixed 10k endpoints to clean-observation runs with the same Mild references. All 11 generated images matched the archived overlays in the local test.

```bash
python scripts/diagnostics.py --data_dir data/LOM_full/buu \
  --output_dir outputs/buu-distractors observation \
  --reference_dir mild/high --object data/suitcase.png
```

## Reliability and oracle · Appendix E

Run offline ranking on the selected **Mild** training cameras. Supply an explicit source-mask directory. For a single scene and then for the mean across one file per scene, use

```bash
python scripts/evaluate_reliability.py --config configs/lom_low.json \
  --data_dir data/LOM_full/sofa --reference_dir mild/high \
  --mask_dir data/LOM_full/sofa/mild/mask --checkpoint outputs/low/sofa-43/scene.pt \
  --output outputs/reliability/sofa.json
python scripts/summarize.py --reliability outputs/reliability/*.json
```

A contaminated pixel is positive at mask alpha ≥ 0.5. Rank by one minus reliability. Use average precision for AUPRC and ROC area for AUROC. PG-applicable pixels have trust alpha above 0.02 and RefGuard scores strictly between 0.25 and 0.85. Single-class subsets have undefined AP and are skipped. Take view means within scenes, then equal scene means.

| AUPRC on 160 training views | Archived | Local re-evaluation |
| --- | ---: | ---: |
| RGB residual | 0.81061 | 0.81134 |
| DINOv2 | 0.78185 | 0.78142 |
| RefGuard | 0.88644 | 0.88696 |
| Final | 0.88719 | 0.88772 |
| RefGuard on PG-applicable pixels | 0.21577 | 0.21699 |
| Final on PG-applicable pixels | 0.22503 | 0.22557 |

The re-evaluation used the selected historical scene tensors and current software. The small numerical differences remain unresolved. The archived feature extractor used the ViT-S/14 register implementation in WildGaussians. This release loads the official DINOv2 backbone. A separate 1k/10k study used its own fitted states. Add `--save_steps 1000 5000 7000` to retain the early snapshot. Pixel recovery, training-time attenuation counts and the 400 frozen probes require additional logs or probe definitions. The historical 16-variant analysis averages 316 defined samples within variants and then across variants. Those study-specific tools are not included.

For E.4 use `--reference_dir high` for clean supervision. Only the separate oracle below uses known synthetic reliability (one minus alpha) during training. Score the fixed 10k endpoint. A short diagnostic run is available via `--smoke`.

```bash
python scripts/oracle.py --data_dir data/LOM_full/buu --reference_dir moderate/high \
  --mask_dir data/LOM_full/buu/moderate/mask --output_dir outputs/oracle-buu
```

For E.5 use the RefGuard and full configurations on all five Moderate scenes with seeds 42, 43 and 44. Compare the 10k scene means within each seed and compute the sample standard deviation across the three paired differences. The stability table has aggregate evidence only in the checked material. The selected checkpoints from Table 3 cannot verify it.

## Sensitivity and cost · Appendices F, G and I

- For F, use the five Moderate scenes, seed 42, fixed 10k and perturb one input at a time. The nominal ±10% values are `--quantile` 0.72 or 0.88, `--dino_threshold` 0.315 or 0.385, and `--trust_loss_weight` 0.0045 or 0.0055. These are commands for testing the described protocol. Full sensitivity results have not been re-established.
- For G, measure training time after the one-time kernel build, CUDA peak allocation and synchronized render throughput on the same hardware. The historical timing harness is unavailable. Command-line wall time includes loading and image saving.
- For I, the original sofa diagnostic applied a fixed perturbation only to the 20 reference poses. It used the earlier 1k start, calibrated mask and no anchors. Run the three levels separately with seed 42. Values of 0.5 and 1.0 denote degrees of rotation and the same percentage of low-camera trajectory radius in translation. This differs from the main handheld protocol.

```bash
for level in 0 0.5 1.0; do
  python scripts/diagnostics.py --data_dir data/RealRef-15/scene_01/training \
    --output_dir "outputs/pose-$level" pose --level "$level"
done
```

## Baselines · Appendices C and H.2

| Source | Adaptation and verification scope |
| --- | --- |
| [Luminance-GS](https://github.com/cuiziteng/Luminance-GS) with [gsplat](https://github.com/nerfstudio-project/gsplat) 1.0.0 lineage | The original Luminance-GS commit was not recorded in the local snapshot. Dense paired controls replace the enhanced target after 1k, retaining the half-weighted L1/SSIM term. The native setting uses the upstream training pipeline. |
| [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) | The matched LOM experiment used the single-appearance gsplat backend and the contaminated image target from the first step. [matched_3dgs.py](../scripts/matched_3dgs.py) implements this control using the bundled kernels. The same reference-only fit applies to both LOM exposure columns. The original external implementation is separate. |
| [LITA-GS](https://github.com/LowLevelAI/LITA-GS) at `cae54dc` | [Reference patch](../patches/lita_reference.patch) replaces the exposure-derived target with the camera-matched reference and preserves the native low-light branch and priors. The patch applies to the upstream training file and reproduces both archived LOM training scripts byte for byte. External training was not rerun. |
| [Aleth-NeRF](https://github.com/cuiziteng/Aleth-NeRF) at `d647c75` | Native LOM baseline. Follow the upstream training and evaluation procedure. The original runtime environment is not distributed. |
| [WildGaussians](https://github.com/jkulhanek/wild-gaussians) at `66fa22a` | H.2 concerns a single-scene mask adaptation and a separate five-scene color-correction control. The selected external comparison lacks independently verifiable raw outputs. A different fixed-10k pilot reversed the ranking. No stable superiority claim follows from that comparison. Neither H.2 adapter is distributed. |

The previous commit identifiers describe the checked source snapshots. To run the 3DGS control on an existing Mild setup, use

```bash
python scripts/matched_3dgs.py --data_dir data/LOM_full/buu \
  --reference_dir mild/high --output_dir outputs/matched-buu
```

For LITA-GS, use a clean checkout of the revision above and its own environment. Set `REFSIFT` to the absolute location of this repository and `LOM` to the absolute LOM scene root. Prepare their COLMAP, depth and structural priors first. From the LITA-GS checkout, run

```bash
git apply --check "$REFSIFT/patches/lita_reference.patch"
git apply "$REFSIFT/patches/lita_reference.patch"
python train_underexposed.py -s data/LOM_low_buu_colmap -m output/buu-matched \
  --configs arguments/LOM/buu_low.py --reference_dir "$LOM/buu/mild/high" \
  --seed 42 --override_iterations 10000 --test_iterations 5000 7000 10000 \
  --save_iterations 10000
```

The code license covers the released source according to the [attributions](../NOTICE). Obtain external repositories, weights, evaluation data and third-party foregrounds under their own terms.
