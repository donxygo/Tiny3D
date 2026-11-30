# Restore Tiny3D for continued research

## What is preserved

The [Ubuntu recovery release](https://github.com/donxygo/Tiny3D/releases/tag/ubuntu-recovery-v1) preserves these original files:

| Asset | Contents |
| --- | --- |
| `tiny3d-checkpoints.tar.gz` | All three numbered checkpoint folders, including model, optimizer, scheduler, epoch and saved validation losses |
| `tiny3d-results.tar.gz` | All five saved PLY outputs in their original result folders |
| `tiny3d-research-snapshot.tar.gz` | Original Python sources, exploratory notebooks with outputs, reports, preprocessing log, and local FaithC working tree; excludes datasets, checkpoints, results and generated caches |
| `SHA256SUMS` | SHA-256 digests for the three archives; also committed as `docs/release-SHA256SUMS` |

The repository itself includes the recovered Python sources, cleaned notebooks, reports, dependency records, one PLY example and a preview image. The original research snapshot is restored into `work/original-ubuntu/` so its historical files do not overwrite the public working code. FaithC's license and notices are preserved in that snapshot.

**Data recovery is by official download and preprocessing, not a bit-for-bit dataset backup.** The owner selected this option. Stochastic samples and any resulting training trajectory can differ. Historical per-run configuration snapshots, data order and RNG state are not available, so bit-identical continuation is not promised. The numbered checkpoint folders do not prove a matching result folder or a quality ranking.

## 1. Recover code and artifacts

Use Ubuntu 22.04 / WSL2 with Python 3.10 on x86-64 Linux. Clone the repository into the Linux filesystem for practical preprocessing performance:

```bash
git clone https://github.com/donxygo/Tiny3D.git
cd Tiny3D
python3 scripts/restore_artifacts.py
```

Allow about 660 MB for downloads and about 900 MB for extracted artifacts, in addition to Git and the environment. The script uses only Python's standard library, verifies every archive against committed hashes, and refuses to overwrite modified research files. It does not start training. To use manually downloaded release assets:

```bash
python3 scripts/restore_artifacts.py --assets-dir /path/to/release-assets
```

The default entry point can then find `checkpoints/checkpoints_S1_1/best_model.pth`. Original uncleaned notebooks and the preprocessing log are in `work/original-ubuntu/`.

## 2. Rebuild the environment

`environment-ubuntu.txt` is the observed `pip freeze` record; `environment-system.txt` records the Linux system packages. These include unrelated system packages and historical local paths, so **do not install the freeze file blindly**. In particular, its old local Torch wheel path no longer resolves. These are recovery records, not a tested portable lockfile.

Create an isolated environment, then install the matching CUDA PyTorch build:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==2.2.6 trimesh==4.12.2 open3d==0.19.0 scipy einops ninja
python -m pip install torch_scatter==2.1.2+pt25cu124 -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
python -m pip install --no-build-isolation 'atom3d @ git+https://github.com/Luo-Yihao/Atom3d.git@99689d01a46bb949d6fe837dbf8e93064f43b71b'
python -m pip install -e work/original-ubuntu/third_party/FaithC
python -m pip install jupyter matplotlib
```

Atom3d is a compiled geometry dependency: consult its [installation instructions](https://github.com/Luo-Yihao/Atom3d) for the required CUDA Toolkit/compiler if a compatible binary is unavailable. The recovered FaithC tree corresponds to upstream revision `156f1047d60e95d1fdb2715731e260186ecaac07`, with some unused files deleted locally; the snapshot retains the actual remaining tree. The Windows NVIDIA driver provides WSL GPU access. These commands document a reconstruction recipe; a completely fresh environment installation has not been performed for this archive.

Run the recovery check after installing dependencies:

```bash
python scripts/check_recovery.py
```

It checks every archived checkpoint/result hash, strictly loads each checkpoint into the recovered architecture, and runs a small CPU forward pass for each. It does not evaluate mesh quality or train.

## 3. Rebuild ModelNet40 data

Download the original **OFF-format ModelNet40** from the [official Princeton page](https://modelnet.cs.princeton.edu/download.html). Do not substitute normal-resampled point-cloud variants. Unzip it so the layout is:

```text
datasets/ModelNet40/<category>/train/*.off
datasets/ModelNet40/<category>/test/*.off
```

From the repository root, with the geometry dependencies and GPU available:

```bash
python scripts/build_dataset.py
```

The original script invokes both `build_dataset()` and `build_flux_3()`. It generates `pu.npy`, `ps.npy`, `pv.npy`, `fct.npz` and `flux_3.npz` under `datasets/ModelNet40_processed/`. It samples 8,192 uniform and 8,192 salient points, downsamples each branch to 256 queries, and constructs level-9 (512-resolution) FCT targets. Sampling is stochastic. Read `scripts/build_dataset.log` for skipped or failed assets; the script catches per-asset errors, so a successful process exit alone does not prove completeness. Historical logs are preserved separately in the snapshot.

The historical raw dataset contains 12,311 assets; 12,004 processed asset folders were present. The preserved preprocessing category list excludes `cone` and `person`. This is an original implementation choice, not a claim that all 40 categories were trained. Model identities and existing processed filenames are recorded in `dataset-index.json` without distributing their contents. After rebuilding, check historical file coverage with:

```bash
python scripts/check_recovery.py --check-data
```

This checks file presence, not equality of random samples or numerical target quality. Reserve roughly 80 GiB for raw and processed data based on the recovered installation, plus room for environment and temporary files. One real airplane asset passed the recovered preprocessing pipeline in the existing Ubuntu environment: uniform/salient/query sample shapes were `(8192, 3)`, `(8192, 3)`, `(512, 3)`, FCT produced 192,032 active cells and the three-axis flux target had shape `(192032, 3)`. No rebuilt dataset files were retained. Preprocessing has not been rerun in full for this publication.

## 4. Select weights and continue research

| Checkpoint folder | Saved epoch | Saved total validation loss |
| --- | ---: | ---: |
| `checkpoints_S1_1` | 80 | 1.419159 |
| `checkpoints_S1_2` | 50 | 1.881211 |
| `checkpoints_S1_3` | 5 | 1.436412 |

These values are metadata read directly from the checkpoint files, not a new evaluation. Loss weights and historical sessions may differ; do not use this table as a controlled cross-run ranking. The last numbered run is `_3`; the preserved default training entry point deliberately reads `_1` with `load_weights_only=True`.

For a new session initialized from a chosen checkpoint:

```bash
cd src
python -c "from train import train_S1; train_S1(resume_from='../checkpoints/checkpoints_S1_3/best_model.pth', load_weights_only=True)"
```

To restore model, optimizer, scheduler and saved epoch instead:

```bash
python -c "from train import train_S1; train_S1(resume_from='../checkpoints/checkpoints_S1_3/best_model.pth', load_weights_only=False)"
```

The original function writes new files under `checkpoints/checkpoints_S1/`, leaving the archived numbered folders intact. It does not restore RNG state; its `best_val_loss` initialization reads the output folder if present, rather than the selected resume checkpoint. Current hyperparameters remain those in `src/config.py`, not recovered per-run settings. Resuming optimization is possible, but is not exact historical trajectory restoration. Review these details before comparing new experiments with old ones.

For a fresh run, call `train_S1()` explicitly. No training is started by cloning, downloading artifacts or running the recovery check. Existing `src/test.py` and notebooks remain exploratory, rather than a maintained quantitative evaluation suite.

## Recovery boundary

Preserved exactly: archived weights, saved results and working research files. Rebuilt from external sources: Python environment and ModelNet40 preprocessing. A clean clone was restored by downloading the published GitHub assets; all original weight/result hashes matched, and all three models passed strict loading and a small CPU forward using the recovered FaithC source tree in the existing Ubuntu Python environment. This did not rely on the original Tiny3D Python sources. Verified separately: file checksums, architecture compatibility and a small CPU forward. Not verified: a fresh dependency installation, complete preprocessing or renewed GPU training. Keep an independent backup if exact old dataset samples or the old operating system are required.
