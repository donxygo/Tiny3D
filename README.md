# Tiny3D

A minimal, educational 3D shape VAE inspired by nanoGPT. Tiny3D explores vector-set compression and a continuous-field extension of Faithful Contouring on ModelNet40.

**Status:** experimental VAE implementation. A latent diffusion model is not implemented. Reliable mesh reconstruction remains unresolved, particularly because axis-wise flux predictions can collapse toward zero. This is a learning project, not a production asset generator or a validated research contribution.

![Tiny3D architecture](docs/Tiny3D_Overview.png)

## Design

- Uniform and salient surface samples provide complementary input to a 3DShape2VecSet-style encoder.
- 256 queries from each sampling branch form 512 tokens; cross-attention and six self-attention blocks produce a 512 × 32 Gaussian latent set.
- A projected latent set and coordinate-query attention predict activity, anchors, normals, and three-axis flux classes.
- Experimental FCF queries bridge continuous neural predictions and discrete FCT mesh extraction.

![FCT to continuous fields](docs/FCT_to_FCF.png)

## Repository

```text
src/                     Encoder, decoder, VAE, losses, dataset, training
scripts/build_dataset.py Surface sampling and FCT/flux target construction
src/demo.ipynb           Original model exploration notebook (outputs cleared)
scripts/demo.ipynb       Original preprocessing notebook (outputs cleared)
docs/                    Architecture figures and original technical reports
requirements.txt         Direct Python dependencies (not a locked environment)
```

The Python sources in this release are copied from the Ubuntu Tiny3D training working directory. See `docs/source-manifest.json` for file hashes and the observed dependency versions. This records the recovered working tree, not a verified snapshot of the exact code and hyperparameters used for every historical checkpoint.

Large artifacts are distributed through the [Ubuntu recovery release](https://github.com/donxygo/Tiny3D/releases/tag/ubuntu-recovery-v1), rather than ordinary Git history. It contains all three original checkpoints (including optimizer and scheduler state), all five saved PLY outputs, and the original research working files including the local FaithC source tree. ModelNet40 data is downloaded separately and rebuilt; it is not mirrored in this repository. The original Chinese/English technical reports and Tiny3D PDF report are included in `docs/`; they describe the historical experiments and are not a fresh reproduction.

## Restore the research project

See **[the full recovery guide](docs/RESTORE.md)** for environment setup, data rebuilding, artifact verification, checkpoint selection, and continuing training.

```bash
git clone https://github.com/donxygo/Tiny3D.git
cd Tiny3D
python3 scripts/restore_artifacts.py
```

This restores `checkpoints/`, `results/`, and the original research snapshot under `work/original-ubuntu/`. Downloads are checked against SHA-256 hashes committed with the code. It does not install dependencies, download ModelNet40, or start training.

![Archived Tiny3D outputs](examples/archived-results.png)

These are point-sampled previews of the original ModelNet40 surfaces and the five saved voxel outputs, not newly generated reconstructions. Each object is independently centered and scaled for display; this is not a registered geometric comparison. The archived outputs preserve the project's limitations. [One original PLY example](examples/airplane_0632_voxel.ply) is included for direct inspection; the complete results are in the release. A checkpoint-to-output correspondence has not been established.

## Environment

The original experiments used an RTX 2060 in Ubuntu/WSL. GPU geometry preprocessing depends on CUDA-compatible PyTorch, Atom3d, and FaithContour. Install those dependencies using the upstream [FaithC installation instructions](https://github.com/Luo-Yihao/FaithC#installation); CUDA wheels and compatible versions depend on the machine.

Then install the remaining direct dependencies:

```bash
python -m pip install -r requirements.txt
```

This release has not been verified in a fresh training environment. `requirements.txt` is not a reproduction lockfile. The observed Ubuntu package versions are recorded in `docs/source-manifest.json`; they may have changed since the original training.

## Data preparation

Obtain ModelNet40 separately and respect its terms. Place the original OFF files under:

```text
datasets/ModelNet40/<category>/<train-or-test>/*.off
```

From the repository root, on Linux/WSL with the geometry dependencies installed:

```bash
python scripts/build_dataset.py
```

The script writes `datasets/ModelNet40_processed/<category>/<split>/<model>/` with `pu.npy`, `ps.npy`, `pv.npy`, `fct.npz`, and `flux_3.npz`. Sampling and grid settings are defined near the top of that script. It uses Unix signal-based timeouts and is not a native Windows preprocessing entry point.

## Training

The original Ubuntu entry point is preserved unchanged. Running `python src/train.py` loads `checkpoints/checkpoints_S1_1/best_model.pth` with `load_weights_only=True` and starts a new training session from those weights. Restore the weights using the recovery script below before using this entry point. If that checkpoint is absent, the original code falls back to starting from scratch.

For a fresh run, review `src/config.py` and explicitly invoke the existing function from the repository root:

```bash
cd src
python -c "from train import train_S1; train_S1()"
```

For programmatic resume, use `train_S1(resume_from=..., load_weights_only=...)`. New checkpoints are written under `checkpoints/checkpoints_S1/`; keep the archived numbered runs untouched. No training was started while preparing this release. The notebooks are historical exploratory tools and may require local paths and checkpoint selection to be adjusted.

## Limitations

- Flux prediction and faithful mesh recovery are open implementation/research issues.
- `src/test.py` is a legacy exploratory script, not a validated evaluation suite; its interfaces need updating before use.
- All three checkpoints have passed strict state loading and a small CPU forward check. A fresh environment installation, complete dataset regeneration and end-to-end GPU training have not been rerun.
- Sampling choices and continuous-flux modeling are experimental; no benchmark superiority or novelty claim is made.

## Acknowledgements

- [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet): vector-set representation and attention-based shape autoencoding.
- [Faithful Contouring / FaithC](https://github.com/Luo-Yihao/FaithC): FCT representation and geometry tools.
- Dora: uniform/salient sampling motivation.
- [nanoGPT](https://github.com/karpathy/nanoGPT): minimal implementation philosophy.

Third-party packages remain subject to their respective licenses. No additional reuse license for this project's original code is selected in this initial release.
