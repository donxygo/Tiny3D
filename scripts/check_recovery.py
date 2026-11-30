"""Verify original artifact hashes, strict checkpoint loading and a CPU smoke forward."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "docs/artifact-manifest.json").read_text())
    for record in manifest["checkpoints"] + manifest["results"]:
        path = ROOT / record["file"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        assert path.stat().st_size == record["bytes"] and digest.hexdigest() == record["sha256"], path
        print("Hash OK:", record["file"], flush=True)
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    from encoder import Encoder
    from decoder import Decoder
    from vae import VAE, S1_Model
    model = S1_Model(VAE(Encoder(), Decoder()), device="cpu").eval()
    for record in manifest["checkpoints"]:
        checkpoint = torch.load(ROOT / record["file"], map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        print("Strict loading OK:", record["run"], flush=True)
        with torch.inference_mode():
            points = torch.rand(1, 16, 3)
            mu, logvar, prediction = model(points, points, points, torch.rand(1, 8, 3))
            assert all(torch.isfinite(value).all() for value in [mu, logvar, *prediction.values()])
        del checkpoint
    print("Recovery checks passed. This does not verify full dataset rebuilding or GPU retraining.")


if __name__ == "__main__":
    main()
