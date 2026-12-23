"""Build checkpoints/phase2_ema.pt (the file the experiment scripts load) from the
released EMA weights and the condition-normalization metadata."""
import json
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
ck = torch.load(root / "checkpoints" / "ema_final.pt", map_location="cpu", weights_only=True)
ck.update(json.loads((root / "checkpoints" / "inference_metadata.json").read_text(encoding="utf-8")))
dest = root / "checkpoints" / "phase2_ema.pt"
torch.save(ck, dest)
print(f"wrote {dest}")
