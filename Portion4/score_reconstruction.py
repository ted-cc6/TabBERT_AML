import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path("Portion2").resolve()))
import portion2_encoder as enc

assert torch.cuda.is_available()
device = torch.device("cuda")

for seed in [43, 44]:
    run = f"main_seed{seed}"
    folder = Path("portion2_runs") / run
    checkpoint = folder / "checkpoint.pt"
    target = folder / f"recon_{run}.csv"

    if target.exists():
        print(f"Already scored: {target}", flush=True)
        continue

    assert checkpoint.exists(), checkpoint

    print(f"Scoring {run} on {device}", flush=True)

    enc.reconstruction_scores(
        ckpt_path=checkpoint,
        processed_dir=Path("Portion1/processed"),
        out_dir=folder,
        batch_size=1024,
        device=device
    )

    torch.cuda.empty_cache()
