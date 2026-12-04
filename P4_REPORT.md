# P4 CNN Diffusion Policy baseline

Status: required preflight passed; formal seed-0 training is being launched. Final results will replace this progress report after250 epochs and all five50-episode evaluations.

- Dataset: latest selected soft-gloss200 episodes;180train/20validation.
- Official ResNet18x2 + Conditional1D U-Net,117,102,298 parameters; DDPM100.
- Horizons2/16/8; batch64; learning rate1e-4; EMA evaluation.
- Full preflight evidence: results/p4/preflight.json.
- One GPU, hourly resource sampling; all artifacts and networking on server.
- No formal success rate has been measured yet.
