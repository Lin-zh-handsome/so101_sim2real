# USB-P3 visual observability and demonstrations

1. Fix first-cycle grip-loss monitoring and inspect existing collection/replay tools — complete
2. Compare128/256 RGB and USB-only camera poses across approach/alignment/insertion; freeze configuration — complete
3. Collect10 pilot episodes; integrity, image review and saved-action replay gate — complete
4. Collect200 formal successful episodes,180 train/20 validation, recording all attempts — complete
5. Check all episodes; replay10 random formal episodes and compute distributions/figures — complete
6. Publish USB_DATASET_REPORT.md, manifest, lightweight statistics and images to GitHub — complete

Scope: all compute/network/artifacts on server. Reuse existing collector, HDF5 integrity and replay utilities. USB assets,100um per-side clearance, task distribution and expert control law unchanged. T+1 observations/T actual clipped actions,20Hz. Privileged diagnostics excluded from inputs. USB dataset stored separately. Pi0.5 stays paused; no model training or DSRL. One GPU for rendering by default, no more than two total, do not disturb other jobs.

Seed protocol (fixed before collection): visual probes99000-99004; pilot100000-100009; primary train101000-101179; primary validation102000-102019; failure replacements use the next unused seed from corresponding predeclared101000-101999/102000-102999 pools. Future closed-loop tests103000-103099 reserved and unused. None overlap USB expert acceptance91000/91100-91119/92000-series. Record all failed attempts.
