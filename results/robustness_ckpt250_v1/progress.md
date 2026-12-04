# Progress

2026-12-04: User authorized direct evaluation of the trained checkpoint under wider task and lighting/mass/color changes. Frozen9x50 paired protocol; no retraining. Preparing evaluator integration and a completion/report pipeline.

- Actual old/wider control startup verified: both use epoch250,85000-series fresh seeds, action blocks8x6 and unchanged DDPM100. Compiled model parameters confirm the intended old/wider spawn rectangles,20g mass and black color. Existing evaluators are adopted via their task locks, without polling or duplicate GPU workers.

- User requested a one-time preliminary report. Six complete50-episode groups: original49/50; wider21/50; dim0/50; bright0/50;10g15/50;40g10/50. Remaining color/combined groups continue independently. Published the completed-group CSV/summary evidence and clearly marked partial report; no additional polling.

- All9 conditions complete. Exported paired450-episode records, actual model parameters, strict-success figure, failure/collision diagnostics and server-side representative clips. Report prepared for GitHub publication.
