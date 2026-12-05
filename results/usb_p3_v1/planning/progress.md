# Progress

2026-12-05: Started USB-P3. Server reachable; two GPUs have light existing loads (about0.75GiB each). Use one card for small EGL rendering jobs. Original PickPlace and Pi0.5 state preserved. Seed sets fixed before any collection.

Implemented explicit monitoring-active scope for every physics substep, including first control cycle. Added USB-only wrist camera configuration hook; PickPlace scene builder unchanged.

Pilot10/10 strict successes,1250 actions/1260 observations,18.5MB. Integrity and all10 saved-action replays passed, images reviewed at native256. PickPlace200-episode integrity and one exact saved-action replay passed;21 original+2 first-cycle tests passed. Starting formal180/20 using two10-episode workers on EGL device0.

Formal collection and full integrity completed: {'train': 180, 'validation': 20}, actions=24981, failures=0. Saved-action replay and statistical plots running.

2026-12-05 16:21: Formal200 success episodes completed, actions=24981, observations=25181, failed_attempts=0. Full integrity and10/10 exact saved-action replays passed. Report/manifest/distributions prepared for publication. No model training started.
