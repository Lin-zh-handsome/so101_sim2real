# USB-A insertion: environment and expert only

1. Inspect mjfit USB-A geometry, reference project, existing scene/control/IK interfaces — complete
2. Generate static assets; build independent 1 ms USB environment with physical pregrasp — complete
3. Verify SO101 reachable socket pose; implement contact-based insertion expert through env.step — complete
4. Run fixed demonstration, 20 fixed random initial states, and negative success cases — complete
5. Capture dual-camera images/full videos; run necessary PickPlace regression and publish report/source — complete

Scope: server-only implementation, downloads and experiment artifacts. Reuse static upstream assets and existing environment dependencies. Preserve PickPlace settings and paused Pi0.5. No data collection, training or reinforcement learning. USB-A requires hollow plug, receptacle tongue, orientation constraint, actual friction grasp after initialization. Record nominal/actual dimensions and any clearance changes. 20 Hz control, 0.001 s physics, six absolute joint targets in radians. Sparse success requires measured depth, lateral/orientation accuracy and stable hold. Single GPU default, maximum two only if needed.
