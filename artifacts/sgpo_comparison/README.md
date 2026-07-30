# SGPO comparison asset bundle

`manifest.json` declares the three bundled measured landscapes, three MDLM
checkpoints, and three ESM-C embedding tables required for a full rerun.
Every pool and embedding has an immutable SHA-256 receipt. The manifest
intentionally fails closed while the checkpoint source and weight terms remain
unresolved.

Use `sciopt-assets status`, `stage`, and `verify`; the artifact never downloads
an unresolved file or accepts upstream terms for a user. The shipped sanitized
60-cell trajectories remain sufficient for offline figure and numerical
verification.
