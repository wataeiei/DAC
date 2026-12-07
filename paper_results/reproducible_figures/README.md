# Reproducible paper figures

Each subdirectory contains a self-contained plotting script and the compact
CSV/JSON inputs needed to rebuild one final paper figure. Run `python plot.py`
inside a subdirectory. The scripts write PDF/PNG (and, where configured, SVG)
files next to the inputs.

Raw images, checkpoints, per-image SR outputs, and profiler traces are excluded.
The compact inputs are derived from the final recorded protocols and are kept so
that plotted values can be audited without re-running GPU experiments.
