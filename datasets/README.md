# Primitive datasets

This directory is for self-contained primitive datasets, not raw motion collections, fitted model
caches or plots. No primitive dataset has been published here yet.

ARC's current movement interface requires a registered source with ordered joint names, physical
units and preprocessing settings. Its adapter discovers subjects, tasks and repetition counts;
each zero-based repetition returns time in seconds, a joint DataFrame in the declared order and
metadata. Normalized phase alone is not elapsed time. The export must make its playback duration
explicit. ARC should not need to reconstruct spectra or import EMP.

The existing fitted archives in the notebook results are research inputs, not registered ARC sources.

FADA exports choose the circular time origin maximizing energy inside the unpadded movement window.
The manifest records shifts, per-primitive retained energy, and per-split crop-only reconstruction
RMSE (in native coordinates and relative to the uncropped reconstruction). A shift is compensated
in each trial delay before measuring distortion. Inspect these values before selecting a library;
there is no automatic scientific threshold. The original fitted archive is never modified.
