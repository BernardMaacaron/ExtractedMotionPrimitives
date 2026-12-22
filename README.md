# Extracted Motion Primitives

SOC-independent dataset loading, preprocessing, and primitive extraction live here.
SOCnet owns networks, readouts, gains, training, and analyses that compare against those artifacts.
Raw datasets stay in their original directories.

## 3D-ARM-Gaze (DBAS22)

`motion_primitives.datasets.arm_gaze` loads the sibling `3D-ARM-Gaze/` release. Its default is the
authors' seven-angle **custom/displayed arm**, in radians. `arm='virtual'` selects the corrected
sensor-derived arm instead; these are different measurements. Raw data remain untouched.

```python
from motion_primitives.datasets import arm_gaze

subjects = arm_gaze.get_available_subjects()
trials = arm_gaze.load_movements('s1', 'initial_acquisition')
time, joints, info = trials[0]  # elapsed seconds, seven named angles, source target ID and bounds
raw = arm_gaze.load_recording('s1', 'initial_acquisition')  # native target/head/gaze/arm channels
```

```bash
python scripts/prepare_arm_gaze.py
# Separate alternative measurement; never overwrite or silently mix collections:
python scripts/prepare_arm_gaze.py --arm virtual --output collections/3D-ARM-Gaze/virtual-phase200-v1
```

The default output is `collections/3D-ARM-Gaze/custom-phase200-v1/`. Like ReachGrasp it contains
`manifest.json`, `movements.csv`, `native.npz`, and `phase.npz` (`q`, endpoint baseline `h`, residual `f`).
It also contains every target's selection decision in `trial_audit.csv`, recording summaries in
`recordings.csv`, and native target/head/end-effector/gaze arrays in `context/<subject>/<phase>.npz`.
Context arrays use original sample indices; slice using the movement's source bounds. Invalid eye
measurements are NaN with validity masks, and sample-level tracking annotations are preserved.

Selection uses published target exclusions, removes pauses plus two samples and neutral-posture
intervals, and rejects interrupted/incomplete trials. Both repeated targets in the paired condition
and unsuccessful trials remain. Movement onset uses sustained hand speed. Successful reaches end at the first sample of the
final target-entry interval; failures retain the presentation end. The source manifest records the bounds. Native timing is retained; phase interpolation is linear with no
smoothing or scaling. The seven joint coordinates are not interchangeable with ReachGrasp's.

Open `notebooks/1 - Dataset Analysis/00_3D_ARM_Gaze_Quality.ipynb` for selection, tracking, and gaze-quality checks.
`notebooks/1 - Dataset Analysis/02_3D_ARM_Gaze_Preprocessing.ipynb` follows ReachGrasp's Phase 1 analysis: native versus
phase timing, endpoint baseline and residual, and endpoint-distance associations with whole trajectories
and residuals. Both read the canonical collection independently; neither runs the other notebook.
Figures and tables go to `notebooks/results/<notebook-stem>/<collection-id>/`.
The preprocessing notebook defaults to all 153,799,491 trial pairs; its full distance arrays, ranking,
and plotting require substantial RAM. A labelled subset validation is not a full-cohort result.
See [3D_ARM_Gaze.md](3D_ARM_Gaze.md) for the measured inventory and preprocessing details.

## Layout

- [Source](src/motion_primitives/): standalone dataset adapters, preprocessing, splitting and extraction.
- [Dataset analysis](<notebooks/1 - Dataset Analysis/>): cohort quality, timing and endpoint diagnostics.
- [FADA](<notebooks/2 - FADA/>): validate reconstruction, extract, inspect fits and evaluate stability.
- [SCA](<notebooks/3 - SCA/>): independent extraction and analysis. Only this method needs the SCA extra.
- [Riemannian](<notebooks/4 - Riemannian/>): geodesics and parameter search.
- [Method comparison](<notebooks/5 - Method Comparison/>): historical joint discovery notebook with
  its executed outputs. Use it for reference, not for new fits: its old cache checks are incomplete.
- `collections/`: native and phase-aligned movement data, metadata and source manifests.
- `notebooks/results/`: scientific fit archives, figures and tables.
- [Primitive datasets](datasets/README.md): separate from the above; reserved for ARC-compatible exports.

## Dataset interface

EMP does not import ARC. Its [dataset interface](src/motion_primitives/motion_datasets.py) follows
ARC-IIT revision `cfbaeb70` for RandG, KITMotions, AndyData and 3D-ARM-Gaze. Discover subjects, tasks
and repetitions through each source module. A movement contains timestamps, named joints and metadata.

```python
from motion_primitives.motion_datasets import DATASET_SPECS, loadMovement, interpolateJoints

spec = DATASET_SPECS["RandG"]
time, joints, info = loadMovement("RandG", "sub-01", "Cyl", repetitionIndex=0)
physical = interpolateJoints(time, joints[list(spec["joint_names"])], dt=0.01, **spec["preprocessing"])
```

This example selects ARC's 23 channels and endpoint-exclusive time grid. It is **not** the existing
31-channel, endpoint-inclusive FADA collection. Moving the code does not transform saved experiments.

## Install and run

Reinstall the editable package after moving to the src layout. The commands below assume
the scientific dependencies are already installed. For SCA use `pip install -e '.[sca]'` with
ReachGrasp available. The preparation command is for a **new** collection only.

```bash
python -m pip install --no-deps --no-build-isolation -e ../ReachGrasp
python -m pip install --no-deps --no-build-isolation -e .
# python scripts/prepare_reachgrasp.py --exclude sub-09/HC
python -m pytest -q tests
```

The default source is the sibling `ReachGrasp/` directory; `--dataset-path` overrides it. The default
output is `collections/ReachGrasp/vicon-phase200-v1`. Existing output directories are rejected to
prevent overwriting a collection. Use `--samples N --output collections/ReachGrasp/<new-id>` to
change the phase grid. The notebook reads saved collections and can run independently of preparation.

The exported cohort has **1,434 movements, 10 subjects, 16 action labels, and all 31 Vicon channels**.
`sub-09/HC` is explicitly excluded because its movement samples contain non-finite values. There is
no automatic exclusion, imputation, smoothing, amplitude scaling, or near-zero clamping in this
export. The command without `--exclude` fails on that recording. Exclusions are stored in the manifest.
The dataset's movement convention is the interval from one task's end to the next task's start,
using stop-exclusive cuts; it is not the task execution interval. Source sample bounds are in each row.

## Scientific steps: what, how, reference, software, output

### 1. Preserve measured movements

**What:** retain each complete movement in native time and physical units. **How:** call the existing
ReachGrasp loader with movement extraction enabled and clamping disabled; retain all 31 channels.
**Reference:** the dataset's `timeCuts.json`, channel TSV files, and loader's segmentation convention.
**Software:** `reachgrasp.data_loading`, pandas, NumPy. **Output:** `native.npz` and `movements.csv`.
The standardized joint names and original source channel names are both recorded in the manifest.

`native.npz` contains `q` with shape `(sum(T_a), D)`, `time` with shape `(sum(T_a),)`, and `offsets`
with shape `(A+1,)`. Movement `a` occupies `offsets[a]:offsets[a+1]`. Its elapsed timestamps start
at zero, its duration is `time[-1]-time[0]`, and source indices link back to recording time.
`movement_ids` and `joint_names` explicitly identify both axes. No object arrays or pickle are needed.

### 2. Construct a separate phase representation

**What:** compare trajectories on a common phase grid while preserving native duration separately.
**How:** set `phi=(t-t[0])/(t[-1]-t[0])`; linearly interpolate each channel to 200 evenly spaced
points including both endpoints. **Reference:** standard linear interpolation, no specialist model.
**Software:** `numpy.interp`. **Output:** `phase.npz:q` with shape `(movement, phase, joint)`.
Phase normalization removes duration from the comparison; it does not change the native recordings.
The ARC-style time grid in `motion_primitives.motion_datasets.interpolateJoints` is a separate operation.

### 3. Separate endpoints and observed shape

**What:** test whether endpoint context accounts for trajectory differences. **How:** compute
`h(phi) = q_start + phi * (q_goal - q_start)` and `f = q - h`.
**Reference:** the elementary/shape decomposition of Zhou, Gao & Asfour (2019),
[Learning Via-Point Movement Primitives](https://h2t.iar.kit.edu/pdf/Zhou2019.pdf), as specified in the
project plan. This is a direct observed residual, not a fitted VMP or discovered primitive.
**Software:** NumPy. **Output:** `phase.npz:h`, `f`, `q_start`, and `q_end`; `q = h + f`.
A contextual target reconstructs `h + f`; the shape alone is not an absolute joint trajectory.

### 4. Diagnose endpoint dependence

**What:** compare endpoint separation with whole-trajectory and residual separation. **How:** use
`||q0_a-q0_b|| + ||qg_a-qg_b||` for endpoints and `sqrt(sum_t ||x_a-x_b||² / T)` for trajectories.
**Reference:** the project's proposed diagnostic. **Software:** SciPy `pdist`, Pearson/Spearman
coefficients, Matplotlib. **Output:** pair distances, correlation tables, provenance, and figures in
`results/ReachGrasp/endpoint_diagnostic/vicon-phase200-v1`. Pair distances are dependent; the notebook
reports descriptive coefficients, not significance tests. This step does not establish primitives.

## More datasets and mixtures

Every movement ID includes its dataset, e.g. `ReachGrasp/sub-01/Cyl/rep-00`. The table keeps dataset,
subject, action, repetition, duration, and source recording separately. Existing KIT and Andy loaders
were relocated here too; their new canonical exports have not been generated.

```python
from motion_primitives.motion_datasets import loadCollections

collection = loadCollections([path_a, path_b], joint_names=common_ordered_joints)
Q, F = collection['q'], collection['f']
metadata = collection['metadata']  # includes dataset and source collection for every movement
```

`view='successful'` filters the `success` column of `movements.csv` where present
(as in 3D-ARM-Gaze); datasets without success labels, such as ReachGrasp, retain
all trials. `view='all'` (the default) always retains all trials. No `views.npz`
file is required.

Mixing requires explicit matching joint names, physical units, coordinate convention, phase sample
count, and preprocessing. The loader selects/reorders requested channels and rejects incompatible
collections and duplicate movement IDs. It does not assume that a human arm and an iCub arm share
coordinates because their tensors happen to have the same shape. A cross-body mapping is a separate
scientific operation. Preserve source dataset identity in splits; never split random time samples.

## Existing extraction methods and migration boundary

The FADA fitter is the existing Python implementation relocated from ARC-IIT, with its numerical
algorithm preserved. It is **not** the authors' official MATLAB FADA-T release; see
[Chiovetto et al. (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9510628/).
Exact FADA-T parity remains a non-blocking follow-up (issue #2). No new FADA or SCA
cohort sweep is claimed by this migration.

Riemannian extraction retains the original mass-metric/geodesic computation, smoothing, parameter
search, and native timing. It requires the existing `rbdl` environment. Its outputs default to
`results/ReachGrasp/riemannian/`; the migrated old results in that directory are historical outputs,
not fresh runs. The NNI bridge requires the existing `nni` environment. Run
`python scripts/extract_riemannian_primitives.py --help` for the single-recording entrypoint.
The full runner consumes explicit extraction parameters via `--params-file`.

## Using the reference and new fits

The analysis notebooks default to the saved `03_Primitive_Discovery` run. Its `successful` path
matches the ARC notebooks: on ReachGrasp this keeps every trial because there is no success column.
3D-ARM-Gaze uses only successful trials in that view. Do not rename either dataset or its split.

For new research runs, select a collection and an unused run name in **2b** or **3a**. These
notebooks create separate output directories and refuse to overwrite an existing run. Select the
same run name, collection and view in the corresponding analysis notebook. **2a** checks the Fourier
shift convention and reproduces the saved pooled score; **2d** distinguishes solver convergence
from agreement across independently seeded fits. Neither establishes equivalence to FADA-T.
The primary solver uses signed integer matching pursuit; the historical continuous-delay solver is retained only for comparison.

## FADA working method and validation

Integer matching pursuit and historical continuous-delay LS share Fourier magnitude/phase code
in `fada.py`, with distinct algorithm identifiers. The pursuit procedure follows Chiovetto et al.,
arXiv:1603.06879 (2016), pp. 12–14, and the framework in DOI 10.3389/fncom.2022.926345.
Signed norm-normalized selection, padding and discovery-only energy cutoff are explicit adaptations;
exact FADA-T parity has not been established. Both variants accept identical explicit harmonic counts.
Run 2a for synthetic recovery and 2b separately for each method using new run directories.
Choose candidate K on validation; report test metrics after selection. The extraction notebook records
`export_window.csv` (shift and retained energy per primitive) and `summary.csv` (crop-only absolute
and relative reconstruction RMSE by split). The exporter applies the same deterministic alignment and
records these diagnostics in the library manifest. Inspect them before selecting a library; no arbitrary
cutoff is imposed. See [issue #2](https://github.com/BernardMaacaron/ExtractedMotionPrimitives/issues/2)
for the unavailable FADA-T source and exact reproduction limitation.


## Reconciled SOC-compatible experiments

The independent EMP phase representation remains linear and unfiltered by default so that existing
v1 collections and historical FADA results retain their meaning. To use the physical preprocessing
settings shared with SOCnet, prepare a **separate** collection:

```bash
python scripts/prepare_reachgrasp.py --soc-preprocessing --exclude sub-09/HC
python scripts/prepare_arm_gaze.py --soc-preprocessing
```

The optional mode uses the shared `PREPROCESSING` settings (51 native samples, polynomial order 3,
cubic interpolation for ReachGrasp; no smoothing, linear interpolation for 3D-ARM-Gaze).
Channels with peak-to-peak excursion below 0.5 degrees (or its radian equivalent) are replaced by
their mean after smoothing. The native trajectories are unchanged. This is an amplitude criterion,
not a calibrated noise floor. AndyData retains its native numerical threshold until units are known.
The new collection IDs end in `soc-v3`; existing directories are never overwritten. The exact
settings are recorded in each manifest. Select the intended collection explicitly in 2b.

The independently migrated [common-base Riemannian notebook](<notebooks/4 - Riemannian/RiemannianCommonBase.ipynb>)
uses the reorganized package and extraction paths. It requires RBDL and the extracted library;
its default is a six-primitive smoke experiment, not a scientific result.

The historical `scripts/run_fada_soc_targets.py` fits an already scaled cohort exported by SOCnet
without smoothing or scaling it again. It explicitly uses the continuous-delay comparator and is
not the primary integer-pursuit extraction workflow. Preserve it while comparing methods;
retire it with the old solver only after its distinct scientific functionality has been reviewed.
No SOCnet repository changes are part of this reconciliation.

### Primary representation for SOC generation

Use FADA on the full joint trajectories `q` as the primary source of SOC movement targets. Fit `f = q - h` on the same split for comparison, but do not treat its reconstruction with measured `h` as autonomous generation. The analysis and stability notebooks default to `q`; the residual remains selectable. Select a Q library only after inspecting validation reconstruction, repeatability and export-window diagnostics. No extraction settings or data are changed by this decision.

### Accelerated extraction (CPU)

Run `notebooks/2 - FADA/2b_FADA_Extraction_Accelerated.ipynb` as an alternative to 2b.
It retains the original phase solver, NMF, data, K range and ten restart seeds, and batches
integer matching pursuit while running six independent restarts in separate CPU processes
(one BLAS thread each). Adjust `RESTART_JOBS` to control memory/CPU use. The first benchmark
cell reports actual projection timing and numerical agreement on the discovery cohort.
The run suffix is `-cpu-accelerated`; set `RUN = '2b_FADA_Extraction-' + MATCHING_PURSUIT + '-cpu-accelerated'`
in 2c/2d to inspect it. Saved fit archives and the exporter retain the same format and algorithm ID.
Joblib >= 1.4 is required for the progress-tracked parallel execution. GPU use is not required.
