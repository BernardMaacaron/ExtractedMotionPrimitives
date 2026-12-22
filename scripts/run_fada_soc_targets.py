"""Historical SOC-target continuous-delay FADA comparator (not the primary EMP method).

Spatiotemporal FADA model selection and frozen-order scientific tests.

Run this CLI, or call parse_args([...]) and run(args) from an experiment.
Select new, resume, or inspect explicitly. Changed configuration requires a new output directory.
"""
import os

# Set before importing NumPy/Torch so trial workers do not each spawn a BLAS pool.
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from dataclasses import replace
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from motion_primitives import fada, splits
from motion_primitives.fada import FADA, align_primitives, prepare_spectra, reconstruct
from motion_primitives.splits import train_validation_test_split
from motion_primitives.fada import variance_captured


def split_trials(metadata, seed=42):
    """Apply the external splitter to unique repetitions, keeping duplicate rows together."""
    identity = ['dataset', 'subject', 'action', 'repetition']
    keys = metadata[identity].drop_duplicates().copy()
    keys['split'] = train_validation_test_split(keys, seed=seed)
    return metadata[identity].merge(keys, on=identity, sort=False,
                                    validate='many_to_one')['split'].to_numpy()


def save_npz(path, **arrays):
    """Write compressed arrays to a sibling .tmp.npz and replace path atomically.

    path is a Path with an existing parent; arrays are named NumPy-compatible
    payloads. Existing destination data is replaced. Returns None.
    """
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def fit_checkpoint(path, engine, x, order, restarts, seed, warm=None):
    """Reuse a fitted FADA checkpoint or fit and save it once.

    path selects the NPZ; engine is an external FADA object, x contains Fourier
    training trajectories, order is (P,) for ST or (Pt, Ps) for SBT, restarts/seed
    configure fitting, and warm optionally supplies a prior result. Returns
    library, coefficients, delays, objective, and history. Existing payloads are
    trusted only within the caller's already-validated configuration directory.
    """
    if path.exists():
        with np.load(path) as saved:
            keys = ('primitive_hat',) if len(order) == 1 else ('temporal_hat', 'spatial')
            return dict(library={key: saved[key] for key in keys}, coefficients=saved['coefficients'],
                        delays=saved['delays'], objective=float(saved['objective']), history=saved['history'])
    if warm is None:
        result = engine.fit(x, order, restarts, seed, progress=True)
    else:
        # Same-rank refinement: reuse the selected phases, magnitudes, weights and delays.
        # The new fitter does not support SVD warm starts or larger-rank warm starts.
        initial = (warm['library'], warm['delays'], warm['coefficients'],
                   np.abs(warm['library']['primitive_hat']))
        result = engine.fit(x, order, 1, seed, initial=initial, progress=True)
        if restarts > 1:
            independent = engine.fit(x, order, restarts - 1, seed + 1, progress=True)
            if independent['objective'] < result['objective']:
                result = independent
    save_npz(path, **result['library'], coefficients=result['coefficients'], delays=result['delays'],
             objective=result['objective'], history=result['history'])
    print(f'{path.stem}: objective={result["objective"]:.6g}', flush=True)
    return result


def load_targets(args, output):
    """Fit the exact phase targets exported by SOCnet, without importing SOCnet.

    Input files are targets.npz, movements.csv and manifest.json. The latter
    records the readout and source trajectory provenance. No smoothing or
    scaling is repeated, and the fit's provenance includes the input file hashes.
    """
    source = args.input.resolve()
    data_path = source / 'targets.npz'
    metadata_path = source / 'movements.csv'
    manifest_path = source / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    metadata = pd.read_csv(metadata_path)
    with np.load(data_path) as saved:
        target = saved['target']
        joints = saved['joint_names'].tolist()
        if metadata.gain_id.astype(str).tolist() != saved['movement_ids'].astype(str).tolist():
            raise ValueError('Movement order differs between metadata and target array.')
    if target.shape != (len(metadata), args.samples, len(joints)):
        raise ValueError('Exported targets do not match the requested phase sample count.')
    metadata['split'] = split_trials(metadata, seed=42)
    configuration = {key: value for key, value in vars(args).items()
                     if key not in ('stage', 'tests', 'output', 'operation', 'input')}
    configuration.update(manifest, input=str(source), algorithm=fada.ALGORITHM,
                         split_seed=42, split_labels=metadata['split'].tolist(),
                         input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in (data_path, metadata_path, manifest_path)},
                         code_sha256=hashlib.sha256(Path(fada.__file__).read_bytes() +
                                                    Path(splits.__file__).read_bytes() +
                                                    Path(__file__).read_bytes()).hexdigest())
    encoded = json.dumps(configuration, sort_keys=True, indent=2)
    request_path = output / 'configuration.json'
    if request_path.exists() and request_path.read_text() != encoded:
        raise ValueError('Configuration or provenance changed. Choose a new --output directory.')
    if not request_path.exists():
        request_path.write_text(encoded)
        save_npz(output / 'targets.npz', target=target,
                 movement_ids=metadata.gain_id.to_numpy(dtype=str), joint_names=np.asarray(joints))
        metadata.to_csv(output / 'movements.csv', index=False)
    return target, metadata, joints


def score_projection(target, fitted):
    """Return variance_captured and MSE for matching target/fitted arrays.

    Arrays use movement/time/joint axes. Variance captured delegates to the
    external FADA definition; MSE averages every supplied element.
    """
    return dict(variance_captured=variance_captured(target, fitted), mse=float(np.mean((target - fitted) ** 2)))


def search_orders(args, output, target, metadata, x, mean, engine, pad):
    """Search independent ST ranks using validation reconstruction.

    args defines rank limits, restart budgets, ceiling, and plateau threshold.
    output receives per-order NPZ/JSON, search.csv, and selection.json. target
    is time-domain data; metadata supplies discovery/validation masks; x, mean,
    engine, and pad describe uncentered padded spectra. Returns (selected_order,
    fit_result), choosing maximal observed validation variance captured. Each rank
    is fitted independently; held-out test rows do not select model order.
    """
    if args.model != 'st':
        raise NotImplementedError('Phase2 FADA implements ST only; SBT requires a different fitter.')
    discovery = metadata.split.eq('discovery').to_numpy()
    validation = metadata.split.eq('validation').to_numpy()
    models, rows = {}, []

    def evaluate(order, parent_value=None):
        """Fit/cache one order and record discovery/validation reconstruction scores.

        parent_value optionally defines validation_gain relative to the preceding rank.
        Returns validation variance captured, updating the enclosing models/rows.
        """
        name = '_'.join(map(str, order))
        result = fit_checkpoint(output / f'search_{name}.npz', engine, x[discovery], order,
                                args.search_restarts, args.seed)
        models[order] = result
        score_path = output / f'search_{name}.json'
        if score_path.exists():
            row = json.loads(score_path.read_text())
            rows.append(row)
            pd.DataFrame(rows).to_csv(output / 'search.csv', index=False)
            return row['validation_variance_captured']
        row = dict(order=name, p=order[0], ps=order[1] if len(order) == 2 else 0)
        for split, mask in (('discovery', discovery), ('validation', validation)):
            if split == 'discovery':
                fitted_hat = reconstruct(result['library'], result['coefficients'], result['delays'], engine.omega)
            else:
                _, _, fitted_hat = engine.project(x[mask], result['library'])
            fitted = np.fft.irfft(fitted_hat, n=engine.n_time, axis=-1)[..., pad:pad + args.samples]
            metrics = score_projection(target[mask], fitted.transpose(0, 2, 1) + mean)
            row.update({f'{split}_{key}': value for key, value in metrics.items()})
        row['validation_gain'] = None if parent_value is None else row['validation_variance_captured'] - parent_value
        score_path.write_text(json.dumps(row, indent=2))
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / 'search.csv', index=False)
        print(f'Order {order}: validation={row["validation_variance_captured"]:.4f}', flush=True)
        return row['validation_variance_captured']

    previous, small_gains = None, 0
    for p in range(args.st_start, args.st_max + 1):
        value = evaluate((p,), previous)
        small_gains = small_gains + 1 if previous is not None and value - previous < args.min_gain else 0
        if value >= args.ceiling or small_gains >= args.patience:
            break
        previous = value
    stop_reason = 'ceiling' if value >= args.ceiling else (
        'plateau' if small_gains >= args.patience else 'order_limit')
    best = max(rows, key=lambda row: row['validation_variance_captured'])
    order = tuple(map(int, best['order'].split('_')))
    selection = dict(order=order, stop_reason=stop_reason, validation_variance=best['validation_variance_captured'],
                     note='Validation-selected order; final refinement uses discovery objective only.')
    (output / 'selection.json').write_text(json.dumps(selection, indent=2))
    return order, models[order]


def evaluate_trials(output, name, target, metadata, joints, x, mean, engine, pad, result):
    """Project all supplied trajectories and write per-trial/split/joint diagnostics.

    output/name define cache filenames. target is (movements, time, joints),
    metadata identifies rows/splits, joints supplies labels, and x/mean/engine/pad
    supply the Fourier representation. result contains the frozen library.
    Returns (coefficients, delays, fitted) and caches projections. Delay boundary
    fraction counts values within one percent of the permitted bound.
    """
    path = output / f'{name}_projection.npz'
    if path.exists():
        with np.load(path) as saved:
            c, delays, fitted = saved['coefficients'], saved['delays'], saved['fitted']
    else:
        c, delays, fitted_hat = engine.project(x, result['library'])
        fitted = np.fft.irfft(fitted_hat, n=engine.n_time, axis=-1)[..., pad:pad + target.shape[1]]
        fitted = fitted.transpose(0, 2, 1) + mean
        save_npz(path, coefficients=c, delays=delays, fitted=fitted, target_mean=mean,
                 n_time=engine.n_time, k=engine.k, pad=pad, max_delay=engine.max_delay,
                 movement_ids=metadata.gain_id.to_numpy(dtype=str))
    trials = metadata.copy()
    trials['mse'] = ((target - fitted) ** 2).mean(axis=(1, 2))
    trials['variance_captured'] = [variance_captured(a[None], b[None]) for a, b in zip(target, fitted)]
    # Within 1% of the bound; zero-delay controls have no free delay boundary.
    boundary = np.abs(delays) >= 0.99 * engine.max_delay if engine.max_delay else np.zeros_like(delays, bool)
    trials['delay_boundary_fraction'] = boundary.mean(axis=1)
    trials.to_csv(output / f'{name}_trials.csv', index=False)
    summaries, joint_rows = [], []
    for split, group in metadata.groupby('split'):
        indices = metadata.index.get_indexer(group.index)
        summaries.append(dict(split=split, **score_projection(target[indices], fitted[indices]),
                              delay_boundary_fraction=float(boundary[indices].mean())))
        for joint, mse in zip(joints, ((target[indices] - fitted[indices]) ** 2).mean(axis=(0, 1))):
            joint_rows.append(dict(split=split, joint=joint, mse=mse))
    pd.DataFrame(summaries).to_csv(output / f'{name}_summary.csv', index=False)
    pd.DataFrame(joint_rows).to_csv(output / f'{name}_joints.csv', index=False)
    return c, delays, fitted


def scientific_tests(args, output, target, metadata, joints, x, mean, engine, pad, order, selected):
    """Run requested frozen-order FADA controls and write their diagnostic tables.

    args.tests selects repetition, component ablation, leave-one-action-out,
    delay/no-delay, and initialization/split stability, or all. Remaining inputs
    follow search_orders; order and selected are the frozen selected model.
    Test repetition rows stay out of the main model-selection path; LOAO refits
    its own action-exclusion cohort. Writes projections, fits, and CSV reports;
    returns None. These can be long scientific computations.
    """
    discovery = metadata.split.eq('discovery').to_numpy()
    test = metadata.split.eq('test').to_numpy()
    tests = set(args.tests)
    if 'all' in tests:
        tests = {'repetition', 'loao', 'ablation', 'stability', 'delay', 'no_delay'}
    if tests & {'repetition', 'ablation'}:
        c, delays, fitted = evaluate_trials(output, 'repetition', target, metadata, joints, x, mean,
                                           engine, pad, selected)
    if 'ablation' in tests:
        library = selected['library']
        groups = [(f'ST{i + 1}', [i]) for i in range(order[0])] if len(order) == 1 else (
            [(f'T{i + 1}', list(range(i * order[1], (i + 1) * order[1]))) for i in range(order[0])] +
            [(f'S{i + 1}', list(range(i, order[0] * order[1], order[1]))) for i in range(order[1])])
        rows = []
        full_hat = reconstruct(library, c[test], delays[test], engine.omega)
        for label, indices in groups:
            removed = np.zeros_like(c[test])
            removed[:, indices] = c[test][:, indices]
            ablated_hat = full_hat - reconstruct(library, removed, delays[test], engine.omega)
            ablated = np.fft.irfft(ablated_hat, n=engine.n_time)[..., pad:pad + args.samples]
            ablated = ablated.transpose(0, 2, 1) + mean
            delta = ((target[test] - ablated) ** 2).mean(axis=(1, 2)) - (
                (target[test] - fitted[test]) ** 2).mean(axis=(1, 2))
            rows.extend(dict(gain_id=gain_id, action=action, primitive=label, delta_mse=error)
                        for gain_id, action, error in zip(metadata.gain_id[test], metadata.action[test], delta))
        ablation = pd.DataFrame(rows)
        ablation.to_csv(output / 'ablation_trials.csv', index=False)
        ablation.pivot_table(index='action', columns='primitive', values='delta_mse', aggfunc='median').to_csv(
            output / 'ablation_actions.csv')
    if 'loao' in tests:
        for action_index, action in enumerate(sorted(metadata.action.unique())):
            train = metadata.action.ne(action).to_numpy()
            held = ~train
            fold_x, fold_mean, _ = prepare_spectra(target, train, pad)
            fold_engine = replace(engine, k=fold_x.shape[-1] - 1)
            name = f'loao_{action_index:02d}'
            result = fit_checkpoint(output / f'{name}.npz', fold_engine, fold_x[train], order,
                                    args.final_restarts, args.seed)
            fold_metadata = metadata[held].copy()
            fold_metadata['split'] = 'unseen_action'
            evaluate_trials(output, name, target[held], fold_metadata, joints, fold_x[held], fold_mean,
                            fold_engine, pad, result)
        pd.DataFrame(dict(index=range(metadata.action.nunique()), action=sorted(metadata.action.unique()))).to_csv(
            output / 'loao_actions.csv', index=False)
    if 'delay' in tests or 'no_delay' in tests:
        bounds = list(args.delay_bounds) if 'delay' in tests else []
        if 'no_delay' in tests:
            bounds.insert(0, 0.)
        for bound in bounds:
            control = replace(engine, max_delay=bound * args.samples)
            name = f'delay_{bound:.2f}'
            result = fit_checkpoint(output / f'{name}.npz', control, x[discovery], order,
                                    args.final_restarts, args.seed)
            evaluate_trials(output, name, target, metadata, joints, x, mean, control, pad, result)
    if 'stability' in tests:
        libraries = []
        development = metadata[~test].drop(columns='split').reset_index(drop=True)
        for split_seed in args.stability_splits:
            split_labels = split_trials(development, seed=split_seed)
            # The original test repetitions remain untouched.
            train = np.zeros(len(metadata), bool)
            train[np.flatnonzero(~test)[split_labels == 'discovery']] = True
            stability_x, _, _ = prepare_spectra(target, train, pad)
            stability_engine = replace(engine, k=stability_x.shape[-1] - 1)
            for seed in args.stability_seeds:
                name = f'stability_split{split_seed}_seed{seed}'
                # Each independent NMF/phase initialization uses the requested seed.
                path = output / f'{name}.npz'
                result = fit_checkpoint(path, stability_engine, stability_x[train], order, 1, seed)
                lib = result['library']
                if len(order) == 1:
                    components = {'ST': np.fft.irfft(lib['primitive_hat'], n=engine.n_time)}
                else:
                    components = {'T': np.fft.irfft(lib['temporal_hat'], n=engine.n_time),
                                  'S': lib['spatial'][..., None]}
                libraries.append((name, components))
        rows = []
        for (name_a, components_a), (name_b, components_b) in combinations(libraries, 2):
            for kind, reference in components_a.items():
                aligned = align_primitives(reference, components_b[kind],
                                           0 if kind == 'S' else int(2 * engine.max_delay))
                for i, j, score, shift, sign in zip(*aligned):
                    rows.append(dict(run_a=name_a, run_b=name_b, kind=kind, primitive_a=i, primitive_b=j,
                                     correlation=score, shift_samples=shift, sign=sign))
        pd.DataFrame(rows).to_csv(output / 'stability.csv', index=False)


def parse_args(argv=None):
    """Parse ST (or historical SBT inspection), cohort, operation, budgets, and controls.

    argv is an optional list of strings; None reads the process command line.
    Returns argparse.Namespace. --operation distinguishes new, resume, and
    read-only inspect; --stage selects search, test, or all.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('st', 'sbt'), help='sbt is supported only for inspecting historical runs')
    parser.add_argument('--input', type=Path, required=True, help='Directory exported by SOCnet export_fada_targets.py.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--operation', choices=('new', 'resume', 'inspect'), default='new',
                        help='new requires a fresh directory; resume checks provenance; inspect writes nothing.')
    parser.add_argument('--stage', choices=('search', 'test', 'all'), default='all')
    parser.add_argument('--tests', nargs='+', choices=('all', 'repetition', 'loao', 'ablation', 'stability',
                                                     'delay', 'no_delay'), default=['all'])
    parser.add_argument('--backend', choices=('scipy', 'torch'), default='scipy',
                        help='Phase2 fitting supports scipy only; torch is a historical option.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--samples', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--st-start', type=int, default=8)
    parser.add_argument('--st-max', type=int, default=24)
    parser.add_argument('--temporal-start', type=int, default=4)
    parser.add_argument('--spatial-start', type=int, default=4)
    parser.add_argument('--temporal-max', type=int, default=8)
    parser.add_argument('--spatial-max', type=int, default=8)
    parser.add_argument('--ceiling', type=float, default=0.99)
    parser.add_argument('--min-gain', type=float, default=0.005)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--search-restarts', type=int, default=2)
    parser.add_argument('--search-iterations', type=int, default=20)
    parser.add_argument('--search-delay-steps', type=int, default=40)
    parser.add_argument('--final-restarts', type=int, default=5)
    parser.add_argument('--final-iterations', type=int, default=40)
    parser.add_argument('--final-delay-steps', type=int, default=80)
    parser.add_argument('--delay-bound', type=float, default=0.15)
    parser.add_argument('--delay-lr', type=float, default=0.5,
                        help='Historical compatibility only; unused by phase2 nonlinear least squares.')
    parser.add_argument('--delay-bounds', type=float, nargs='+', default=[0.10, 0.15, 0.20, 0.25])
    parser.add_argument('--stability-seeds', type=int, nargs='+', default=[41, 42, 43])
    parser.add_argument('--stability-splits', type=int, nargs='+', default=[41, 42, 43])
    return parser.parse_args(argv)


def run(args):
    """Execute explicit new/resume/inspect behavior for one FADA result directory.

    args comes from parse_args. New requires an empty/new output directory;
    resume requires a saved configuration and revalidates provenance; inspect
    prints saved selection/search/effective records without writing or fitting.
    Other operations prepare targets/spectra, run selected stages, and return
    the output Path. Changed source or configuration requires a fresh directory.
    """
    output = args.output
    print(f'Operation: {args.operation}; results: {output}', flush=True)
    if args.operation == 'inspect':
        if not output.is_dir():
            raise FileNotFoundError(f'No FADA run at {output}. Select operation="new" to compute it.')
        configuration = json.loads((output / 'configuration.json').read_text())
        print(f"Saved model: {configuration['model']}; dataset: {configuration['dataset']}; "
              f"readout: {configuration['readout']['id']}")
        for stage, filename in [('search', 'selection.json'), ('refinement', 'selected.npz'),
                                ('repetition', 'repetition_projection.npz'), ('loao', 'loao_actions.csv'),
                                ('ablation', 'ablation_actions.csv'), ('stability', 'stability.csv')]:
            print(f"{stage}: {'complete' if (output / filename).is_file() else 'missing'}")
        for bound in [0., *configuration['delay_bounds']]:
            name = f'delay_{bound:.2f}_summary.csv'
            print(f"delay {bound:g}: {'complete' if (output / name).is_file() else 'missing'}")
        return output
    if args.model != 'st':
        raise NotImplementedError('Phase2 FADA supports ST only. Use the original revision for SBT runs.')
    if args.backend != 'scipy' or args.device != 'cpu':
        raise ValueError('Phase2 FADA supports only the SciPy CPU backend.')
    if args.operation == 'new':
        output.mkdir(parents=True, exist_ok=False)
    elif args.operation == 'resume':
        if not (output / 'configuration.json').is_file():
            raise FileNotFoundError(f'Cannot resume: missing {output / "configuration.json"}')
    else:
        raise ValueError(f'Unknown operation: {args.operation}')
    if args.stage == 'test' and not (output / 'selection.json').is_file():
        raise FileNotFoundError('The test stage requires a completed search in this output directory.')
    target, metadata, joints = load_targets(args, output)
    discovery = metadata.split.eq('discovery').to_numpy()
    pad = int(np.ceil(max(args.delay_bound, *args.delay_bounds) * args.samples))
    x, mean, energy = prepare_spectra(target, discovery, pad)
    pd.DataFrame(dict(k=np.arange(len(energy)), cumulative_energy=energy)).to_csv(
        output / 'fourier_energy.csv', index=False)
    engine = FADA(args.samples + 2 * pad, x.shape[-1] - 1, args.delay_bound * args.samples,
                  iterations=args.search_iterations, delay_steps=args.search_delay_steps,
                  workers=args.workers, backend=args.backend, device=args.device, delay_lr=args.delay_lr,
                  algorithm=fada.ALGORITHM)
    effective = dict(main_split='seeded trial-group split (60/20/20 nominal)',
                     split_seed=42, algorithm=fada.ALGORITHM, spectra='uncentered',
                     split_counts=metadata.split.value_counts().to_dict(), optimization_seed=args.seed,
                     stability_seeds=args.stability_seeds, stability_splits=args.stability_splits,
                     phase_samples=args.samples, pad=pad, n_time=engine.n_time, k=engine.k,
                     requested_energy=0.995, achieved_energy=float(energy[engine.k]),
                     frequency_limit=min(80, (engine.n_time - 1) // 2),
                     frequency_limit_reached=engine.k == min(80, (engine.n_time - 1) // 2),
                     backend=args.backend, device=args.device, tolerance=engine.tolerance,
                     delay_budget_unit='least-squares evaluations',
                     search_restarts=args.search_restarts, search_iterations=args.search_iterations,
                     search_delay_steps=args.search_delay_steps, final_restarts=args.final_restarts,
                     final_iterations=args.final_iterations, final_delay_steps=args.final_delay_steps)
    (output / 'effective.json').write_text(json.dumps(effective, indent=2))
    print(f"Fixed main split: {effective['split_counts']}; optimization seed: {args.seed}")
    print(f"Fourier k={engine.k}; energy={effective['achieved_energy']:.4%} (requested 99.5%); "
          f"limit reached={effective['frequency_limit_reached']}; padded samples={engine.n_time}")
    print(f"Padding={pad} per end includes every configured control delay, even for unselected controls.")
    print(f"{args.backend}: search/final delay budgets {args.search_delay_steps}/{args.final_delay_steps} "
          f"{effective['delay_budget_unit']}; restarts {args.search_restarts}/{args.final_restarts}")
    print(f"ST orders: {args.st_start}..{args.st_max}")
    if args.stage in ('search', 'all'):
        order, warm = search_orders(args, output, target, metadata, x, mean, engine, pad)
    else:
        order = tuple(json.loads((output / 'selection.json').read_text())['order'])
        if not (output / f'search_{"_".join(map(str, order))}.npz').is_file():
            raise FileNotFoundError('The selected search checkpoint is missing; resume the search stage first.')
        warm = fit_checkpoint(output / f'search_{"_".join(map(str, order))}.npz', engine, x[discovery],
                              order, args.search_restarts, args.seed)
    if args.stage in ('test', 'all'):
        engine = replace(engine, iterations=args.final_iterations, delay_steps=args.final_delay_steps)
        selected = fit_checkpoint(output / 'selected.npz', engine, x[discovery], order,
                                  args.final_restarts, args.seed, warm)
        scientific_tests(args, output, target, metadata, joints, x, mean, engine, pad, order, selected)
    print(f'Results: {output}', flush=True)
    return output


if __name__ == '__main__':
    run(parse_args())
