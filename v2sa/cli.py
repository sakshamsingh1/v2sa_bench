import argparse
import json
from pathlib import Path

from .io import read_records, write_jsonl, write_tsv
from .metrics import METRICS, THRESHOLDS, dimension, score, summarize


def main(track='pov'):
    supported = {m: task for m, task in METRICS.items() if track == 'pov' or dimension(m) == 'semantics'}
    parser = argparse.ArgumentParser(description=f'Evaluate {track} audio.')
    parser.add_argument('--data-root', type=Path, default=Path(f'data/{track}/semantics'))
    parser.add_argument('--pred-dir', type=Path, help='WAV files named <vid>.wav; defaults to released GT audio.')
    parser.add_argument('--metrics', nargs='+', choices=['all', *supported], default=['all'])
    parser.add_argument('--dimension', choices=['semantics', 'temporal', 'spatial', 'acoustics', 'perceptual_quality'], help='Defaults to the data-root dimension, or all available dimensions for a PoV root.')
    parser.add_argument('--sample', nargs='+', action='extend', help='Exact video IDs; repeat --sample=ID for IDs beginning with a dash.')
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('outputs/evaluation'))
    args = parser.parse_args()
    group = args.dimension or (args.data_root.name if args.data_root.name in {'semantics', 'temporal', 'spatial', 'acoustics', 'perceptual_quality'} else None)
    metrics = [m for m in supported if group is None or dimension(m) == group] if 'all' in args.metrics else list(dict.fromkeys(args.metrics))
    if group is None and 'all' in args.metrics and not (args.data_root / 'metadata').is_dir():
        metrics = [m for m in metrics if (args.data_root / dimension(m) / 'metadata' / f'{METRICS[m]}.tsv').is_file()]
    if group and any(dimension(m) != group for m in metrics):
        parser.error('Selected metrics conflict with --dimension/data-root.')
    if not metrics:
        parser.error('No supported metrics for this track and data root.')
    records = read_records(args.data_root, metrics, args.pred_dir, args.sample, track=track)
    taxonomy = json.loads((Path(__file__).parent / 'assets/taxonomy.json').read_text())
    config = json.loads(args.model_config.read_text())
    needed = {'semantic'} if any(m not in {'soundscape', 'perceptual_quality'} for m in metrics) else set()
    if any(m in metrics for m in ('semantic_multi', 'spatial_multi')) or any(m.startswith('temporal_') for m in metrics):
        needed.add('separate')
    if any(m.startswith('temporal_') for m in metrics):
        needed.add('temporal')
    if 'soundscape' in metrics:
        needed.add('soundscape')
    if 'acoustics_reverb' in metrics:
        needed.add('reverb')
    if 'perceptual_quality' in metrics:
        needed.add('quality')
    config = {name: config[name] for name in needed if name in config}
    if track == '360' and 'soundscape' in metrics:
        config.setdefault('soundscape', {})['track'] = track
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Output directory is not empty; choose another --output.')
    output.mkdir(parents=True, exist_ok=True)
    failures = [{'metric': row['metric'], 'vid': row['vid'], 'error': f'Missing {key}: {row[key]}'}
                for row in records for key in ('audio', 'video') if not Path(row[key]).is_file()]
    failures += [{'metric': row['metric'], 'vid': row['vid'], 'error': f'Missing source masks: {source["mask"]}'}
                 for row in records for source in row['sources']
                 if 'mask' in source and not Path(source['mask']).is_file()]
    results = []
    try:
        if not failures:
            from .inference import infer
            infer(records, output / 'audio', config, args.seed)
            results = [score(record, taxonomy['equivalents']) for record in records]
    except Exception as error:
        failures.append({'metric': 'inference', 'vid': '', 'error': str(error)})
    write_jsonl(output / 'observations.jsonl', records)
    run = {'track': track, 'data_root': str(args.data_root.resolve()), 'pred_dir': str(args.pred_dir.resolve()) if args.pred_dir else 'GT',
           'metrics': metrics, 'seed': args.seed, 'thresholds': THRESHOLDS,
           'selected_clips': len(records), 'complete': not failures, 'model_config': config}
    (output / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    if failures:
        write_tsv(output / 'failures.tsv', failures)
        raise SystemExit(f'Evaluation incomplete; see {output / "failures.tsv"}. No aggregate reported.')
    write_tsv(output / 'per_clip.tsv', [{key: row[key] for key in ('metric', 'vid', 'score')} for row in results])
    write_tsv(output / 'per_source.tsv', [{'metric': row['metric'], 'vid': row['vid'], **source}
                                        for row in results for source in row['sources']])
    write_tsv(output / 'per_pair.tsv', [{'metric': row['metric'], 'vid': row['vid'], **pair}
                                      for row in results for pair in row.get('pairs', [])])
    write_tsv(output / 'per_transition.tsv', [{'metric': row['metric'], 'vid': row['vid'], **step}
                                            for row in results for step in row.get('transitions', [])])
    summary = summarize(results)
    write_tsv(output / 'summary.tsv', summary)
    for row in summary:
        value = f'{row["score"]:.6f} PQ' if row['metric'] == 'perceptual_quality' else f'{row["percent"]:.3f}%'
        print(f'{row["metric"]}: {value} ({row["clips"]} clips)')


if __name__ == '__main__':
    main()
