import argparse
import json
from pathlib import Path

from .io import read_records, write_jsonl, write_tsv
from .metrics import METRICS, THRESHOLDS, score, summarize


def main():
    parser = argparse.ArgumentParser(description='Evaluate PoV event semantics and soundscape.')
    parser.add_argument('--data-root', type=Path, default=Path('data/pov/semantics'))
    parser.add_argument('--pred-dir', type=Path, help='WAV files named <vid>.wav; defaults to released GT audio.')
    parser.add_argument('--metrics', nargs='+', choices=['all', *METRICS], default=['all'])
    parser.add_argument('--sample', nargs='+', help='Exact video IDs; omit to evaluate every selected clip.')
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('outputs/evaluation'))
    args = parser.parse_args()
    metrics = list(METRICS) if 'all' in args.metrics else list(dict.fromkeys(args.metrics))
    records = read_records(args.data_root, metrics, args.pred_dir, args.sample)
    taxonomy = json.loads((Path(__file__).parent / 'assets/taxonomy.json').read_text())
    config = json.loads(args.model_config.read_text())
    needed = {'soundscape'} if metrics == ['soundscape'] else {'semantic'}
    if 'semantic_multi' in metrics:
        needed.add('separate')
    if 'soundscape' in metrics:
        needed.add('soundscape')
    config = {name: config[name] for name in needed if name in config}
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Output directory is not empty; choose another --output.')
    output.mkdir(parents=True, exist_ok=True)
    failures = [{'metric': row['metric'], 'vid': row['vid'], 'error': f'Missing {key}: {row[key]}'}
                for row in records for key in ('audio', 'video') if not Path(row[key]).is_file()]
    results = []
    try:
        if not failures:
            from .inference import infer
            infer(records, output / 'audio', config, args.seed)
            results = [score(record, taxonomy['equivalents']) for record in records]
    except Exception as error:
        failures.append({'metric': 'inference', 'vid': '', 'error': str(error)})
    write_jsonl(output / 'observations.jsonl', records)
    run = {'data_root': str(args.data_root.resolve()), 'pred_dir': str(args.pred_dir.resolve()) if args.pred_dir else 'GT',
           'metrics': metrics, 'seed': args.seed, 'thresholds': THRESHOLDS,
           'selected_clips': len(records), 'complete': not failures}
    (output / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    if failures:
        write_tsv(output / 'failures.tsv', failures)
        raise SystemExit(f'Evaluation incomplete; see {output / "failures.tsv"}. No aggregate reported.')
    write_tsv(output / 'per_clip.tsv', [{key: row[key] for key in ('metric', 'vid', 'score')} for row in results])
    write_tsv(output / 'per_source.tsv', [{'metric': row['metric'], 'vid': row['vid'], **source}
                                        for row in results for source in row['sources']])
    summary = summarize(results)
    write_tsv(output / 'summary.tsv', summary)
    for row in summary:
        print(f'{row["metric"]}: {row["percent"]:.3f}% ({row["clips"]} clips)')


if __name__ == '__main__':
    main()
