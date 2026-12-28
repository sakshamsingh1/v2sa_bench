"""Cached, one-sample Gradio viewer for three semantic evaluation tasks."""
import argparse
import copy
import csv
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
TASKS = {'single_source': 'Single-source', 'multi_source': 'Multi-source', 'soundscape': 'Soundscape'}
SCENES = ['airport', 'bus', 'metro', 'metro_station', 'park', 'public_square',
          'shopping_mall', 'street_pedestrian', 'street_traffic', 'tram']
DEFAULTS = {'single_source': '4Vq6WDtxTt4_63.029_68.628', 'multi_source': '1KdG964N84w_60_65'}

# Each channel is drawn separately, but one native audio element plays the full file.
PLAYER_JS = """
const audio = element.querySelector('audio');
if (audio) {
  const panel = element.closest('.sem-panel');
  const main = () => panel?.querySelector('audio[data-sync]');
  const video = () => panel?.querySelector('video');
  const seekVideo = () => {
    const v = video();
    if (audio.hasAttribute('data-sync') && v && Number.isFinite(v.duration)
        && Math.abs(v.currentTime-audio.currentTime) > .15) v.currentTime = audio.currentTime;
  };
  audio.addEventListener('timeupdate', () => {
    const x = Number.isFinite(audio.duration) && audio.duration ? 800*audio.currentTime/audio.duration : 0;
    element.querySelectorAll('.playhead').forEach(line => { line.setAttribute('x1',x); line.setAttribute('x2',x); });
  });
  element.querySelectorAll('[data-waveform]').forEach(wave => wave.addEventListener('click', event => {
    if (!Number.isFinite(audio.duration)) return;
    const box = wave.getBoundingClientRect();
    audio.currentTime = Math.max(0, Math.min(1, (event.clientX-box.left)/box.width))*audio.duration;
    seekVideo();
  }));
  if (audio.hasAttribute('data-sync') && panel) {
    const bindVideo = () => {
      const v = video();
      if (!v) return;
      v.muted = true; v.defaultMuted = true;
      if (v.dataset.semanticSync) return;
      v.dataset.semanticSync = 'true';
      v.addEventListener('volumechange', () => { if (!v.muted) v.muted = true; });
      v.addEventListener('play', () => { const a=main(); if(a?.paused) a.play().catch(()=>{}); });
      v.addEventListener('pause', () => { const a=main(); if(a && !a.paused) a.pause(); });
      v.addEventListener('seeked', () => { const a=main(); if(a && Math.abs(a.currentTime-v.currentTime)>.15) a.currentTime=v.currentTime; });
    };
    bindVideo();
    if (!panel.semanticObserver) {
      panel.semanticObserver = new MutationObserver(bindVideo);
      panel.semanticObserver.observe(panel, {childList:true, subtree:true});
    }
    audio.addEventListener('play', () => { seekVideo(); const v=video(); if(v?.paused) v.play().catch(()=>{}); });
    audio.addEventListener('pause', () => { const v=video(); if(v && !v.paused) v.pause(); });
    audio.addEventListener('seeked', seekVideo);
    element.querySelector('button').addEventListener('click', () => {
      if (audio.paused) audio.play().catch(()=>{}); else audio.pause();
    });
  }
}
"""


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def audio_view(path, sync=False):
    import numpy as np
    import soundfile as sf
    samples, rate = sf.read(path, always_2d=True, dtype='float32')
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError('Audio must contain finite samples.')
    count = samples.shape[1]
    names = ['Mono'] if count == 1 else ['Left', 'Right'] if count == 2 else [f'Channel {i+1}' for i in range(count)]
    peak = max(float(np.abs(samples).max()), 1e-6)
    rows = []
    for index, name in enumerate(names):
        chunks = np.array_split(samples[:, index], min(800, len(samples)))
        bars = []
        for i, chunk in enumerate(chunks):
            x = (i + .5) * 800 / len(chunks)
            bars.append(f'M{x:.1f},{30-27*float(chunk.max())/peak:.1f}V{30-27*float(chunk.min())/peak:.1f}')
        rows.append(f'<div style="font-size:12px;opacity:.75">{name}</div>'
                    '<svg data-waveform viewBox="0 0 800 60" preserveAspectRatio="none" '
                    f'style="width:100%;height:60px;cursor:crosshair" role="img" aria-label="{name} waveform">'
                    '<path d="M0,30H800" stroke="#b7c5d6" opacity=".5"/>'
                    f'<path d="{"".join(bars)}" fill="none" stroke="#477eb4" stroke-width="1"/>'
                    '<line class="playhead" x1="0" x2="0" y1="0" y2="60" stroke="#e78345" stroke-width="2"/></svg>')
    url = '/gradio_api/file=' + quote(str(Path(path).resolve()), safe='/')
    return (''.join(rows) + f'<audio {"data-sync" if sync else ""} controls preload="metadata" '
            f'style="width:100%" src="{html.escape(url, quote=True)}"></audio>'
            f'<div style="font-size:12px;opacity:.7">{count} channel{"s" if count != 1 else ""} · {len(samples)/rate:.1f} s</div>'
            + ('<button type="button" style="margin-top:8px;padding:8px 14px;border:1px solid #9aa8b5;border-radius:8px">Play / pause with video</button>' if sync else ''))


class SemanticDemo:
    def __init__(self, data_root, model_config, cache_dir, sample=None, seed=42, task='multi_source'):
        self.task = task
        self.data_root = Path(data_root).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.taxonomy = json.loads((ROOT / 'v2sa/assets/taxonomy.json').read_text())
        settings = json.loads(Path(model_config).read_text()) if model_config else {}
        needed = ['soundscape'] if task == 'soundscape' else ['semantic', 'separate'] if task == 'multi_source' else ['semantic']
        self.config = {key: settings[key] for key in needed if key in settings}
        # UI-only edits do not invalidate model predictions.
        self.version = {name: digest(ROOT / name) for name in
                        ('v2sa/models.py', 'v2sa/inference.py', 'v2sa/metrics.py', 'v2sa/assets/taxonomy.json')}
        with (self.data_root / 'metadata' / f'{task}.tsv').open(newline='') as handle:
            rows = list(csv.DictReader(handle, delimiter='\t', quoting=csv.QUOTE_NONE))
        sample = sample or DEFAULTS.get(task)
        found = [row for row in rows if row['vid'] == sample] if sample else [row for row in rows if row['scene'] == 'metro_station'][:1]
        if len(found) != 1:
            raise ValueError(f'Expected one selected {task} entry for {sample}.')
        self.default = found[0]
        self.video = self.data_root / 'media/videos' / f'{self.default["vid"]}.mp4'
        self.audio = self.data_root / 'media/audios/gt' / f'{self.default["vid"]}.wav'
        self.labels = [self.default['scene']] if task == 'soundscape' else json.loads(self.default['sem_class'])
        if not self.video.is_file() or not self.audio.is_file():
            raise FileNotFoundError('Default video/audio is missing.')

    def evaluate(self, video, audio, labels):
        from v2sa.inference import infer
        from v2sa.metrics import score
        import soundfile as sf
        if not video or not audio:
            raise ValueError('Provide both a video and the audio to evaluate.')
        choices = SCENES if self.task == 'soundscape' else self.taxonomy['vocabulary']
        if not labels or len(labels) != len(set(labels)) or set(labels) - set(choices):
            raise ValueError('Select valid, distinct expected labels.')
        if self.task != 'multi_source' and len(labels) != 1:
            raise ValueError('Select exactly one expected label.')
        if self.task == 'multi_source' and len(labels) < 2:
            raise ValueError('Select at least two expected sources.')
        identity = {'task': self.task, 'video': digest(video), 'audio': digest(audio), 'labels': labels,
                    'config': self.config, 'seed': self.seed, 'code': self.version}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = self.cache_dir / key
        saved = directory / 'result.json'
        if saved.is_file():
            return json.loads(saved.read_text()), True
        directory.mkdir(parents=True, exist_ok=True)
        record = {'vid': self.default['vid'] if digest(video) == digest(self.video) else identity['video'][:16],
                  'metric': {'single_source': 'semantic_single', 'multi_source': 'semantic_multi', 'soundscape': 'soundscape'}[self.task],
                  'audio_format': 'mono' if sf.info(audio).channels == 1 else f'{sf.info(audio).channels}ch',
                  'video': str(Path(video).resolve()), 'audio': str(Path(audio).resolve()),
                  'sources': [] if self.task == 'soundscape' else [{'id': str(i), 'label': label} for i, label in enumerate(labels)]}
        if self.task == 'soundscape':
            record['scene'] = labels[0]
        observations = [copy.deepcopy(record)]
        infer(observations, directory / 'audio', self.config, self.seed)
        result = score(observations[0], self.taxonomy['equivalents'])
        data = {'identity': identity, 'observation': observations[0], 'result': result, 'cache_key': key}
        temporary = saved.with_suffix('.tmp')
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
        temporary.replace(saved)
        for pattern in ('*-request.json', '*-response.json'):
            for path in (directory / 'audio').glob(pattern):
                path.unlink()
        return data, False


def prediction_table(predictions, accepted, top_k=5):
    rows = []
    for rank, label in enumerate(predictions[:5], 1):
        match = label in accepted and rank <= top_k
        name = html.escape(label)
        shade = 'background:var(--background-fill-secondary)' if top_k == 3 and rank <= 3 else ''
        rows.append(f'<tr style="{shade}"><td>{rank}</td><td>{"<strong>"+name+"</strong>" if match else name}</td>'
                    f'<td>{"✓" if match else ""}</td></tr>')
    return ('<table style="width:100%;text-align:left"><thead><tr><th>Rank</th><th>Prediction</th>'
            '<th>Match</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')


def run_sample(engine, video, audio, labels):
    data, cached = engine.evaluate(video, audio, labels)
    result = data['result']
    if engine.task == 'soundscape':
        detail = f'**{"Match" if result["score"] else "Miss"}** · Expected scene must appear in the top three.'
    else:
        hits = sum(source['semantic'] for source in result['sources'])
        detail = f'**{hits}/{len(result["sources"])} sources matched** · Target or accepted equivalent in the top five; averaged across sources.'
    return f'### Score: {result["score"]:.3f}\n{detail} · {"Cached" if cached else "Fresh"}.', data


def build_tab(engine, gr):
    with gr.Column(elem_classes=['sem-panel']):
        with gr.Row():
            video = gr.Video(value=str(engine.video), label='Video · muted', sources=['upload'], height=300)
            with gr.Column():
                gr.Markdown('### Evaluated audio')
                preview = gr.HTML(audio_view(engine.audio, sync=True), js_on_load=PLAYER_JS)
                upload = gr.UploadButton('Replace audio', file_types=['audio'], type='filepath')
                audio = gr.State(str(engine.audio))
        labels = gr.Textbox(value=', '.join(engine.labels),
                            label='Expected scene' if engine.task == 'soundscape' else 'Expected sources (sem_class)',
                            info='Comma-separated labels. Update them for a new video; retain them when replacing only the soundtrack.')
        with gr.Row():
            evaluate = gr.Button('Evaluate', variant='primary')
            reset = gr.Button('Restore GT example')
        summary = gr.Markdown()
        state = gr.State(None)

        def run(v, a, expected):
            try:
                return run_sample(engine, v, a, [label.strip() for label in expected.split(',') if label.strip()])
            except Exception as error:
                raise gr.Error(str(error)) from error

        @gr.render(inputs=state)
        def show_result(data):
            if not data:
                return
            obs = data['observation']
            if engine.task == 'soundscape':
                gr.HTML(prediction_table(obs['scene_predictions'], {obs['scene']}, 3))
                gr.Markdown('The shaded top three determine the score. ' + html.escape(obs.get('scene_reason', '')))
                return
            for source, result in zip(obs['sources'], data['result']['sources']):
                gr.Markdown(f'### {html.escape(source["label"])} · {"Match" if result["semantic"] else "Miss"}')
                with gr.Row():
                    if engine.task == 'multi_source':
                        gr.HTML(audio_view(source['source_audio']), js_on_load=PLAYER_JS)
                    accepted = set(engine.taxonomy['equivalents'].get(source['label'], [])) | {source['label']}
                    gr.HTML(prediction_table(source['pred_classes'], accepted))
                gr.Markdown('Accepted labels: ' + ', '.join(html.escape(label) for label in sorted(accepted)))

        inputs = [video, audio, labels]
        evaluate.click(run, inputs, [summary, state], concurrency_limit=1, concurrency_id='evaluation', api_name=engine.task)
        def initial():
            return run(str(engine.video), str(engine.audio), ', '.join(engine.labels))
        # Defaults are cached during startup, so opening tabs never launches all models.
        engine.initial_callback = (initial, [summary, state])
        upload.upload(lambda path: (path, audio_view(path, sync=True), '', None), upload, [audio, preview, summary, state],
                      api_name=f'upload_{engine.task}')
        video.upload(lambda: ('', None), outputs=[summary, state])
        labels.input(lambda: ('', None), outputs=[summary, state])
        reset.click(lambda: (str(engine.video), str(engine.audio), ', '.join(engine.labels), audio_view(engine.audio, sync=True)),
                    outputs=[video, audio, labels, preview]).then(initial, outputs=[summary, state],
                    concurrency_limit=1, concurrency_id='evaluation')


def build_app(engines):
    import gradio as gr
    with gr.Blocks(title='V2SA-Bench · Semantics') as app:
        gr.Markdown('# Semantic alignment\nInspect sound sources or the acoustic scene. Video previews are muted; audio channels play together.')
        with gr.Tabs():
            for task, engine in engines.items():
                with gr.Tab(TASKS[task]):
                    build_tab(engine, gr)
        for engine in engines.values():
            callback, outputs = engine.initial_callback
            app.load(callback, outputs=outputs, concurrency_limit=1, concurrency_id='evaluation')
    return app


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/pov/semantics'))
    parser.add_argument('--model-config', type=Path)
    parser.add_argument('--cache-dir', type=Path, default=Path('outputs/demo'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7860)
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ['GRADIO_TEMP_DIR'] = str(args.cache_dir.resolve() / 'uploads')
    engines = {task: SemanticDemo(args.data_root, args.model_config, args.cache_dir, seed=args.seed, task=task) for task in TASKS}
    for task, engine in engines.items():
        data, cached = engine.evaluate(str(engine.video), str(engine.audio), engine.labels)
        print(f'{task}: score={data["result"]["score"]:.3f}, cached={cached}', flush=True)
    allowed = [str(args.cache_dir.resolve())] + [str(p) for engine in engines.values() for p in (engine.video, engine.audio)]
    build_app(engines).queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=False, allowed_paths=allowed)


if __name__ == '__main__':
    main()
