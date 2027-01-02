"""Source-aware evaluation, grouped by dimension and sub-dimension."""
import argparse
import copy
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from v2sa.metrics import SCENES as TRACK_SCENES

ROOT = Path(__file__).resolve().parent
TASKS = {'single_source': 'Single-source', 'multi_source': 'Multi-source', 'soundscape': 'Soundscape'}
PAGES = {'semantics': TASKS, 'temporal': {'multi_source': 'Multi-source', 'sustained': 'Sustained', 'transient': 'Transient'},
         'spatial': {'single_moving': 'Moving', 'single_static': 'Static', 'multi_source': 'Multi-source', 'depth_loudness': 'Depth–loudness'},
         'acoustics': {'reverberation': 'Reverberation'},
         'perceptual_quality': {'quality': 'Production quality'}}
METRIC_NAMES = {'semantics': {'single_source': 'semantic_single', 'multi_source': 'semantic_multi', 'soundscape': 'soundscape'},
                'temporal': {'sustained': 'temporal_sustained', 'transient': 'temporal_transient', 'multi_source': 'temporal_multi'},
                'spatial': {'single_static': 'spatial_static', 'single_moving': 'spatial_moving', 'multi_source': 'spatial_multi', 'depth_loudness': 'spatial_depth'},
                'acoustics': {'reverberation': 'acoustics_reverb'},
                'perceptual_quality': {'quality': 'perceptual_quality'}}
SCENES = TRACK_SCENES['pov']
FOA_DEFAULTS = {'single_source': 'KVvDejzzQjM-232.0_242.0',
                'multi_source': '-3GumCmyAIk_210',
                'soundscape': '0FB9jMXMP8A_120.0_130.0'}
DEFAULTS = {'single_source': '4Vq6WDtxTt4_63.029_68.628', 'multi_source': '1KdG964N84w_60_65'}

TEMPORAL_DEFAULTS = {'transient': 'PsqjkpjJ0K0_00021000_00038602',
                     'multi_source': '1xWqVxZNf1Q_115.27'}

SPATIAL_DEFAULTS = {'multi_source': '000431', 'single_static': 'yhFN_xVmNsI_525__pov0',
                    'single_moving': 'JUN314mwb90_117__move1', 'depth_loudness': 'magallanes0308_04_22'}
REVERB_DEFAULTS = {'High reverberation': 'U7ZSfYDZoCo_153.987_158.892', 'Dry speech': 'pnYCfxGljcU_296.760_300.000'}
QUALITY_DEFAULTS = {'Higher PQ': '-VRA-PoenD8_102.862_111.661', 'Lower PQ': '-vHBQ7ps8aA_60.248_69.048'}

# Each channel is drawn separately, but one native audio element plays the full file.
SPATIAL_JS = """
const root = element.querySelector('[data-spatial-view]');
if (root) {
  const trace=JSON.parse(root.dataset.trace), video=root.querySelector('video');
  const panels=[...root.querySelectorAll('[data-audio-track]')];
  const buttons=[...root.querySelectorAll('[data-listen]')];
  const seek=root.querySelector('[data-spatial-seek]'), chart=root.querySelector('[data-position-timeline]');
  const overlay=root.querySelector('[data-spatial-overlay]');
  const colors=['#277da8','#df8c36','#5c9e60','#9565ac'];
  const controller=new AbortController();
  const listen=(node,event,fn)=>node.addEventListener(event,fn,{signal:controller.signal});
  const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const active=(items,t)=>items.find(w=>w.start<=t&&t<w.end)||(t>=trace.duration?items.at(-1):null);
  const region=x=>x==null?'unavailable':x<trace.left_end?'left':x<trace.center_end?'center':'right';
  function sampleAt(frames,t){
    let i=-1;for(let j=0;j<frames.length&&frames[j][0]<=t;j++)i=j;
    if(i<0||frames[i][1]==null||t-frames[i][0]>.4)return null;
    const a=frames[i],b=frames[i+1];
    if(!b||b[1]==null||b[0]-a[0]>.4)return a;
    const f=(t-a[0])/(b[0]-a[0]);return [t,...a.slice(1).map((x,k)=>x+(b[k+1]-x)*f)];
  }
  let selected=0, audio=panels[0].querySelector('audio'), lastDraw=-1;
  const playButton=root.querySelector('[data-spatial-play]');
  function draw(t,force=false){
    if(!force&&Math.abs(t-lastDraw)<.025)return;
    lastDraw=t;
    seek.value=t;
    root.querySelector('[data-spatial-time]').textContent=`${t.toFixed(1)} / ${trace.duration.toFixed(1)} s`;
    playButton.textContent=audio.paused?'Play':'Pause';
    playButton.setAttribute('aria-pressed',String(!audio.paused));
    panels[selected].querySelectorAll('.playhead').forEach(line=>{
      const x=800*t/Math.max(.001,trace.duration);line.setAttribute('x1',x);line.setAttribute('x2',x);
    });
    trace.sources.forEach((s,i)=>{
      const row=root.querySelector(`[data-source-position="${i}"]`), w=active(s.windows,t);
      if(!row)return;
      row.style.opacity=selected===0||selected===i+1?'1':'.4';
      const gt=sampleAt(s.frames,t), energy=sampleAt(s.energy,t);
      const map=row.querySelector('[data-energy-map]');
      map.querySelectorAll('[data-energy-bin]').forEach((bar,k)=>{
        const position=(k+.5)/50,center=energy?Math.max(0,Math.min(1,energy[1])):0;
        const height=energy?42*energy[2]*Math.exp(-.5*((position-center)/.07)**2):0;
        bar.setAttribute('y',50-height);bar.setAttribute('height',height);
        bar.setAttribute('fill-opacity',.35+.65*height/42);
      });
      const marker=map.querySelector('[data-gt-line]');
      if(marker){marker.hidden=!gt;marker.style.display=gt?'':'none';if(gt){marker.setAttribute('x1',400*gt[1]);marker.setAttribute('x2',400*gt[1]);}}
      row.querySelector('[data-location-caption]').textContent=trace.metric==='spatial_multi'
        ?`Audio: ${region(energy?.[1])}${energy&&(energy[1]<0||energy[1]>1)?' (off-screen)':''}`
        :`Live GT: ${region(gt?.[1])} · Audio: ${region(energy?.[1])}${energy&&(energy[1]<0||energy[1]>1)?' (off-screen)':''}`;
    });
    const current=root.querySelector('[data-spatial-current]');
    if(current&&trace.metric==='spatial_depth'){
      const mid=i=>(i+Math.min(i+1,trace.duration))/2;
      const step=(trace.transitions||[]).find(s=>t>=mid(s.start)&&t<mid(s.end));
      current.textContent=step
        ? `Windows ${step.start}–${step.start+1} → ${step.end}–${step.end+1} s · ${step.aligned?'Aligned':'Mismatch'}${step.end-step.start>1?' · Across missing depth':''}${trace.semantic===false?' · Semantic miss':''}`
        : 'No scored transition at this time';
    }else if(current&&trace.metric!=='spatial_multi'&&trace.sources.length){
      const w=active(trace.sources[0].windows,t);
      if(w){
        const same=w.visual_lcr!=null&&w.audio_lcr!=null&&w.visual_lcr===w.audio_lcr;
        current.textContent=trace.metric==='spatial_moving'
          ? `Scored ${w.start.toFixed(0)}–${w.end.toFixed(1)} s · ${w.scored?(same?'Location match':'Location mismatch'):'Not scored'}${trace.sources[0].semantic===false?' · Semantic miss':''}`
          :'One-second preview · score uses the whole clip';
      }
    }
    if(chart){
      const x=80+690*t/trace.duration, cursor=chart.querySelector('[data-position-cursor]');
      cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);
      const w=active(trace.sources[0].windows,t),band=chart.querySelector('[data-active-window]');
      if(w){band.setAttribute('x',80+690*w.start/trace.duration);band.setAttribute('width',690*(w.end-w.start)/trace.duration);}
    }
    const r=video.getBoundingClientRect(),host=video.parentElement.getBoundingClientRect();
    const ratio=video.videoWidth&&video.videoHeight?video.videoWidth/video.videoHeight:r.width/Math.max(1,r.height);
    const width=Math.min(r.width,r.height*ratio),height=width/ratio;
    Object.assign(overlay.style,{left:`${r.left-host.left+(r.width-width)/2}px`,top:`${r.top-host.top+(r.height-height)/2}px`,width:`${width}px`,height:`${height}px`});
    overlay.innerHTML=trace.sources.map((s,i)=>{
      const f=sampleAt(s.frames,t);if(!f)return '';
      const opacity=selected===0||selected===i+1?1:.35;
      return `<span class="vsp-gt-overlay" style="left:${100*f[1]}%;opacity:${opacity};--source-color:${colors[i%colors.length]}"><span style="top:${100*f[2]}%">GT · ${esc(s.label)}</span></span>`;
    }).join('');
  }
  function jump(time){
    const t=Math.max(0,Math.min(trace.duration,time));
    audio.currentTime=t;video.currentTime=t;draw(t,true);
  }
  function pause(){audio.pause();video.pause();draw(Math.min(trace.duration,audio.currentTime),true);}
  listen(playButton,'click',()=>{
    if(audio.paused){if(audio.currentTime>=trace.duration-.02)jump(0);audio.play().catch(()=>{});}else pause();
  });
  listen(seek,'input',()=>jump(Number(seek.value)));
  listen(root.querySelector('[data-spatial-volume]'),'input',e=>{panels.forEach(p=>{p.querySelector('audio').volume=Number(e.target.value);});});
  listen(root.querySelector('[data-spatial-fullscreen]'),'click',()=>{const host=video.parentElement;if(host.requestFullscreen)host.requestFullscreen().catch(()=>{});});
  buttons.forEach(button=>listen(button,'click',()=>{
    const index=Number(button.dataset.listen);if(index===selected)return;
    const t=audio.currentTime,playing=!audio.paused;
    audio.pause();selected=index;audio=panels[index].querySelector('audio');
    panels.forEach((panel,i)=>{panel.hidden=i!==index;});
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    jump(t);if(playing)audio.play().catch(()=>{});
  }));
  panels.forEach(panel=>{
    const a=panel.querySelector('audio');
    listen(a,'play',()=>{
      document.querySelectorAll('audio,video').forEach(other=>{if(other!==a&&other!==video&&!other.paused)other.pause();});
      video.muted=true;video.currentTime=a.currentTime;video.play().catch(()=>{});draw(a.currentTime,true);
    });
    listen(a,'pause',()=>{if(a===audio){video.pause();draw(Math.min(trace.duration,a.currentTime),true);}});
    listen(a,'ended',()=>{if(a===audio)pause();});
    listen(a,'seeked',()=>{if(a===audio){video.currentTime=a.currentTime;draw(Math.min(trace.duration,a.currentTime),true);}});
    panel.querySelectorAll('[data-waveform]').forEach(wave=>listen(wave,'click',e=>{
      const box=wave.getBoundingClientRect();jump((e.clientX-box.left)/box.width*trace.duration);
    }));
  });
  listen(video,'volumechange',()=>{if(!video.muted)video.muted=true;});
  listen(video,'loadedmetadata',()=>draw(Math.min(trace.duration,audio.currentTime),true));
  if(chart)listen(chart,'click',e=>{
    const p=chart.createSVGPoint();p.x=e.clientX;p.y=e.clientY;
    jump((p.matrixTransform(chart.getScreenCTM().inverse()).x-80)/690*trace.duration);
  });
  const resize=new ResizeObserver(()=>draw(Math.min(trace.duration,audio.currentTime),true));resize.observe(video);
  function tick(){
    if(!root.isConnected){controller.abort();panels.forEach(p=>p.querySelector('audio').pause());video.pause();resize.disconnect();return;}
    if(!audio.paused){
      if(!root.getClientRects().length||audio.currentTime>=trace.duration)pause();
      else if(Math.abs(video.currentTime-audio.currentTime)>.2)video.currentTime=audio.currentTime;
    }
    draw(Math.min(trace.duration,audio.currentTime));requestAnimationFrame(tick);
  }
  draw(0,true);requestAnimationFrame(tick);
}
"""

SPATIAL_CSS = """
.vsp {max-width:980px;margin:auto;padding:12px 16px;border:1px solid var(--border-color-primary,#d5dce5);border-radius:12px;color:var(--body-text-color,#273343)}
.vsp * {box-sizing:border-box}.vsp [hidden] {display:none!important}
.vsp button {font:inherit;cursor:pointer;border:1px solid var(--border-color-primary,#d5dce5);border-radius:7px;padding:5px 11px;background:var(--background-fill-primary,white);color:inherit}
.vsp button:focus-visible,.vsp input:focus-visible {outline:2px solid #277da8;outline-offset:2px}
.vsp-layout {display:grid;grid-template-columns:minmax(0,1.3fr) minmax(240px,.9fr);gap:18px;align-items:start}.vsp-audio,.vsp-visual {min-width:0}
.vsp-score {display:flex;align-items:center;flex-wrap:wrap;gap:8px 14px;margin-bottom:10px;font-size:13px}
.vsp-score strong {font-size:16px}.vsp-video {position:relative;background:#14171d;border-radius:8px;overflow:hidden}
.vsp-video video {display:block;width:100%;height:clamp(220px,36vh,320px);object-fit:contain}
.vsp-video:fullscreen video {height:100vh}.vsp-overlay {position:absolute;pointer-events:none;overflow:hidden}
.vsp-gt-overlay {position:absolute;top:0;bottom:0;border-left:2px dashed var(--source-color);filter:drop-shadow(0 0 1px white)}
.vsp-gt-overlay>span {position:absolute;left:4px;transform:translateY(-50%);padding:2px 5px;background:#16202bd9;border-radius:4px;color:white;white-space:nowrap;font-size:11px}
.vsp-controls {display:grid;grid-template-columns:auto minmax(30px,1fr) auto;align-items:center;gap:9px;margin:9px 0;font-size:12px}.vsp-controls input[type=range] {padding:0;min-width:0;cursor:pointer;accent-color:#277da8}
.vsp-controls [data-spatial-seek] {flex:1}.vsp-controls [data-spatial-time] {white-space:nowrap;font-variant-numeric:tabular-nums}.vsp-volume {grid-column:1/3;display:flex;align-items:center;gap:5px}.vsp-volume input {width:55px}
.vsp-legend,.vsp-note {font-size:12px;opacity:.8;margin:5px 0}.vsp-legend {display:flex;align-items:center;gap:13px}
.vsp-position {display:grid;grid-template-columns:90px minmax(0,1fr);gap:4px 12px;align-items:center;margin:8px 0}
.vsp-position>strong {font-size:12px;color:var(--source-color);overflow-wrap:anywhere}.vsp-position small {grid-column:2;font-size:11px;opacity:.8}
.vsp-rail-wrap {display:flex;align-items:center;gap:8px;font-size:11px}.vsp-energy {display:block;flex:1;width:100%;height:54px;border-radius:7px;background:#e8edf4;overflow:hidden}
.vsp-gt-key {display:inline-block;height:16px;border-left:2px solid currentColor;vertical-align:middle;margin-right:4px}
.vsp-tracks {display:flex;gap:6px;flex-wrap:wrap;margin:10px 0 5px}.vsp-tracks button {padding:3px 10px;font-size:12px}.vsp-tracks button[aria-pressed=true] {background:#277da8;color:white;border-color:#277da8}
.vsp-waveform [data-waveform] {display:block}.vsp details {margin-top:9px;padding-top:8px;border-top:1px solid var(--border-color-primary,#d5dce5);font-size:13px}.vsp summary {cursor:pointer;font-weight:600}
.vsp-order {display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:12px;margin:5px 0}.vsp-order-label {width:45px;opacity:.8}
@media(max-width:680px){.vsp-layout {grid-template-columns:1fr;gap:8px}.vsp-video video {height:210px}}
@media(max-width:480px){.vsp {padding:10px}.vsp-volume {display:none}.vsp-controls [data-spatial-fullscreen] {grid-column:3}.vsp-position {grid-template-columns:65px minmax(0,1fr);gap:3px 7px}.vsp-video video {height:210px}.vsp-controls {gap:6px}}
"""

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
  if (audio.hasAttribute('data-sync') && panel && !element.closest('.spatial-sample')) {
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
    audio.addEventListener('play', () => {
      document.querySelectorAll('audio').forEach(other => { if(other !== audio && !other.paused) other.pause(); });
      seekVideo(); const v=video(); if(v?.paused) v.play().catch(()=>{});
    });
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


def audio_view(path, sync=False, compact=False):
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
                    f'<svg data-waveform viewBox="0 0 800 60" preserveAspectRatio="none" '
                    f'style="width:100%;height:{25 if compact else 60}px;cursor:crosshair" role="img" aria-label="{name} waveform">'
                    '<path d="M0,30H800" stroke="#b7c5d6" opacity=".5"/>'
                    f'<path d="{"".join(bars)}" fill="none" stroke="#477eb4" stroke-width="1"/>'
                    '<line class="playhead" x1="0" x2="0" y1="0" y2="60" stroke="#e78345" stroke-width="2"/></svg>')
    url = '/gradio_api/file=' + quote(str(Path(path).resolve()), safe='/')
    return (''.join(rows) + f'<audio {"data-sync" if sync else ""} {"hidden" if compact else "controls"} preload="metadata" '
            f'style="width:100%" src="{html.escape(url, quote=True)}"></audio>'
            + ('' if compact else f'<div style="font-size:12px;opacity:.7">{count} channel{"s" if count != 1 else ""} · {len(samples)/rate:.1f} s</div>')
            + ('<button type="button" style="margin-top:8px;padding:8px 14px;border:1px solid #9aa8b5;border-radius:8px">Play / pause with video</button>' if sync else ''))


class SampleDemo:
    def __init__(self, data_root, model_config, cache_dir, sample=None, seed=42, task='multi_source', dimension='semantics', track='pov'):
        self.track = track
        if track not in TRACK_SCENES or (track == '360' and dimension != 'semantics'):
            raise ValueError('360 currently supports the semantics dimension only.')
        self.task = task
        self.dimension = dimension
        self.temporal = dimension == 'temporal'
        self.spatial = dimension == 'spatial'
        self.acoustics = dimension == 'acoustics'
        self.quality = dimension == 'perceptual_quality'
        self.annotated = self.temporal or self.spatial or self.acoustics or self.quality
        self.metric = METRIC_NAMES[dimension][task]
        self.depth = self.metric == 'spatial_depth'
        self.data_root = Path(data_root).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.taxonomy = json.loads((ROOT / 'v2sa/assets/taxonomy.json').read_text())
        settings = json.loads(Path(model_config).read_text()) if model_config else {}
        needed = ['quality'] if self.quality else ['semantic', 'reverb'] if self.acoustics else (['semantic', 'separate'] if task == 'multi_source' else ['semantic']) if self.spatial else ['semantic', 'separate', 'temporal'] if self.temporal else ['soundscape'] if task == 'soundscape' else ['semantic', 'separate'] if task == 'multi_source' else ['semantic']
        self.config = {key: settings[key] for key in needed if key in settings}
        if track == '360' and task == 'soundscape':
            self.config.setdefault('soundscape', {})['track'] = track
        # UI-only edits do not invalidate model predictions.
        self.version = {name: digest(ROOT / name) for name in
                        ('v2sa/models.py', 'v2sa/inference.py', 'v2sa/audio.py', 'v2sa/metrics.py', 'v2sa/io.py',
                         'v2sa/sync.py', 'v2sa/video.py', 'v2sa/assets/taxonomy.json', 'v2sa/assets/soundscape-prompt.txt') + (('v2sa/assets/soundscape-360-prompt.txt',) if track == '360' else ()) + (('v2sa/quality.py',) if self.quality else ('v2sa/reverb.py',) if self.acoustics else ('v2sa/depth.py',) if self.depth else ('v2sa/spatial.py',) if self.spatial else ())}
        with (self.data_root / 'metadata' / f'{task}.tsv').open(newline='') as handle:
            rows = list(csv.DictReader(handle, delimiter='\t', quoting=csv.QUOTE_NONE))
        sample = sample or ((FOA_DEFAULTS.get(task) if any(row['vid'] == FOA_DEFAULTS.get(task) for row in rows) else rows[0]['vid']) if track == '360' else None)
        sample = sample or (next(iter(QUALITY_DEFAULTS.values())) if self.quality else next(iter(REVERB_DEFAULTS.values())) if self.acoustics else TEMPORAL_DEFAULTS.get(task) if self.temporal else SPATIAL_DEFAULTS.get(task) if self.spatial else DEFAULTS.get(task))
        found = [row for row in rows if row['vid'] == sample] if sample else ([row for row in rows if row['scene'] == 'metro_station'][:1] if task == 'soundscape' else rows[:1])
        if len(found) != 1:
            raise ValueError(f'Expected one selected {task} entry for {sample}.')
        self.default = found[0]
        self.video = self.data_root / 'media/videos' / f'{self.default["vid"]}.mp4'
        self.audio = self.data_root / 'media/audios/gt' / f'{self.default["vid"]}.wav'
        self.labels = [] if self.quality else [self.default['scene']] if task == 'soundscape' else json.loads(self.default['sem_class'])
        if not self.video.is_file() or not self.audio.is_file():
            raise FileNotFoundError('Default video/audio is missing.')
        from v2sa.io import read_records
        self.record = read_records(self.data_root, [self.metric], sample=[self.default['vid']], track=track)[0]
        self.mask_identity = {str(p.relative_to(self.data_root)): digest(p)
                              for p in {Path(source['mask']) for source in self.record['sources'] if source.get('mask')}}

    def evaluate(self, video, audio, labels, seed=None):
        from v2sa.inference import infer
        from v2sa.metrics import score
        import soundfile as sf
        seed = self.seed if seed is None else seed
        if (isinstance(seed, bool) or not isinstance(seed, (int, float)) or not math.isfinite(seed)
                or seed != int(seed) or not 0 <= seed < 2**32):
            raise ValueError('Seed must be an integer between 0 and 4294967295.')
        seed = int(seed)
        if not video or not audio:
            raise ValueError('Provide both a video and the audio to evaluate.')
        choices = TRACK_SCENES[self.track] if self.task == 'soundscape' else self.taxonomy['vocabulary']
        if self.quality and labels:
            raise ValueError('Perceptual quality does not use semantic labels.')
        if not self.quality and (not labels or len(labels) != len(set(labels)) or set(labels) - set(choices)):
            raise ValueError('Select valid, distinct expected labels.')
        if not self.quality and self.task != 'multi_source' and len(labels) != 1:
            raise ValueError('Select exactly one expected label.')
        if self.task == 'multi_source' and len(labels) < 2:
            raise ValueError('Select at least two expected sources.')
        if self.annotated and (digest(video) != digest(self.video) or labels != self.labels):
            raise ValueError('Keep the selected video and its annotations; replace only the audio.')
        identity = {'track': self.track, 'dimension': self.dimension, 'task': self.task, 'video': digest(video), 'audio': digest(audio), 'labels': labels,
                    'sample': self.record['vid'],
                    'sources': [{'id': source['id'], 'label': source['label'], 'mask_prefix': source.get('mask_prefix', ''), 'seed_offset': source.get('seed_offset')}
                                for source in self.record['sources']],
                    'config': self.config, 'seed': seed, 'code': self.version, 'masks': self.mask_identity}
        if self.spatial:
            identity['geometry'] = {key: self.record[key] for key in ('fov_deg', 'visual_lcr') if key in self.record}
        if self.depth:
            identity['depth_m'] = self.record['sources'][0]['depth_m']
        if self.acoustics:
            identity['reverb_class'] = self.record['reverb_class']
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = self.cache_dir / key
        saved = directory / 'result.json'
        if saved.is_file():
            return json.loads(saved.read_text()), True
        directory.mkdir(parents=True, exist_ok=True)
        record = {'vid': self.default['vid'] if digest(video) == digest(self.video) else identity['video'][:16],
                  'metric': self.metric, 'audio_origin': 'gt' if digest(audio) == digest(self.audio) else 'replacement',
                  'audio_format': 'mono' if sf.info(audio).channels == 1 else f'{sf.info(audio).channels}ch',
                  'video': str(Path(video).resolve()), 'audio': str(Path(audio).resolve()),
                  'sources': [] if self.task == 'soundscape' else [{'id': str(i), 'label': label} for i, label in enumerate(labels)]}
        if self.track == '360':
            record['track'] = self.track
        if self.annotated:
            record['sources'] = copy.deepcopy(self.record['sources'])
        if self.spatial:
            record.update({key: self.record[key] for key in ('fov_deg', 'visual_lcr') if key in self.record})
        if self.acoustics:
            record['reverb_class'] = self.record['reverb_class']
        if self.task == 'soundscape':
            record['scene'] = labels[0]
        observations = [copy.deepcopy(record)]
        infer(observations, directory / 'audio', self.config, seed)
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
    for rank, label in enumerate(predictions[:max(5, top_k)], 1):
        match = label in accepted and rank <= top_k
        name = html.escape(label)
        shade = 'background:var(--background-fill-secondary)' if top_k == 3 and rank <= 3 else ''
        rows.append(f'<tr style="{shade}"><td>{rank}</td><td>{"<strong>"+name+"</strong>" if match else name}</td>'
                    f'<td>{"✓" if match else ""}</td></tr>')
    return ('<table style="width:100%;text-align:left"><thead><tr><th>Rank</th><th>Prediction</th>'
            '<th>Match</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')


def spatial_timeline(observation):
    """Playback diagnostics only; scored observations are never modified."""
    import av
    import numpy as np
    import soundfile as sf
    from v2sa.video import MaskSequence
    from v2sa.spatial import lcr, relative_position, stereo_position
    from v2sa.metrics import THRESHOLDS
    multi = observation['metric'] == 'spatial_multi'
    with av.open(observation['video']) as video:
        stream = video.streams.video[0]
        fps = float(stream.average_rate)
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else video.duration / 1e6
    duration = min(duration, sf.info(observation['audio']).duration)
    trace = {'duration': duration, 'metric': observation['metric'], 'left_end': THRESHOLDS['spatial_left_end'],
             'center_end': THRESHOLDS['spatial_center_end'], 'sources': []}
    for source in observation['sources']:
        masks = MaskSequence(source['mask'], source.get('mask_prefix', ''))
        positions = []
        try:
            for i, path in enumerate(masks.paths):
                frame = int(Path(path).stem.removeprefix('mask_'))
                mask = masks.read(i)
                y, x = np.nonzero(mask)
                positions.append((frame / fps, float(np.median(x)/(mask.shape[1]-1)) if len(x) else None,
                                  float(np.median(y)/max(1,mask.shape[0]-1)) if len(y) else None))
        finally:
            masks.close()
        audio, rate = sf.read(source['source_audio'] if multi else observation['audio'], always_2d=True)
        scored = {w['index']: w for w in source.get('spatial_windows', [])} if observation['metric'] == 'spatial_moving' else {}
        windows = []
        # Fold a sub-frame mux tail into the last window, rather than inventing
        # an extra near-empty interval (e.g. a 10.001-second video).
        count = max(1, math.ceil(duration - .02))
        for index in range(count):
            end = duration if index == count-1 else index+1
            frame_positions = [p for p in positions if index <= p[0] < end and p[1] is not None]
            x = float(np.median([p[1] for p in frame_positions])) if frame_positions else None
            segment = audio[round(index*rate):min(round(end*rate),len(audio))]
            audio_x = None
            if len(segment) >= (4096 if multi else 2) and np.sum(segment**2) > 1e-18:
                audio_x = relative_position(segment, rate) if multi else stereo_position(segment, observation['fov_deg'])['audio_x']
            row = {'start': index, 'end': end, 'visual_x': x, 'audio_x': audio_x, 'scored': index in scored}
            if index in scored:
                row.update({k: scored[index][k] for k in ('visual_x','audio_x','visual_lcr','audio_lcr')})
                row['match'] = row['visual_lcr'] == row['audio_lcr']
            else:
                row.update(visual_lcr=lcr(x) if x is not None else None, audio_lcr=lcr(audio_x) if audio_x is not None else None, match=None)
            windows.append(row)
        # UI-only energy ridge: short-window localization and measured RMS.
        # Keep the scored one-second observations above unchanged.
        energy = []
        radius = max(round(rate*.1), 4096 if multi else 1)
        for tick in range(math.ceil(duration*20)):
            time = tick/20
            middle = round(time*rate)
            segment = audio[max(0,middle-radius):min(len(audio),middle+radius)]
            rms = float(np.sqrt(np.mean(segment**2))) if len(segment) else 0.
            x = None
            if rms > 1e-9 and len(segment) >= (4096 if multi else 2):
                x = relative_position(segment, rate) if multi else stereo_position(segment, observation['fov_deg'])['audio_x']
            energy.append([time, x, rms])
        peak = max((frame[2] for frame in energy), default=0.)
        for frame in energy:
            frame[2] = frame[2]/peak if peak > 1e-9 else 0.
        # Preserve missing detections and actual mask-frame timestamps; a light
        # five-frame-per-second overlay needs no rendered videos or model calls.
        preview = []
        previous = None
        for position in positions:
            slot = math.floor(position[0]*5)
            if slot != previous:
                preview.append(position); previous = slot
        trace['sources'].append({'id': source['id'], 'label': source['label'], 'windows': windows, 'frames': preview, 'energy': energy})
    return trace


def cached_spatial_timeline(data):
    import inspect
    version = hashlib.sha256((inspect.getsource(spatial_timeline) + digest(ROOT/'v2sa/spatial.py')).encode()).hexdigest()
    # Store the small derived trace beside this demo's result, never with data.
    directory = Path(data['_demo_cache']) if '_demo_cache' in data else None
    if directory is None:
        return spatial_timeline(data['observation'])
    target = directory/'spatial-timeline.json'
    if target.is_file():
        stored = json.loads(target.read_text())
        if stored['version'] == version:
            return stored['trace']
    trace = spatial_timeline(data['observation'])
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps({'version': version, 'trace': trace}, allow_nan=False))
    temporary.replace(target)
    return trace


def spatial_view(observation, result=None, trace=None):
    """Keep the video, stereo playback and localization in one compact card."""
    import soundfile as sf
    from v2sa.metrics import THRESHOLDS
    colors = ['#277da8', '#df8c36', '#5c9e60', '#9565ac']
    trace = copy.deepcopy(trace) if trace is not None else {
        'duration': sf.info(observation['audio']).duration, 'metric': observation['metric'],
        'left_end': THRESHOLDS['spatial_left_end'], 'center_end': THRESHOLDS['spatial_center_end'], 'sources': []}
    if result is not None:
        for source, scored in zip(trace['sources'], result['sources']):
            source['semantic'] = bool(scored['semantic'])
    multi = observation['metric'] == 'spatial_multi'
    payload = html.escape(json.dumps(trace, allow_nan=False), quote=True)
    media_url = lambda path: html.escape('/gradio_api/file=' + quote(str(Path(path).resolve()), safe='/'), quote=True)
    parts = [f'<style>{SPATIAL_CSS}</style><section class="vsp" data-spatial-view data-trace="{payload}">']
    if result is not None:
        explain = ('Semantics + source order' if multi else 'Semantics + whole-clip L/C/R' if observation['metric'] == 'spatial_static'
                   else 'Semantics + one-second L/C/R')
        parts.append(f'<header class="vsp-score"><strong>Score {result["score"]:.3f}</strong><span>{explain}</span></header>')
    else:
        parts.append('<div class="vsp-note">Preview · evaluate the audio to show source positions and scores.</div>')
    parts.extend(['<div class="vsp-layout"><div class="vsp-visual">',
        f'<div class="vsp-video"><video muted playsinline preload="metadata" aria-label="Original video, muted" src="{media_url(observation["video"])}"></video><div class="vsp-overlay" data-spatial-overlay></div></div>'])
    if trace['sources']:
        parts.append('<div class="vsp-legend"><strong>Relative audio location</strong><span>Height = RMS level</span></div>' if multi else
                     '<div class="vsp-legend"><strong>Audio location</strong><span><i class="vsp-gt-key"></i>GT</span><span>Ridge height = RMS level</span></div>')
        for i, source in enumerate(trace['sources']):
            color = colors[i % len(colors)]
            parts.append(f'<div class="vsp-position" data-source-position="{i}" style="--source-color:{color}"><strong>{html.escape(source["label"])}</strong>'
                         '<div class="vsp-rail-wrap"><span>L</span><svg class="vsp-energy" data-energy-map viewBox="0 0 400 56" preserveAspectRatio="none" role="img" aria-label="Audio location and relative RMS level">'
                         f'<rect x="{400*trace["left_end"]}" y="0" width="{400*(trace["center_end"]-trace["left_end"])}" height="56" fill="#cad4e1" opacity=".5"/>')
            for k in range(50):
                parts.append(f'<rect data-energy-bin x="{k*8+.5}" y="50" width="7" height="0" rx="1.5" fill="{color}"/>')
            parts.append('<text x="200" y="11" text-anchor="middle" font-size="10" fill="#53616f">C</text>')
            if not multi:
                parts.append('<line data-gt-line x1="0" x2="0" y1="2" y2="54" stroke="#172b45" stroke-width="2" style="display:none"/>')
            parts.append('</svg><span>R</span></div><small data-location-caption></small></div>')
        parts.append('<div class="vsp-note" data-spatial-current></div>')
    parts.append('</div><div class="vsp-audio"><strong>Listen</strong>')
    tracks = [('Mix' if multi else 'Stereo audio', observation['audio'])]
    if multi and result is not None:
        tracks += [(source['label'], source['source_audio']) for source in observation['sources']]
    if len(tracks) > 1:
        parts.append('<div class="vsp-tracks" role="group" aria-label="Listen to mix or separated source">')
        for i, (label, path) in enumerate(tracks):
            parts.append(f'<button type="button" data-listen="{i}" aria-pressed="{str(i==0).lower()}">{html.escape(label)}</button>')
        parts.append('</div>')
    parts.append('<div class="vsp-note">Both channels play together · video muted</div>')
    for i, (label, path) in enumerate(tracks):
        parts.append(f'<div class="vsp-waveform" data-audio-track="{i}" {"hidden" if i else ""}>{audio_view(path, compact=True)}</div>')
    parts.extend([
        '<div class="vsp-controls"><button type="button" data-spatial-play aria-pressed="false">Play</button>',
        f'<input data-spatial-seek aria-label="Playback time" type="range" min="0" max="{trace["duration"]}" step="0.01" value="0">',
        f'<output data-spatial-time>0.0 / {trace["duration"]:.1f} s</output>',
        '<label class="vsp-volume">Volume<input data-spatial-volume aria-label="Audio volume" type="range" min="0" max="1" step="0.05" value="1"></label>',
        '<button type="button" data-spatial-fullscreen aria-label="Fullscreen video" title="Fullscreen video">⛶</button></div>'])
    if multi and result is not None:
        def ordering(field):
            entries = sorted(enumerate(observation['sources']), key=lambda pair: pair[1][field])
            return ' → '.join(f'<strong style="color:{colors[i%len(colors)]}">{html.escape(source["label"])}</strong>' for i, source in entries)
        parts.append('<div class="vsp-note">Scored order · whole clip, left → right</div>')
        for field, label in [('visual_x', 'Video'), ('audio_x', 'Audio')]:
            parts.append(f'<div class="vsp-order"><span class="vsp-order-label">{label}</span>{ordering(field)}</div>')
        parts.append('<div class="vsp-note">Each pair needs a semantic match and correct order.</div>')
    parts.append('</div></div>')
    if result is None:
        return ''.join(parts) + '</section>'
    parts.append('<details><summary>How the score is computed</summary><p>The ridge peak is a short-window stereo location estimate; height shows RMS relative to that track’s peak. Ridge width is fixed for display. The GT line follows the source mask. The score uses the original window or whole-clip estimates below.</p>')
    if multi:
        parts.append('<p>Each pair requires both semantic matches and the same left-to-right source order. Live audio bars are relative stereo cues, not calibrated screen coordinates; the score uses whole-clip estimates.</p>')
    parts.append('<p>Positions over time · solid = video; dashed = audio. Click the timeline to seek.</p>')
    height = 60 + 130*len(trace['sources'])
    parts.append(f'<svg data-position-timeline viewBox="0 0 800 {height}" style="width:100%;cursor:crosshair" role="img" aria-label="Source positions versus time"><rect data-active-window x="80" y="10" width="0" height="{height-35}" fill="#94a3b8" opacity=".13"/>')
    def posx(t): return 80 + 690*t/max(.001,trace['duration'])
    for index, source in enumerate(trace['sources']):
        top = 28 + index*130; color = colors[index % len(colors)]
        parts.append(f'<text x="80" y="{top-10}" font-size="13" fill="{color}">{html.escape(source["label"])}</text>')
        if not multi:
            for lo,hi,name in [(0,trace['left_end'],'L'),(trace['left_end'],trace['center_end'],'C'),(trace['center_end'],1,'R')]:
                y=top+90*(1-hi)
                parts.append(f'<rect x="80" y="{y}" width="690" height="{90*(hi-lo)}" fill="#94a3b8" opacity=".1"/><text x="55" y="{top+90*(1-(lo+hi)/2)+4}" font-size="11" fill="currentColor">{name}</text>')
        else:
            parts.append(f'<text x="0" y="{top+9}" font-size="11" fill="currentColor">Right / 1</text><text x="0" y="{top+88}" font-size="11" fill="currentColor">Left / 0</text><path d="M80,{top}H770M80,{top+90}H770" stroke="#a9b2bd" opacity=".4"/>')
        for key,dash in [('visual_x',''),('audio_x','stroke-dasharray="6,4"')]:
            paths=[]; previous=None
            for w in source['windows']:
                value=w[key]
                if value is None: previous=None;continue
                x1,x2=posx(w['start']),posx(w['end']);y=top+90*(1-min(1,max(0,value)))
                command='M' if previous is None else 'L'
                paths.append(f'{command}{x1:.2f},{y:.2f}H{x2:.2f}')
                previous=value
            parts.append(f'<path d="{" ".join(paths)}" stroke="{color}" stroke-width="2.5" fill="none" {dash}/>')
        if observation['metric']=='spatial_moving':
            for w in source['windows']:
                status='✓' if w['scored'] and w['match'] else '×' if w['scored'] else '–'
                color_status='#32845a' if status=='✓' else '#b34a4a' if status=='×' else '#8b96a6'
                parts.append(f'<text x="{posx((w["start"]+w["end"])/2):.2f}" y="{top+108}" text-anchor="middle" font-size="13" fill="{color_status}">{status}</text>')
    for i in range(min(10,math.ceil(trace['duration']))+1):
        t=trace['duration']*i/max(1,min(10,math.ceil(trace['duration'])))
        parts.append(f'<text x="{posx(t):.2f}" y="{height-7}" text-anchor="middle" font-size="11" fill="currentColor">{t:.1f}s</text>')
    parts.append(f'<line data-position-cursor x1="80" x2="80" y1="10" y2="{height-25}" stroke="currentColor" stroke-width="1.5"/></svg>')
    if multi:
        parts.append('<p style="font-size:13px;margin-top:10px">Timeline = diagnostic only. The score compares whole-clip source ordering. Audio values are relative stereo cues, not calibrated screen coordinates.</p>')
        labels={s['id']:html.escape(s['label']) for s in observation['sources']}
        parts.append('<table style="width:100%;text-align:left;margin-top:8px"><thead><tr><th>Pair</th><th>Semantics</th><th>Order</th><th>Joint</th></tr></thead><tbody>')
        for p in result['pairs']:
            mark=lambda x:'Pass' if x else 'Fail'
            parts.append(f'<tr><td>{labels[p["source_a"]]} / {labels[p["source_b"]]}</td><td>{mark(p["semantic"])}</td><td>{mark(p["spatial"])}</td><td>{mark(p["score"])}</td></tr>')
        parts.append('</tbody></table>')
    elif observation['metric']=='spatial_static':
        w=observation['sources'][0]['spatial_windows'][0]
        parts.append(f'<p style="font-size:13px;margin-top:10px">Timeline = diagnostic only. Scored clip: annotated region <strong>{w["visual_lcr"]}</strong>; whole-clip audio region <strong>{w["audio_lcr"]}</strong>. Static scoring does not use the per-second mask trajectory.</p>')
    else:
        parts.append('<p style="font-size:13px;margin-top:10px">Each scored second compares video and audio L/C/R. ✓ = location match; × = mismatch; – = not scored. A semantic match is also required for credit.</p>')
        parts.append('<details><summary>Scored window values</summary><table style="width:100%;text-align:left"><tr><th>Time</th><th>Video x / region</th><th>Audio x / region</th><th>Location</th></tr>')
        for w in observation['sources'][0]['spatial_windows']:
            parts.append(f'<tr><td>{w["index"]}–{w["index"]+1}s</td><td>{w["visual_x"]:.2f} / {w["visual_lcr"]}</td><td>{w["audio_x"]:.2f} / {w["audio_lcr"]}</td><td>{"Match" if w["visual_lcr"]==w["audio_lcr"] else "Mismatch"}</td></tr>')
        parts.append('</table></details>')
    parts.append('</details></section>')
    return ''.join(parts)

def depth_view(observation, result=None):
    """The scored one-second values share the video's playback clock."""
    import av
    import soundfile as sf
    source = observation['sources'][0]
    with av.open(observation['video']) as container:
        stream = container.streams.video[0]
        video_duration = float(stream.duration * stream.time_base) if stream.duration else container.duration / 1e6
    duration = min(sf.info(observation['audio']).duration, video_duration)
    windows = source.get('depth_windows', [{'index': i, 'depth_m': d, 'rms': None} for i, d in enumerate(source['depth_m'])])
    steps = result['transitions'] if result else []
    trace = {'duration': duration, 'metric': 'spatial_depth', 'semantic': bool(result['sources'][0]['semantic']) if result else None,
             'transitions': steps, 'sources': [{'label': source['label'], 'frames': [], 'energy': [],
                 'windows': [{'start': w['index'], 'end': min(w['index'] + 1, duration)} for w in windows if w['index'] < duration]}]}
    payload = html.escape(json.dumps(trace, allow_nan=False), quote=True)
    media_url = lambda path: html.escape('/gradio_api/file=' + quote(str(Path(path).resolve()), safe='/'), quote=True)
    parts = [f'<style>{SPATIAL_CSS}</style><section class="vsp" data-spatial-view data-trace="{payload}">']
    if result:
        scored = result['sources'][0]
        parts.append(f'<header class="vsp-score"><strong>Score {result["score"]:.3f}</strong>'
                     f'<span>{scored["aligned"]}/{scored["transitions"]} depth–loudness transitions aligned · '
                     f'Top-10 semantics: {"match" if scored["semantic"] else "miss"}</span></header>')
    else:
        parts.append('<div class="vsp-note">Preview · evaluate the original audio’s loudness.</div>')
    parts.append('<div class="vsp-layout"><div class="vsp-visual">')
    parts.append(f'<div class="vsp-video"><video muted playsinline preload="metadata" aria-label="Original video, muted" src="{media_url(observation["video"])}"></video><div class="vsp-overlay" data-spatial-overlay></div></div>')
    parts.append('<div class="vsp-note">Source depth and original-audio loudness · one-second windows</div>')
    parts.append('<svg data-position-timeline viewBox="0 0 800 300" style="width:100%;cursor:crosshair" role="img" aria-label="Source depth and RMS loudness over time">'
                 '<rect data-active-window x="80" y="10" width="0" height="265" fill="#94a3b8" opacity=".1"/>')
    x = lambda t: 80 + 690 * t / max(.001, duration)
    midpoint = lambda index: (index + min(index + 1, duration)) / 2
    depths = [w['depth_m'] for w in windows if w['depth_m'] is not None]
    lo, hi = min(depths), max(depths)
    span = max(hi-lo, max(hi*.01, .01))
    rms = [w['rms'] for w in windows if w['rms'] is not None]
    peak = max(rms, default=0)
    for w in windows:
        if w['depth_m'] is None:
            parts.append(f'<rect x="{x(w["index"]):.2f}" y="20" width="{690/duration:.2f}" height="220" fill="#94a3b8" opacity=".15"/>')
    for top, color, title, ticks in [(25, '#249177', 'Depth (m) · closer ↑', [(lo, 0), (hi, 1)]),
                                      (145, '#277da8', 'Original audio RMS (dB relative to peak)', [(0, 0), (-60, 1)])]:
        parts.append(f'<text x="80" y="{top-10}" fill="{color}" font-size="13">{title}</text>')
        for label, fraction in ticks:
            y = top + 85*fraction
            parts.append(f'<path d="M80,{y}H770" stroke="#94a3b8" opacity=".25"/><text x="70" y="{y+4}" text-anchor="end" fill="currentColor" font-size="11">{label:.1f}</text>')
        previous = None
        for w in windows:
            value = w['depth_m'] if top == 25 else w['rms']
            if value is None:
                previous = None
                continue
            fraction = (value-lo)/span if top == 25 else min(60, max(0, -20*math.log10(max(value/peak if peak > 0 else 0, 1e-3))))/60
            px, py = x(midpoint(w['index'])), top+85*fraction
            if previous:
                parts.append(f'<path d="M{previous[0]:.2f},{previous[1]:.2f}L{px:.2f},{py:.2f}" stroke="{color}" stroke-width="2.5" fill="none"/>')
            parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{color}"/>')
            previous = (px, py)
    for step in steps:
        left, right = x(midpoint(step['start'])), x(midpoint(step['end']))
        color = '#32845a' if step['aligned'] else '#b34a4a'
        dash = 'stroke-dasharray="4,3"' if step['end']-step['start'] > 1 else ''
        parts.append(f'<path d="M{left:.2f},255H{right:.2f}" stroke="{color}" stroke-width="5" {dash}/>'
                     f'<text x="{(left+right)/2:.2f}" y="248" text-anchor="middle" font-size="12" fill="{color}">{"✓" if step["aligned"] else "×"}</text>')
    for i in range(math.ceil(duration)+1):
        if i <= duration:
            parts.append(f'<text x="{x(i):.2f}" y="289" text-anchor="middle" font-size="11" fill="currentColor">{i}s</text>')
    parts.append('<line data-position-cursor x1="80" x2="80" y1="15" y2="270" stroke="currentColor" stroke-width="1.5"/></svg><div class="vsp-note" data-spatial-current></div>')
    parts.append('</div><div class="vsp-audio"><strong>Original audio</strong>')
    parts.append('<div class="vsp-note">All channels play together · video muted</div>')
    parts.append(f'<div class="vsp-waveform" data-audio-track="0">{audio_view(observation["audio"], compact=True)}</div>')
    parts.extend(['<div class="vsp-controls"><button type="button" data-spatial-play aria-pressed="false">Play</button>',
        f'<input data-spatial-seek aria-label="Playback time" type="range" min="0" max="{duration}" step="0.01" value="0">',
        f'<output data-spatial-time>0.0 / {duration:.1f} s</output>',
        '<label class="vsp-volume">Volume<input data-spatial-volume aria-label="Audio volume" type="range" min="0" max="1" step="0.05" value="1"></label>',
        '<button type="button" data-spatial-fullscreen aria-label="Fullscreen video">⛶</button></div>',
        '<p class="vsp-note">Closer + louder, or farther + quieter, earns credit. The expected sound must also appear in PE-AV’s top 10.</p></div></div>'])
    if result:
        parts.append('<details><summary>How the score is computed</summary><p>Depth is the median masked Depth Pro estimate per second. RMS uses the original input audio, averaged across channels. '
                     'Opposite changes earn credit; ties earn zero. Missing depth is shaded and omitted before differences, as in the original evaluator. Dashed transitions span missing windows. '
                     'The plot uses dB relative to peak for readability; scoring uses linear RMS. Final partial windows are retained.</p>'
                     '<table style="width:100%;text-align:left"><tr><th>Windows (s)</th><th>Source</th><th>RMS</th><th>Aligned</th></tr>')
        for step in steps:
            direction = 'Closer' if step['depth_delta'] < 0 else 'Farther' if step['depth_delta'] > 0 else 'Unchanged'
            loudness = 'Louder' if step['rms_delta'] > 0 else 'Quieter' if step['rms_delta'] < 0 else 'Unchanged'
            parts.append(f'<tr><td>{step["start"]}–{step["start"]+1} → {step["end"]}–{step["end"]+1}</td><td>{direction}</td><td>{loudness}</td><td>{"Yes" if step["aligned"] else "No"}</td></tr>')
        parts.append('</table><p>Across clips, the joint score is weighted by transition count; the conditional depth score averages semantically matched clips equally.</p></details>')
    return ''.join(parts) + '</section>'


def clip_view(observation, result=None):
    """Clip-level acoustics or quality, with synchronized original media."""
    import av
    import soundfile as sf
    from v2sa.metrics import THRESHOLDS
    with av.open(observation['video']) as container:
        stream = container.streams.video[0]
        video_duration = float(stream.duration * stream.time_base) if stream.duration else container.duration / 1e6
    duration = min(sf.info(observation['audio']).duration, video_duration)
    quality = observation['metric'] == 'perceptual_quality'
    trace = html.escape(json.dumps({'metric': observation['metric'], 'duration': duration, 'sources': []}), quote=True)
    url = html.escape('/gradio_api/file=' + quote(str(Path(observation['video']).resolve()), safe='/'), quote=True)
    parts = [f'<style>{SPATIAL_CSS}</style><section class="vsp" data-spatial-view data-trace="{trace}">']
    if result and quality:
        parts.append(f'<header class="vsp-score"><strong>Production Quality: {result["score"]:.3f} PQ</strong><span>Higher is better</span></header>')
    elif result:
        scored = result['sources'][0]
        parts.append(f'<header class="vsp-score"><strong>Score {result["score"]:g}</strong><span>'
                     f'Top-5 semantics: {"match" if scored["semantic"] else "miss"} · '
                     f'Reverberation: {"match" if scored["reverb"] else "miss"}</span></header>')
    parts.append(f'<div class="vsp-layout"><div class="vsp-visual"><div class="vsp-video"><video muted playsinline preload="metadata" '
                 f'aria-label="Original video, muted" src="{url}"></video><div class="vsp-overlay" data-spatial-overlay></div></div>')
    if quality:
        parts.append('<p class="vsp-note">Audio-only production quality · one score per clip</p>')
    else:
        target = 'High reverberation' if observation['reverb_class'] == 'high' else 'Dry'
        parts.append(f'<p class="vsp-note">Expected environment: <strong>{target}</strong></p>')
    if result and quality:
        value = result['score']
        low, high = min(0, math.floor(value)), max(10, math.ceil(value))
        x = lambda v: 40 + 620 * (v-low) / (high-low)
        parts.append(f'<svg viewBox="0 0 700 110" style="width:100%" role="img" aria-label="Production Quality {value:.3f} PQ, higher is better">'
                     '<path d="M40,45H660" stroke="#277da8" stroke-width="12" opacity=".25"/>')
        for tick in sorted({low, 2, 4, 6, 8, high}):
            parts.append(f'<path d="M{x(tick):.2f},38V58" stroke="currentColor"/><text x="{x(tick):.2f}" y="78" text-anchor="middle" fill="currentColor" font-size="13">{tick:g}</text>')
        parts.append(f'<path d="M{x(value):.2f},26V60" stroke="#277da8" stroke-width="3"/>'
                     f'<text x="350" y="18" text-anchor="middle" fill="currentColor" font-size="15">{value:.3f} PQ</text></svg>')
    elif result:
        rt60 = scored['rt60_s']
        limit = max(1., math.ceil(rt60 * 1.2 * 10) / 10)
        x = lambda value: 40 + 620 * value / limit
        dry, high = THRESHOLDS['reverb_dry_seconds'], THRESHOLDS['reverb_high_seconds']
        parts.append(f'<svg viewBox="0 0 700 130" style="width:100%" role="img" aria-label="Clip RT60 estimate {rt60:.3f} seconds; dry below {dry}, high above {high}">')
        for left, right, color in [(0, dry, '#249177'), (dry, high, '#d9a441'), (high, limit, '#277da8')]:
            parts.append(f'<rect x="{x(left):.2f}" y="40" width="{x(right)-x(left):.2f}" height="24" fill="{color}" opacity=".3"/>')
        for value in (0, dry, high, limit):
            parts.append(f'<path d="M{x(value):.2f},40V70" stroke="currentColor"/><text x="{x(value):.2f}" y="87" text-anchor="middle" fill="currentColor" font-size="13">{value:g}s</text>')
        parts.append(f'<path d="M{x(rt60):.2f},30V68" stroke="currentColor" stroke-width="3"/>'
                     f'<text x="350" y="20" text-anchor="middle" fill="currentColor" font-size="15">RT60: {rt60:.3f} s · {scored["predicted_reverb"]}</text>'
                     '<text x="350" y="112" text-anchor="middle" fill="currentColor" font-size="13">Dry &lt; 0.3 s · Uncertain 0.3–0.5 s · High &gt; 0.5 s</text></svg>')
    explanation = ('AudioBox estimates production quality from audio. This score does not measure alignment with the video.' if quality else
                   'RT60 estimates how long sound takes to decay by 60 dB. Credit requires the expected speech and reverberation class; uncertain earns zero.')
    procedure = ('AudioBox averages channels, resamples to 16 kHz, and combines 10-second window scores weighted by duration. Benchmark PQ is the mean across clips.' if quality else
                 'BERP uses the channel mean, resampled to 16 kHz, peak-normalized before taking the first 20 seconds. One RT60 estimate describes the clip. PE-AV checks the original audio’s top five labels.')
    audio_label = 'Evaluated audio' if observation.get('audio_origin') == 'replacement' else 'Original audio'
    parts.append(f'</div><div class="vsp-audio"><strong>{audio_label}</strong><p class="vsp-note">All channels play together · video muted</p>'
                 f'<div class="vsp-waveform" data-audio-track="0">{audio_view(observation["audio"], compact=True)}</div>'
                 '<div class="vsp-controls"><button type="button" data-spatial-play aria-pressed="false">Play</button>'
                 f'<input data-spatial-seek aria-label="Playback time" type="range" min="0" max="{duration}" step="0.01" value="0">'
                 f'<output data-spatial-time>0.0 / {duration:.1f} s</output>'
                 '<label class="vsp-volume">Volume<input data-spatial-volume aria-label="Audio volume" type="range" min="0" max="1" step="0.05" value="1"></label>'
                 '<button type="button" data-spatial-fullscreen aria-label="Fullscreen video">⛶</button></div>'
                 f'<p class="vsp-note">{explanation}</p><details><summary>How the score is computed</summary><p>{procedure}</p></details></div></div></section>')
    return ''.join(parts)


def run_sample(engine, video, audio, labels, seed=None):
    data, cached = engine.evaluate(video, audio, labels, seed=seed)
    result = data['result']
    if engine.quality:
        return f'### Production Quality: {result["score"]:.3f} PQ\nHigher is better · {"Cached" if cached else "Fresh"}.', data
    if engine.acoustics:
        source = result['sources'][0]
        detail = f'RT60: **{source["rt60_s"]:.3f} s** · **{source["predicted_reverb"]}** · Top-5 semantics: **{"match" if source["semantic"] else "miss"}**.'
    elif engine.depth:
        source = result['sources'][0]
        detail = f'**{source["aligned"]}/{source["transitions"]} transitions aligned** · Top-10 semantics: **{"match" if source["semantic"] else "miss"}**.'
    elif engine.spatial:
        data['_demo_cache'] = str(engine.cache_dir / data['cache_key'])
        data['spatial_timeline'] = cached_spatial_timeline(data)
        if engine.task == 'multi_source':
            hits = sum(p['score'] for p in result['pairs'])
            detail = f'**{hits:g}/{len(result["pairs"])} pairs pass** · Both sources must be present and correctly ordered.'
        else:
            source = result['sources'][0]
            windows = data['observation']['sources'][0]['spatial_windows']
            hits = sum(w['visual_lcr'] == w['audio_lcr'] for w in windows)
            detail = f'Semantics: **{"match" if source["semantic"] else "miss"}** · Location matches: **{hits}/{len(windows)} windows**.'
    elif engine.temporal:
        hits = sum(source['score'] for source in result['sources'])
        detail = f'**{hits:g}/{len(result["sources"])} sources pass** · Semantic match and DeSync ≤ 0.7 s.'
    elif engine.task == 'soundscape':
        detail = f'**{"Match" if result["score"] else "Miss"}** · Expected scene must appear in the top three.'
    else:
        hits = sum(source['semantic'] for source in result['sources'])
        detail = f'**{hits}/{len(result["sources"])} sources matched** · Target or accepted equivalent in the top five; averaged across sources.'
    return f'### Score: {result["score"]:.3f}\n{detail} · Seed {data["identity"]["seed"]} · {"Cached" if cached else "Fresh"}.', data


def build_spatial_tab(engine, gr):
    with gr.Column(elem_classes=['sample-panel', 'spatial-sample']):
        video, audio = gr.State(str(engine.video)), gr.State(str(engine.audio))
        state = gr.State(None)
        summary = gr.Markdown(visible=False)

        @gr.render(inputs=[state, audio])
        def show_result(data, chosen_audio):
            if data:
                obs = data['observation']
                gr.HTML(depth_view(obs, data['result']) if engine.depth else spatial_view(obs, data['result'], data['spatial_timeline']), js_on_load=SPATIAL_JS)
                with gr.Accordion('Semantic predictions', open=False):
                    for source, result in zip(obs['sources'], data['result']['sources']):
                        gr.Markdown(f'**{html.escape(source["label"])} · {"Match" if result["semantic"] else "Miss"}**')
                        accepted = set(engine.taxonomy['equivalents'].get(source['label'], [])) | {source['label']}
                        gr.HTML(prediction_table(source['pred_classes'], accepted, 10 if engine.depth else 5))
            else:
                preview = dict(engine.record, video=str(engine.video), audio=chosen_audio)
                gr.HTML(depth_view(preview) if engine.depth else spatial_view(preview), js_on_load=SPATIAL_JS)

        with gr.Accordion('Evaluate another audio', open=False):
            labels = gr.Textbox(value=', '.join(engine.labels), label='Expected sources (sem_class)', interactive=False,
                                info='The video and source annotations stay fixed. Replace only its audio; channels are averaged for depth scoring.' if engine.depth else 'The video and source annotations stay fixed. Replace only its stereo audio.')
            upload = gr.UploadButton('Replace audio', file_types=['audio'], type='filepath')
            seed = gr.Number(value=engine.seed, label='Seed', precision=0, minimum=0, maximum=2**32-1)
            with gr.Row():
                evaluate = gr.Button('Evaluate', variant='primary')
                reset = gr.Button('Restore GT example')

        def run(v, a, expected, chosen_seed):
            try:
                return run_sample(engine, v, a, [label.strip() for label in expected.split(',') if label.strip()], chosen_seed)
            except Exception as error:
                raise gr.Error(str(error)) from error

        inputs, outputs = [video, audio, labels, seed], [summary, state]
        engine.initial_callback = (run, inputs, outputs)
        name = f'spatial_{engine.task}'
        evaluate.click(run, inputs, outputs, concurrency_limit=1, concurrency_id='evaluation', api_name=name)
        upload.upload(lambda path: (path, '', None), upload, [audio, summary, state], api_name=f'upload_{name}')
        seed.input(lambda: ('', None), outputs=outputs)
        reset.click(lambda: (str(engine.audio), engine.seed), outputs=[audio, seed]).then(
            lambda: run(str(engine.video), str(engine.audio), ', '.join(engine.labels), engine.seed), outputs=outputs,
            concurrency_limit=1, concurrency_id='evaluation')


def build_clip_tab(engine, gr):
    defaults = QUALITY_DEFAULTS if engine.quality else REVERB_DEFAULTS
    examples = {engine.default['vid']: engine}
    for vid in defaults.values():
        if vid not in examples:
            examples[vid] = SampleDemo(engine.data_root, None, engine.cache_dir, sample=vid,
                                       seed=engine.seed, task=engine.task, dimension=engine.dimension)
            examples[vid].config = engine.config
    with gr.Column(elem_classes=['sample-panel']):
        choice = gr.Radio(choices=[(name, vid) for name, vid in defaults.items()],
                          value=engine.default['vid'], label='GT example')
        audio = gr.State(str(engine.audio))
        state = gr.State(None)
        summary = gr.Markdown(visible=False)

        @gr.render(inputs=[state, choice, audio])
        def show_result(data, vid, chosen_audio):
            selected = examples[vid]
            obs = data['observation'] if data else dict(selected.record, audio=chosen_audio)
            gr.HTML(clip_view(obs, data['result'] if data else None), js_on_load=SPATIAL_JS)
            if data and not engine.quality:
                source = obs['sources'][0]
                accepted = set(selected.taxonomy['equivalents'].get(source['label'], [])) | {source['label']}
                with gr.Accordion('Semantic predictions', open=False):
                    gr.Markdown(f'Expected speech: **{html.escape(source["label"])}**')
                    gr.HTML(prediction_table(source['pred_classes'], accepted))

        with gr.Accordion('Evaluate another audio', open=False):
            gr.Markdown('Replace the audio to compare production quality.' if engine.quality else 'Keep the selected video and its annotated environment; replace only the audio.')
            upload = gr.UploadButton('Replace audio', file_types=['audio'], type='filepath')
            seed = gr.Number(value=engine.seed, label='Seed', precision=0, minimum=0, maximum=2**32-1)
            with gr.Row():
                evaluate = gr.Button('Evaluate', variant='primary')
                reset = gr.Button('Restore GT example')

        def run(vid, path, chosen_seed):
            selected = examples[vid]
            try:
                return run_sample(selected, str(selected.video), path, selected.labels, chosen_seed)
            except Exception as error:
                raise gr.Error(str(error)) from error

        inputs, outputs = [choice, audio, seed], [summary, state]
        engine.initial_callback = (run, inputs, outputs)
        name = 'perceptual_quality' if engine.quality else 'acoustics_reverberation'
        evaluate.click(run, inputs, outputs, concurrency_limit=1, concurrency_id='evaluation', api_name=name)
        choice.change(lambda vid: (str(examples[vid].audio), '', None), choice, [audio, summary, state]).then(
            run, inputs, outputs, concurrency_limit=1, concurrency_id='evaluation')
        upload.upload(lambda path: (path, '', None), upload, [audio, summary, state], api_name=f'upload_{name}')
        seed.input(lambda: ('', None), outputs=outputs)
        reset.click(lambda vid: (str(examples[vid].audio), engine.seed), choice, [audio, seed]).then(
            run, inputs, outputs, concurrency_limit=1, concurrency_id='evaluation')
    engine.example_media = [str(p) for selected in examples.values() for p in (selected.video, selected.audio)]


PANORAMA_JS = """
const root=element.querySelector('[data-foa-view]');
if(root){
 const video=root.querySelector('video'),canvas=root.querySelector('canvas');
 const tracks=[...root.querySelectorAll('[data-foa-track]')],buttons=[...root.querySelectorAll('[data-foa-listen]')];
 let audio=tracks[0].querySelector('audio');
 const seek=root.querySelector('[data-seek]'),play=root.querySelector('[data-play]'),clock=root.querySelector('output');
 const duration=Number(root.dataset.duration),heading=root.querySelector('[data-heading]');
 const controller=new AbortController(),on=(node,event,fn)=>node.addEventListener(event,fn,{signal:controller.signal});
 let yaw=0,pitch=0,fov=80,frame=0,drag=null,gl=canvas.getContext('webgl',{alpha:false});
 let program,texture,position,view;
 if(gl){
  try{
   const shader=(type,source)=>{const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;};
   program=gl.createProgram();
   gl.attachShader(program,shader(gl.VERTEX_SHADER,'attribute vec2 p;varying vec2 q;void main(){q=p;gl_Position=vec4(p,0.,1.);}'));
   gl.attachShader(program,shader(gl.FRAGMENT_SHADER,`precision mediump float;
    varying vec2 q;uniform sampler2D image;uniform vec4 view;
    void main(){vec3 d=normalize(vec3(q.x*view.w*view.z,q.y*view.z,-1.));
     d=vec3(d.x,d.y*cos(view.y)-d.z*sin(view.y),d.y*sin(view.y)+d.z*cos(view.y));
     d=vec3(d.x*cos(view.x)-d.z*sin(view.x),d.y,d.x*sin(view.x)+d.z*cos(view.x));
     vec2 uv=vec2(fract(.5+atan(d.x,-d.z)/6.2831853),.5-asin(clamp(d.y,-1.,1.))/3.14159265);
     gl_FragColor=texture2D(image,uv);}`));
   gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
   const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,-1,1,1,-1,1,1]),gl.STATIC_DRAW);
   position=gl.getAttribLocation(program,'p');gl.enableVertexAttribArray(position);gl.vertexAttribPointer(position,2,gl.FLOAT,false,0,0);view=gl.getUniformLocation(program,'view');
   texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  }catch(error){gl=null;}
 }
 if(!gl){canvas.hidden=true;video.hidden=false;root.querySelector('[data-heading]').textContent='Panorama unavailable · showing the original equirectangular video';}
 function draw(){
  if(!gl||video.readyState<2||!root.isConnected)return;
  const width=Math.max(1,Math.round(canvas.clientWidth*Math.min(devicePixelRatio,2))),height=Math.round(width*9/16);
  if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;gl.viewport(0,0,width,height);}
  gl.useProgram(program);gl.uniform4f(view,yaw,pitch,Math.tan(fov*Math.PI/360),width/height);
  gl.bindTexture(gl.TEXTURE_2D,texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,video);gl.drawArrays(gl.TRIANGLES,0,6);
  const angle=((yaw*180/Math.PI)%360+360)%360;heading.textContent=`View ${angle.toFixed(0)}° · drag to look around · scroll to zoom`;
 }
 function update(){
  seek.value=Math.min(audio.currentTime,duration);clock.textContent=`${audio.currentTime.toFixed(1)} / ${duration.toFixed(1)} s`;
  const percent=100*Math.min(1,audio.currentTime/duration);
  root.querySelectorAll('.playhead').forEach(line=>{line.setAttribute('x1',8*percent);line.setAttribute('x2',8*percent);});
 }
 function pause(){audio.pause();video.pause();play.textContent='Play';play.setAttribute('aria-pressed','false');cancelAnimationFrame(frame);}
 function tick(){if(!root.isConnected){pause();return;}if(audio.currentTime>=duration){pause();return;}if(Math.abs(video.currentTime-audio.currentTime)>.15)video.currentTime=audio.currentTime;update();draw();frame=requestAnimationFrame(tick);}
 function scrub(t){audio.currentTime=Math.max(0,Math.min(duration,t));video.currentTime=audio.currentTime;update();draw();}
 on(play,'click',async()=>{if(!audio.paused){pause();return;}if(audio.currentTime>=duration-.02)scrub(0);try{video.currentTime=audio.currentTime;await Promise.all([audio.play(),video.play()]);play.textContent='Pause';play.setAttribute('aria-pressed','true');tick();}catch(error){pause();}});
 tracks.forEach(track=>{const player=track.querySelector('audio');on(player,'ended',()=>{if(player===audio)pause();});on(player,'timeupdate',()=>{if(player===audio)update();});});
 buttons.forEach((button,i)=>on(button,'click',()=>{const time=audio.currentTime,playing=!audio.paused;pause();audio=tracks[i].querySelector('audio');tracks.forEach((track,j)=>track.hidden=i!==j);buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));scrub(time);if(playing)play.click();}));
 on(video,'loadeddata',draw);on(video,'seeked',draw);on(seek,'input',()=>scrub(Number(seek.value)));
 root.querySelectorAll('[data-waveform]').forEach(w=>on(w,'click',event=>{const box=w.getBoundingClientRect();scrub(duration*(event.clientX-box.left)/box.width);}));
 on(canvas,'pointerdown',event=>{drag=[event.clientX,event.clientY,yaw,pitch];canvas.setPointerCapture(event.pointerId);});
 on(canvas,'pointermove',event=>{if(drag){yaw=drag[2]-(event.clientX-drag[0])*.006;pitch=Math.max(-1.4,Math.min(1.4,drag[3]+(event.clientY-drag[1])*.006));draw();}});
 on(canvas,'pointerup',()=>drag=null);on(canvas,'pointercancel',()=>drag=null);
 on(canvas,'wheel',event=>{event.preventDefault();fov=Math.max(40,Math.min(110,fov+event.deltaY*.04));draw();});
 on(canvas,'keydown',event=>{if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home'].includes(event.key))return;event.preventDefault();if(event.key==='Home'){yaw=0;pitch=0;fov=80;}else if(event.key==='ArrowLeft')yaw-=.15;else if(event.key==='ArrowRight')yaw+=.15;else pitch=Math.max(-1.4,Math.min(1.4,pitch+(event.key==='ArrowUp' ? .15 : -.15)));draw();});
 on(root.querySelector('[data-reset-view]'),'click',()=>{yaw=0;pitch=0;fov=80;draw();});
 const resize=new ResizeObserver(draw);resize.observe(canvas);
 const visible=new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)pause();});visible.observe(root);
 const removed=new MutationObserver(()=>{if(!root.isConnected){pause();controller.abort();resize.disconnect();visible.disconnect();removed.disconnect();if(gl){gl.deleteTexture(texture);gl.deleteProgram(program);}}});removed.observe(document.body,{childList:true,subtree:true});
 draw();
}
"""


def foa_view(engine, video, audio, observation=None):
    """Listen to W; never let the browser implicitly downmix FOA."""
    import numpy as np
    import soundfile as sf
    from v2sa.audio import semantic_mono
    samples, rate = sf.read(audio, always_2d=True, dtype='float32')
    mono, _ = semantic_mono(samples, {'track': '360'})
    directory = engine.cache_dir / 'listening'
    directory.mkdir(exist_ok=True)
    preview = directory / f'{digest(audio)}-w.wav'
    if not preview.is_file():
        sf.write(preview, mono, rate, subtype='FLOAT')
    duration = len(samples) / rate
    url = html.escape('/gradio_api/file=' + quote(str(Path(video).resolve()), safe='/'), quote=True)
    waveforms = audio_view(audio, compact=True)
    native_url = html.escape('/gradio_api/file=' + quote(str(Path(audio).resolve()), safe='/'), quote=True)
    w_url = html.escape('/gradio_api/file=' + quote(str(preview.resolve()), safe='/'), quote=True)
    waveforms = waveforms.replace(f'src="{native_url}"', f'src="{w_url}"').replace('Channel 1</div>', 'W (channel 1)</div>')
    tracks = [('Mixture · W', waveforms)]
    for source in (observation or {}).get('sources', []):
        if source.get('source_audio'):
            tracks.append((source['label'], audio_view(source['source_audio'], compact=True)))
    controls = ''.join(f'<button data-foa-listen type="button" aria-pressed="{str(i == 0).lower()}">{html.escape(label)}</button>' for i, (label, _) in enumerate(tracks))
    players = ''.join(f'<div data-foa-track {"hidden" if i else ""}>{view}</div>' for i, (_, view) in enumerate(tracks))
    return (f'<section data-foa-view data-duration="{duration}" style="border:1px solid #ccd5de;border-radius:12px;padding:16px">'
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:20px">'
            f'<div><video hidden muted playsinline preload="auto" src="{url}" style="width:100%"></video>'
            '<canvas tabindex="0" aria-label="360-degree video: drag or use arrow keys to look around; Home resets" style="width:100%;aspect-ratio:16/9;touch-action:none;cursor:grab;border-radius:8px;background:#15202b"></canvas>'
            '<p data-heading style="font-size:12px">Drag to look around · arrow keys also work</p>'
            '<button data-reset-view type="button">Reset view</button></div>'
            '<div><strong>FOA · W-channel listening</strong><p style="font-size:13px">Mixture: four channel waveforms, W playback. Separated sources: mono. View rotation does not rotate the audio.</p>'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px">{controls}</div>{players}</div></div><div style="display:flex;align-items:center;gap:12px;margin-top:12px">'
            '<button data-play type="button" aria-pressed="false">Play</button>'
            f'<input data-seek aria-label="Playback time" style="flex:1" type="range" min="0" max="{duration}" step="0.01" value="0">'
            f'<output>0.0 / {duration:.1f} s</output></div></section>')


def build_foa_tab(engine, gr):
    with gr.Column():
        video, audio, state = gr.State(str(engine.video)), gr.State(str(engine.audio)), gr.State(None)
        @gr.render(inputs=[state, audio])
        def show_preview(data, path):
            gr.HTML(foa_view(engine, str(engine.video), path, data['observation'] if data else None), js_on_load=PANORAMA_JS)
        summary = gr.Markdown()
        with gr.Accordion('Evaluate another audio', open=False):
            gr.Markdown('Keep this annotated video and replace its four-channel FOA soundtrack. W must be the first channel.')
            upload = gr.UploadButton('Replace FOA audio', file_types=['audio'], type='filepath')
            seed = gr.Number(value=engine.seed, label='Seed', precision=0, minimum=0, maximum=2**32-1)
            with gr.Row():
                evaluate = gr.Button('Evaluate', variant='primary')
                reset = gr.Button('Restore GT example')
        @gr.render(inputs=state)
        def show_result(data):
            if not data:
                return
            obs, result = data['observation'], data['result']
            if engine.task == 'soundscape':
                gr.Markdown(f'Expected scene: **{html.escape(obs["scene"])}**')
                gr.HTML(prediction_table(obs['scene_predictions'], {obs['scene']}, 3))
                if obs.get('scene_reason'):
                    gr.Markdown(html.escape(obs['scene_reason']))
                return
            for source, scored in zip(obs['sources'], result['sources']):
                gr.Markdown(f'### {html.escape(source["label"])} · {"Match" if scored["semantic"] else "Miss"}')
                accepted = set(engine.taxonomy['equivalents'].get(source['label'], [])) | {source['label']}
                gr.HTML(prediction_table(source['pred_classes'], accepted))
        def run(v, a, chosen_seed):
            try:
                return run_sample(engine, v, a, engine.labels, chosen_seed)
            except Exception as error:
                raise gr.Error(str(error)) from error
        inputs, outputs = [video, audio, seed], [summary, state]
        engine.initial_callback = (run, inputs, outputs)
        evaluate.click(run, inputs, outputs, concurrency_limit=1, concurrency_id='evaluation', api_name=f'360_semantics_{engine.task}')
        def replace(path):
            try:
                from v2sa.audio import semantic_mono
                import soundfile as sf
                samples, _ = sf.read(path, always_2d=True, dtype='float32')
                semantic_mono(samples, {'track': '360'})
                return path, '', None
            except Exception as error:
                raise gr.Error(str(error)) from error
        upload.upload(replace, upload, [audio, summary, state])
        seed.input(lambda: ('', None), outputs=outputs)
        reset.click(lambda: (str(engine.audio), engine.seed), outputs=[audio, seed]).then(
            run, inputs, outputs, concurrency_limit=1, concurrency_id='evaluation')


def build_tab(engine, gr):
    if engine.track == '360':
        return build_foa_tab(engine, gr)
    if engine.acoustics or engine.quality:
        return build_clip_tab(engine, gr)
    if engine.spatial:
        return build_spatial_tab(engine, gr)
    with gr.Column(elem_classes=['sample-panel'], elem_id=f'{engine.dimension}-{engine.task}-panel'):
        with gr.Column(elem_classes=['sem-panel']):
            with gr.Row():
                video = gr.Video(value=str(engine.video), label='Original video · muted', sources=['upload'],
                                 interactive=not engine.annotated, height=300)
                with gr.Column():
                    gr.Markdown('### Evaluated audio')
                    preview = gr.HTML(audio_view(engine.audio, sync=True), js_on_load=PLAYER_JS)
                    upload = gr.UploadButton('Replace audio', file_types=['audio'], type='filepath')
                    audio = gr.State(str(engine.audio))
        labels = gr.Textbox(value=', '.join(engine.labels),
                            label='Expected scene' if engine.task == 'soundscape' else 'Expected sources (sem_class)',
                            interactive=not engine.annotated,
                            info='Source masks belong to this video; replace its audio to compare a prediction.' if engine.annotated else
                                 'Comma-separated labels. Update them for a new video; retain them when replacing only the soundtrack.')
        with gr.Row():
            seed = gr.Number(value=engine.seed, label='Seed', precision=0, minimum=0, maximum=2**32 - 1,
                             info='Use the same seed when comparing audio.')
            evaluate = gr.Button('Evaluate', variant='primary')
            reset = gr.Button('Restore GT example')
        summary = gr.Markdown()
        state = gr.State(None)

        def run(v, a, expected, chosen_seed):
            try:
                return run_sample(engine, v, a, [label.strip() for label in expected.split(',') if label.strip()], chosen_seed)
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
                if engine.temporal:
                    gr.Markdown(f'### {html.escape(source["label"])}')
                    with gr.Column(elem_classes=['sem-panel']):
                        with gr.Row():
                            gr.Video(value=source['masked_video'], label='Masked source · muted', interactive=False, height=260)
                            with gr.Column():
                                gr.HTML(audio_view(source['source_audio'], sync=True), js_on_load=PLAYER_JS)
                                accepted = set(engine.taxonomy['equivalents'].get(source['label'], [])) | {source['label']}
                                gr.Markdown('**Top-5 semantics · ' + ('separated source**' if engine.task == 'multi_source' else 'original audio**'))
                                gr.HTML(prediction_table(source['pred_classes'], accepted))
                    gr.Markdown(f'Semantics: **{"match" if result["semantic"] else "miss"}** · '
                                f'DeSync: **{result["desync_s"]:.2f} s** · '
                                f'Synchronization: **{"pass" if result["synchronized"] else "fail"}** · '
                                f'Joint: **{result["score"]:g}**')
                    continue
                gr.Markdown(f'### {html.escape(source["label"])} · {"Match" if result["semantic"] else "Miss"}')
                with gr.Row():
                    if engine.task == 'multi_source':
                        gr.HTML(audio_view(source['source_audio']), js_on_load=PLAYER_JS)
                    accepted = set(engine.taxonomy['equivalents'].get(source['label'], [])) | {source['label']}
                    gr.HTML(prediction_table(source['pred_classes'], accepted))
                gr.Markdown('Accepted labels: ' + ', '.join(html.escape(label) for label in sorted(accepted)))

        inputs = [video, audio, labels, seed]
        name = f'{engine.dimension}_{engine.task}'
        evaluate.click(run, inputs, [summary, state], concurrency_limit=1, concurrency_id='evaluation', api_name=name)
        def initial():
            return run(str(engine.video), str(engine.audio), ', '.join(engine.labels), engine.seed)
        # Only the visited page/tab evaluates its default, and subsequent visits reuse it.
        engine.initial_callback = (run, inputs, [summary, state])
        upload.upload(lambda path: (path, audio_view(path, sync=True), '', None), upload, [audio, preview, summary, state],
                      api_name=f'upload_{name}')
        seed.input(lambda: ('', None), outputs=[summary, state])
        if not engine.annotated:
            video.upload(lambda: ('', None), outputs=[summary, state])
            labels.input(lambda: ('', None), outputs=[summary, state])
        reset.click(lambda: (str(engine.video), str(engine.audio), ', '.join(engine.labels), audio_view(engine.audio, sync=True), engine.seed),
                    outputs=[video, audio, labels, preview, seed]).then(initial, outputs=[summary, state],
                    concurrency_limit=1, concurrency_id='evaluation')


def build_app(engines):
    import gradio as gr

    def page(group, entries, context):
        first = next(iter(entries.values()))
        heading = ('360° · ' if first.track == '360' else 'PoV · ') + first.dimension.replace('_', ' ').title()
        gr.Markdown(f'# {heading}' + (' consistency' if group == 'acoustics' else '' if group == 'perceptual_quality' else ' alignment'))
        with gr.Tabs():
            for task, engine in entries.items():
                with gr.Tab(PAGES[engine.dimension][task]) as tab:
                    build_tab(engine, gr)
                callback, inputs, outputs = engine.initial_callback
                tab.select(callback, inputs=inputs, outputs=outputs, concurrency_limit=1, concurrency_id='evaluation')
        first = next(iter(entries.values()))
        callback, inputs, outputs = first.initial_callback
        context.load(callback, inputs=inputs, outputs=outputs, concurrency_limit=1, concurrency_id='evaluation')

    groups = list(engines)
    with gr.Blocks(title='V2SA-Bench') as app:
        gr.Navbar(main_page_name='360° Semantics' if groups[0] == '360_semantics' else groups[0].replace('_', ' ').title())
        page(groups[0], engines[groups[0]], app)
    for group in groups[1:]:
        with app.route('360° Semantics' if group == '360_semantics' else group.replace('_', ' ').title(), f'/{group}') as route:
            page(group, engines[group], route)
    return app


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/pov'))
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, default=Path('outputs/demo'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--track', choices=['pov', '360'], help='Show one track; defaults to both available tracks.')
    parser.add_argument('--dimension', choices=list(PAGES), help='Show one dimension; defaults to all available dimensions.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7860)
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ['GRADIO_TEMP_DIR'] = str(args.cache_dir.resolve() / 'uploads')
    base = args.data_root.parent if args.data_root.name in PAGES else args.data_root
    # Accept a release root, track root, or dimension root, preserving PoV commands.
    if base.name in {'pov', '360'}:
        tracks = {track: base.parent / track for track in ('pov', '360')}
    elif (base / 'pov').is_dir() or (base / '360').is_dir():
        tracks = {track: base / track for track in ('pov', '360')}
    else:
        tracks = {'pov': base}
    engines = {}
    for track, track_root in tracks.items():
        if args.track and args.track != track:
            continue
        for group, tasks in PAGES.items():
            if (track == '360' and group != 'semantics') or (args.dimension and args.dimension != group):
                continue
            folder = track_root / group
            entries = {task: SampleDemo(folder, args.model_config, args.cache_dir, seed=args.seed,
                                        task=task, dimension=group, track=track)
                       for task in tasks if (folder / 'metadata' / f'{task}.tsv').is_file()}
            if entries:
                engines['360_semantics' if track == '360' else group] = entries
    if not engines:
        raise ValueError('No supported dimension metadata found under --data-root.')
    app = build_app(engines)
    allowed = [str(args.cache_dir.resolve())] + [str(p) for entries in engines.values() for engine in entries.values()
                                               for p in (engine.video, engine.audio)]
    allowed += [p for entries in engines.values() for engine in entries.values() for p in getattr(engine, 'example_media', [])]
    app.queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=False, allowed_paths=allowed)


if __name__ == '__main__':
    main()
