<h1 align="center">
  <img src="assets/logo.gif" alt="V2SA-Bench logo" width="56" height="56" align="middle">&nbsp;V2SA-Bench: A Source-Aware Benchmark for Video-to-Spatial Audio Generation
</h1>

<p align="center"> ICLR 2027 </p>
<p align="center">
  <a href="https://sakshamsingh1.github.io/">Saksham Singh Kushwaha</a><sup>1*</sup>, &nbsp; <a href="https://scholar.google.co.jp/citations?user=-t9IslAAAAAJ">Kazuki Shimada</a><sup>2</sup>, &nbsp; <a href="https://scholar.google.com/citations?user=UT-g5BAAAAAJ">Koichi Saito</a><sup>2</sup>, &nbsp; <a href="https://yahshibu.github.io/">Takashi Shibuya</a><sup>2</sup>, &nbsp; <a href="https://www.yapengtian.com/">Yapeng Tian</a><sup>1</sup>, &nbsp; <a href="https://www.yukimitsufuji.com/">Yuki Mitsufuji</a><sup>2</sup>
</p>
<p align="center">
  <sup>1</sup>The University of Texas at Dallas &nbsp; <sup>2</sup>Sony Group Corporation<br>
  <sub>*Work done during an internship at Sony Group Corporation.</sub>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2611.40630"><img src="https://img.shields.io/badge/arXiv-2611.40630-b31b1b" alt="Paper on arXiv"></a>
  <a href="https://sakshamsingh1.github.io/v2sa-bench_webpage/"><img src="https://img.shields.io/badge/Website-Project_Page-30a9b5" alt="Project webpage"></a>
  <a href="https://huggingface.co/datasets/singhsaksham/v2sa_bench"><img src="https://img.shields.io/badge/Data-Hugging_Face-ffd21e" alt="Dataset"></a>
</p>

PoV alignment and perceptual-quality evaluation, plus 360° semantic evaluation, with a shared Gradio demo.

## Installation

```bash
pip install -r requirements.txt
cp configs/models.example.json configs/models.json
```

Configure the environments/checkpoints using the official setups for [PE-AV](https://huggingface.co/facebook/pe-av-large), [SAM-Audio](https://github.com/facebookresearch/sam-audio), and [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni). Match soundscape `tensor_parallel_size` to your GPUs.

Temporal evaluation additionally needs [av-benchmark](https://github.com/hkchengrex/av-benchmark) and its Synchformer checkpoint. Set `temporal.source_root` to that checkout and install `av`, `pillow`, `moviepy==1.0.3`, and `imageio-ffmpeg==0.6.0` in the temporal environment.

Acoustics additionally needs the BERP checkout and its `mfcc.ckpt` checkpoint. Set `reverb.source_root`, `reverb.checkpoint`, and the BERP Python environment (including `nnAudio`) in the model config.

Perceptual quality needs AudioBox Aesthetics in its own environment; set `quality.python` and `quality.source_root` in the model config.

## Data

```bash
hf download singhsaksham/v2sa_bench --repo-type dataset --local-dir data
```

Data is grouped as `pov/{semantics,temporal,spatial,acoustics,perceptual_quality}/{media,metadata}`. The 360° semantic track uses `360/semantics/{media,metadata}` with four-channel GT WAVs. Each dimension includes videos, GT WAVs, and task TSVs; temporal and spatial include source-mask ZIPs. See the [dataset card](https://huggingface.co/datasets/singhsaksham/v2sa_bench) for counts and fields.

## Evaluation

```bash
python evaluate_2ch.py --data-root data/pov/semantics \
  --model-config configs/models.json --output outputs/semantics
python evaluate_2ch.py --data-root data/pov/temporal \
  --model-config configs/models.json --output outputs/temporal
python evaluate_foa.py --data-root data/360/semantics \
  --model-config configs/models.json --output outputs/360-semantics
```

GT audio is the default. Use `--pred-dir PATH` for replacement WAVs named `<vid>.wav`, `--sample=VIDEO_ID` for one clip (repeat for several), and `--metrics` for selected tasks. Use `data/pov/spatial` for spatial evaluation. A `data/pov` root evaluates all available dimensions; `--dimension` limits it to one. Outputs include `summary.tsv`, `per_clip.tsv`, `per_source.tsv`, and `observations.jsonl`.

360° semantics requires four-channel FOA WAVs with W first. Evaluation uses W without averaging directional channels; multi-source recognition uses independently seeded source extracts, as specified in the paper. Soundscape uses its original five scene classes and top-three scoring. Historical 360 mixture-recognition results use a different multi-source protocol. Fresh GT: single-source 91.53%, multi-source 91.56%, soundscape 93.94%.

Event semantics checks the top five labels with accepted equivalents; soundscape checks the top three scenes. Multi-source extraction uses four SAM-Audio candidates with FP32 text reranking. Temporal credit requires a semantic match and DeSync ≤ 0.7 s, measured on the first/last 4.8 s. Sustained/transient semantics uses the original audio; multi-source semantics uses each extract. Semantic and temporal scores average sources within each clip, then across clips. PoV semantics/temporal audio is averaged to mono during evaluation. Spatial requires stereo: static/moving compare L/C/R; multi-source uses independent FP32 L/R extraction and scores relative ordering over all source pairs. Spatial reports include `per_pair.tsv` when applicable. Spatial multi-source TSVs preserve historical per-source `separation_seed` values; `--seed` shifts these relative to the default 42.

Depth–loudness uses `--metrics spatial_depth` on the fixed 92 clips in `data/pov/spatial`; it needs only PE-AV. `metadata/depth_loudness.tsv` provides one-second `depth_m` values (`null` = unavailable). Top-10 semantics checks the original input; loudness uses one-second RMS of that audio averaged across channels. The joint score is transition-weighted; the conditional score averages matched clips. Missing windows are omitted before differences; ties earn zero. `per_transition.tsv` exposes the endpoints. This original-audio variant differs from the paper’s source-extracted protocol. GT reference: 71.39%.

`--seed` defaults to 42. Temporal and 360° multi-source extraction seed Python, NumPy, and PyTorch per source; soundscape uses per-clip/retry seeds. Execution errors stop aggregation; semantic misses count as zero. Fresh results can differ from the paper; soundscape reproduction (57% versus 78%) remains under investigation.

Reverberation uses `--data-root data/pov/acoustics --metrics acoustics_reverb`. It checks top-five semantics on the original audio and estimates RT60 with BERP: dry < 0.3 s, high > 0.5 s; the inclusive 0.3–0.5 s interval earns zero. BERP averages channels, resamples to 16 kHz, peak-normalizes, and takes the first 20 s. Reports include raw, semantic, joint, and conditional reverberation scores. GT joint reference: 95.51% (85/89).

Production Quality uses `--data-root data/pov/perceptual_quality --metrics perceptual_quality` and only AudioBox Aesthetics. It scores the original audio, averaging channels and combining 10-second windows by duration. Evaluation uses sorted audio paths and batches of eight. Reports contain per-clip PQ and its mean, directly in PQ units; GT reference: 6.3029.

## Demo

```bash
python demo.py --data-root data \
  --model-config configs/models.json --cache-dir outputs/demo
```

Open `http://127.0.0.1:7860`. Dimensions have separate pages with subtask tabs. Defaults are cached on first use. Temporal shows muted original/masked videos, audio, top-five semantic predictions, and source scores. Replace the audio to evaluate another soundtrack for the annotated video; new temporal videos require masks through the evaluator. Spatial orders tabs as Moving, Static, Multi-source and keeps muted video, GT position lines, audio energy ridges, stereo waveforms, and shared playback controls in one card. Use source buttons to hear the mix or a separated source; detailed timelines and semantic predictions are collapsed. Ridge height follows relative RMS; scoring retains one-second moving windows and whole-clip static/multi-source estimates. Depth–loudness adds synchronized depth/original-audio RMS plots, transition outcomes, top-10 semantics, and original-audio playback. Seed and input changes use separate caches. Acoustics provides dry/high examples with synchronized original media, an RT60 threshold plot, and top-five semantics. Perceptual Quality provides higher/lower PQ examples with synchronized original media and a clip-level score plot. The 360° semantics page adds a draggable panorama, synchronized W playback, four-channel waveforms, and source predictions. W listening is mono; the viewer does not perform binaural rendering. Add `--dimension NAME` or `--track pov|360` to limit the demo.

## Citation

```bibtex
@article{kushwaha2026v2sabench,
  title={V2SA-Bench: A Source-Aware Benchmark for Video-to-Spatial Audio Generation},
  author={Kushwaha, Saksham Singh and Shimada, Kazuki and Saito, Koichi and
          Shibuya, Takashi and Tian, Yapeng and Mitsufuji, Yuki},
  journal={arXiv preprint arXiv:2611.40630},
  year={2026}
}
```
