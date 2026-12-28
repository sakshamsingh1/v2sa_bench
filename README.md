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

PoV semantic evaluation: single-source events, multi-source events, and soundscape.

## Installation

```bash
pip install -r requirements.txt
cp configs/models.example.json configs/models.json
```

Set the Python environments/checkpoints in `configs/models.json` using the official setups for [PE-AV](https://huggingface.co/facebook/pe-av-large), [SAM-Audio](https://github.com/facebookresearch/sam-audio), and [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni). Match soundscape `tensor_parallel_size` to the allocated GPUs.

## Data

```bash
hf download singhsaksham/v2sa_bench --repo-type dataset --local-dir data
```

The release has 108 single-source, 90 multi-source, and 100 soundscape clips. `pov/semantics/` contains videos, GT audio, and task TSVs. `sem_class` is the event-evaluation label list; `class` preserves the original annotation; soundscape uses `scene`.

## Evaluation

```bash
python evaluate_2ch.py --data-root data/pov/semantics \
  --model-config configs/models.json --output outputs/gt
```

Defaults to GT audio. Use `--pred-dir PATH` for replacement WAVs named `<vid>.wav`, `--sample=VIDEO_ID` for one clip, and `--metrics semantic_single semantic_multi soundscape` to select tasks. Results are `summary.tsv`, `per_clip.tsv`, `per_source.tsv`, and `observations.jsonl`; incomplete runs do not receive aggregate scores.

Events check the top five labels, including accepted equivalents. Multi-source audio uses text-only SAM-Audio extraction with four candidates and FP32 reranking; source scores are averaged within each clip, then across clips. Soundscape checks the top three scenes and uses deterministic per-clip/retry seeds derived from `--seed` (default 42).

Known issue: a fresh full soundscape run scored 57% versus the paper's 78%; aggregate reproduction remains under investigation.

## Demo

```bash
python demo.py --data-root data/pov/semantics \
  --model-config configs/models.json --cache-dir outputs/demo
```

Open `http://127.0.0.1:7860`. Three tabs have cached GT defaults, replacement uploads, muted/synchronized video, channel waveforms, predictions, and scores. Runtime outputs are cached separately from the released data.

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
