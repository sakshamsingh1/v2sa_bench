"""Evaluation model workers, each in its configured Python environment."""
import argparse
import hashlib
import json
from pathlib import Path


def soundscape_seed(seed, vid, attempt=0):
    """Stable per-clip sampling, independent of request order and output paths."""
    key = json.dumps([seed, vid, attempt], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def separation_seed(seed, key, prompt):
    payload = '|'.join(map(str, [*key, prompt]))
    if seed != 42:
        payload = f'{seed}|' + payload
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], 'little')


def seed_everything(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_task(task, config, taxonomy, seed=1234):
    import torch
    import torchaudio
    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')

    def load_audio(path, rate=None):
        audio, sr = torchaudio.load(str(path))
        if rate and sr != rate:
            audio = torchaudio.functional.resample(audio, sr, rate)
            sr = rate
        return audio, sr

    if task == 'semantic':
        from transformers import PeAudioVideoModel, PeAudioVideoProcessor
        checkpoint = config.get('checkpoint', 'facebook/pe-av-large')
        model = PeAudioVideoModel.from_pretrained(checkpoint).to(device).float().eval()
        processor = PeAudioVideoProcessor.from_pretrained(checkpoint)
        vocab = taxonomy['vocabulary']
        embeddings = []
        with torch.inference_mode():
            for start in range(0, len(vocab), 128):
                text = processor(text=[f'I hear {label} in this audio' for label in vocab[start:start+128]],
                                 return_tensors='pt', padding=True, truncation=True).to(device)
                embeddings.append(model.audio_model.text_audio_head(
                    model.audio_model.text_model(**text).last_hidden_state[:, 0]))
        text_embeddings = torch.cat(embeddings)

        def semantic(item):
            inputs = processor(audio=[item['audio']], return_tensors='pt', padding=True).to(device)
            with torch.inference_mode():
                audio = model.get_audio_embeds(**inputs)
                indices = (audio @ text_embeddings.T).topk(10, dim=1).indices[0].tolist()
            return {'pred_classes': [vocab[i] for i in indices]}
        return semantic

    if task == 'separate':
        import os
        from sam_audio import SAMAudio, SAMAudioProcessor
        cache_root = Path(config.get('cache_root', Path.home() / '.cache/v2sa')).expanduser()
        cache_root.mkdir(parents=True, exist_ok=True)
        os.chdir(cache_root)
        checkpoint = config.get('checkpoint', 'facebook/sam-audio-large-tv')
        model = SAMAudio.from_pretrained(checkpoint).to(device).eval()
        processor = SAMAudioProcessor.from_pretrained(checkpoint)
        if config.get('precision', 'fp16') not in {'fp16', 'fp32'}:
            raise ValueError('SAM-Audio precision must be fp16 or fp32')
        model.visual_ranker = None

        class FP32TextRanker(torch.nn.Module):
            def __init__(self, ranker):
                super().__init__(); self.ranker = ranker

            def forward(self, **kwargs):
                for key in ('extracted_audio', 'input_audio'):
                    if key in kwargs:
                        kwargs[key] = [x.float() for x in kwargs[key]]
                with torch.autocast('cuda', enabled=False):
                    scores = self.ranker(**kwargs)
                if not torch.isfinite(scores).all():
                    raise FloatingPointError('Non-finite text reranking scores')
                return scores

        model.text_ranker = FP32TextRanker(model.text_ranker)

        def separate(item):
            from contextlib import nullcontext
            audio, sr = load_audio(item['audio'], processor.audio_sampling_rate)
            channels = [channel.unsqueeze(0) for channel in audio] if item.get('independent_channels') else [audio.mean(0, keepdim=True)]
            prompt = taxonomy['source_prompts'][item['label']]
            if 'seed_offset' in item:
                seed_everything((seed + item['seed_offset']) % 2**32)
            elif 'seed_key' in item:
                source_seed = separation_seed(seed, item['seed_key'], prompt)
                seed_everything(source_seed)
            inputs = processor(audios=channels, descriptions=[prompt] * len(channels)).to(device)
            fp16 = item.get('precision', config.get('precision', 'fp16')) == 'fp16' and str(device).startswith('cuda')
            autocast = torch.autocast('cuda', dtype=torch.float16) if fp16 else nullcontext()
            with torch.inference_mode(), autocast:
                result = model.separate(inputs, predict_spans=False, reranking_candidates=4)
            separated = torch.cat([a.reshape(1, -1) for a in result.target], dim=0).float().cpu()
            if not torch.isfinite(separated).all():
                raise FloatingPointError('Non-finite extracted audio')
            torchaudio.save(item['output_audio'], separated, processor.audio_sampling_rate)
            prediction = {'source_audio': item['output_audio']}
            if 'seed_key' in item:
                prediction['source_seed'] = source_seed
            if item.get('independent_channels'):
                prediction.update(source_seed=(seed + item['seed_offset']) % 2**32, separation_precision='fp16' if fp16 else 'fp32')
            return prediction
        return separate

    if task == 'quality':
        from .quality import QualityEstimator
        return QualityEstimator(config)

    if task == 'reverb':
        from .reverb import ReverberationEstimator
        return ReverberationEstimator(config, device)

    if task == 'temporal':
        from .sync import Synchronizer
        from .video import masked_video
        synchronizer = Synchronizer(config, device)

        def temporal(item):
            masked_video(item['video'], item['masks'], item['output_video'], crop=item['crop'], prefix=item.get('mask_prefix', ''))
            return {'masked_video': item['output_video'], **synchronizer(item['output_video'], item['audio'])}
        return temporal
    if task == 'soundscape':
        from transformers import Qwen3OmniMoeProcessor
        from qwen_omni_utils import process_mm_info
        from vllm import LLM, SamplingParams
        checkpoint = config.get('checkpoint', 'Qwen/Qwen3-Omni-30B-A3B-Thinking')
        processor = Qwen3OmniMoeProcessor.from_pretrained(checkpoint)
        model = LLM(model=checkpoint, dtype='bfloat16', tensor_parallel_size=config.get('tensor_parallel_size', 1),
                    gpu_memory_utilization=config.get('gpu_memory_utilization', .9),
                    limit_mm_per_prompt={'audio': 1}, max_num_seqs=1, max_model_len=32768,
                    seed=seed, mm_encoder_attn_backend='TORCH_SDPA', hf_overrides={'enable_audio_output': False})
        from .metrics import SCENES
        track = config.get('track', 'pov')
        if track not in SCENES:
            raise ValueError(f'Unknown soundscape track: {track}')
        filename = 'soundscape-360-prompt.txt' if track == '360' else 'soundscape-prompt.txt'
        prompt = (Path(__file__).parent / 'assets' / filename).read_text()
        classes = set(SCENES[track])

        def soundscape(item):
            messages = [{'role': 'user', 'content': [{'type': 'audio', 'audio': item['audio']},
                                                     {'type': 'text', 'text': prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            audios, _, _ = process_mm_info(messages, use_audio_in_video=False)
            for attempt in range(4):  # Initial request plus three format retries.
                clip_seed = soundscape_seed(seed, item['vid'], attempt)
                sampling = SamplingParams(temperature=.6, top_p=.95, top_k=20,
                                          repetition_penalty=1.05, max_tokens=4096, seed=clip_seed)
                response = model.generate([{'prompt': text, 'multi_modal_data': {'audio': audios}}],
                                          sampling_params=sampling, use_tqdm=False)[0].outputs[0].text
                try:
                    answer = response.split('</think>')[-1]
                    parsed = json.loads(answer[answer.index('{'):answer.rindex('}')+1])
                    predictions = parsed['class_pred']
                    if (not isinstance(predictions, list) or len(predictions) != 5
                            or not all(isinstance(p, str) for p in predictions)
                            or len(set(predictions)) != 5 or not set(predictions) <= classes):
                        raise ValueError(f'Invalid ranked scene labels: {predictions}')
                    return {'scene_predictions': predictions, 'scene_reason': parsed.get('reason', ''),
                            'scene_seed': clip_seed, 'scene_attempts': attempt + 1}
                except (ValueError, KeyError, TypeError) as error:
                    if attempt == 3:
                        raise ValueError(f'Soundscape output invalid after 4 attempts: {item["vid"]}') from error
        return soundscape
    raise ValueError(f'Unknown model task: {task}')


def predict_items(task, items, predict, batch_size=8):
    """Keep historical quality batches while returning predictions in input order."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Model batch_size must be a positive integer.')
    order = sorted(range(len(items)), key=lambda i: Path(items[i]['audio']).name) if task == 'quality' else list(range(len(items)))
    size = batch_size if task == 'quality' else 1
    results = [None] * len(items)
    for start in range(0, len(order), size):
        indices = order[start:start + size]
        print(f'{task}: {start + len(indices)}/{len(items)}', flush=True)
        try:
            predictions = predict([items[i] for i in indices]) if task == 'quality' else [predict(items[indices[0]])]
            if len(predictions) != len(indices):
                raise RuntimeError('Model returned an incomplete batch.')
        except Exception as error:
            print(f'ERROR: {type(error).__name__}: {error}', flush=True)
            predictions = [{'error': f'{type(error).__name__}: {error}'} for _ in indices]
        for index, prediction in zip(indices, predictions):
            results[index] = prediction
        yield results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['semantic', 'separate', 'soundscape', 'temporal', 'reverb', 'quality'], required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.input.read_text())
    seed_everything(request['seed'])
    taxonomy = json.loads((Path(__file__).parent / 'assets/taxonomy.json').read_text())
    settings = dict(request['config'])
    predict = load_task(args.task, settings, taxonomy, seed=request['seed'])
    results = []
    for results in predict_items(args.task, request['items'], predict, settings.get('batch_size', 8)):
        # Retain completed results if the worker is interrupted.
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(results, allow_nan=False) + '\n')
        temporary.replace(args.output)
    args.output.write_text(json.dumps(results, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
