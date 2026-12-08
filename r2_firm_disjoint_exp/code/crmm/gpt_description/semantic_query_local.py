"""Generate GPT descriptions locally with Qwen2.5 (v2_analyst prompt)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from crmm.gpt_description.prompt_templates import (
    PROMPT_VERSION_LEGACY,
    PROMPT_VERSION_V2,
    build_generation_prompt,
)

DEFAULT_MODEL_PATH = '/root/autodl-tmp/models/Qwen2.5-14B-Instruct-AWQ'


def _id_cols(dataset: str) -> list[str]:
    if dataset == 'cr':
        return ['Name', 'Date']
    return ['Corporation', 'Rating Date']


def _load_done_keys(out_csv: Path, dataset: str) -> set[tuple[str, str]]:
    if not out_csv.exists() or out_csv.stat().st_size == 0:
        return set()
    cols = _id_cols(dataset)
    done = pd.read_csv(out_csv, usecols=cols)
    if dataset == 'cr':
        return set(zip(done['Name'].astype(str), done['Date'].astype(str)))
    return set(zip(done['Corporation'].astype(str), done['Rating Date'].astype(str)))


def _row_key(dataset: str, row) -> tuple[str, str]:
    if dataset == 'cr':
        return str(row['Name']), str(row['Date'])
    return str(row['Corporation']), str(row['Rating Date'])


def _build_chat_prompt(tokenizer, user_prompt: str) -> str:
    messages = [{'role': 'user', 'content': user_prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


class TransformersBackend:
    def __init__(self, model_path: str):
        print(f'[backend=transformers] Loading {model_path} ...')
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map='auto',
            trust_remote_code=True,
        )
        self.model.eval()
        print(f'[backend=transformers] Ready on {self.model.device}')

    def generate(
        self,
        user_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        chat_prompt = _build_chat_prompt(self.tokenizer, user_prompt)
        inputs = self.tokenizer(chat_prompt, return_tensors='pt').to(self.model.device)
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0, inputs['input_ids'].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class VllmBackend:
    def __init__(self, model_path: str, max_model_len: int, gpu_memory_utilization: float):
        from vllm import LLM

        print(f'[backend=vllm] Loading {model_path} ...')
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.llm = LLM(
            model=model_path,
            trust_remote_code=True,
            quantization='awq',
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        print('[backend=vllm] Ready')

    def generate(
        self,
        user_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        from vllm import SamplingParams

        chat_prompt = _build_chat_prompt(self.tokenizer, user_prompt)
        if temperature > 0:
            params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_new_tokens,
            )
        else:
            params = SamplingParams(temperature=0, max_tokens=max_new_tokens)
        outputs = self.llm.generate([chat_prompt], params)
        return outputs[0].outputs[0].text.strip()


def _make_backend(args) -> TransformersBackend | VllmBackend:
    if args.backend == 'vllm':
        return VllmBackend(
            args.model_path,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    return TransformersBackend(args.model_path)


def main():
    parser = argparse.ArgumentParser(description='Generate descriptions with local Qwen')
    parser.add_argument('--dataset', type=str, default='cr', choices=['cr', 'cr2'])
    parser.add_argument('--data_type', type=str, default='train')
    parser.add_argument(
        '--prompt_version',
        type=str,
        default=PROMPT_VERSION_V2,
        choices=[PROMPT_VERSION_V2, PROMPT_VERSION_LEGACY],
    )
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--output_suffix', type=str, default='_v2_qwen')
    parser.add_argument('--model_path', type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        '--backend',
        type=str,
        default='transformers',
        choices=['transformers', 'vllm'],
    )
    parser.add_argument('--max_new_tokens', type=int, default=384)
    parser.add_argument('--max_model_len', type=int, default=8192)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.92)
    parser.add_argument('--temperature', type=float, default=0.3)
    parser.add_argument('--top_p', type=float, default=0.9)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument(
        '--timing_log',
        type=str,
        default=None,
        help='Per-row timing CSV (default: logs/{dataset}_{data_type}{suffix}_timing.csv)',
    )
    args = parser.parse_args()

    data_path = _PROJECT_ROOT / 'data' / args.dataset / f'{args.data_type}.csv'
    suffix = args.output_suffix or ('_v2' if args.prompt_version == PROMPT_VERSION_V2 else '')
    out_csv = _PROJECT_ROOT / 'data' / args.dataset / f'{args.data_type}_description{suffix}.csv'
    timing_log = (
        Path(args.timing_log)
        if args.timing_log
        else _PROJECT_ROOT / 'logs' / f'{args.dataset}_{args.data_type}{suffix}_timing.csv'
    )
    timing_log.parent.mkdir(parents=True, exist_ok=True)

    if args.overwrite and out_csv.exists():
        out_csv.unlink()

    data = pd.read_csv(data_path, header=0)
    if args.max_samples is not None:
        data = data.head(args.max_samples)

    done_keys = set() if args.no_resume or args.overwrite else _load_done_keys(out_csv, args.dataset)
    print(f'Resume: skipping {len(done_keys)} existing rows')

    backend = _make_backend(args)
    print(f'Generating {len(data)} rows -> {out_csv}')
    print(f'Per-row timing log -> {timing_log}')

    for i, row in tqdm(data.iterrows(), total=len(data), desc=f'{args.dataset}/{args.data_type}'):
        name, date = _row_key(args.dataset, row)
        if (name, date) in done_keys:
            continue

        if args.dataset == 'cr':
            label = int(row['binaryRating'])
        else:
            label = int(row['Binary Rating'])

        query = build_generation_prompt(
            args.dataset,
            row,
            version=args.prompt_version,
            label=label if args.prompt_version == PROMPT_VERSION_LEGACY else None,
        )

        t0 = time.perf_counter()
        result = ''
        for attempt in range(1, args.retries + 1):
            try:
                result = backend.generate(
                    query,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                if result:
                    break
            except Exception as exc:
                print(f'[{i}] attempt {attempt} failed: {exc}', flush=True)
                time.sleep(2 * attempt)
        gen_seconds = time.perf_counter() - t0

        if not result:
            print(f'[{i}] skipped after {args.retries} failures: {name} {date}', flush=True)
            continue

        word_count = len(result.split())
        print(
            f'[{i}] {name} | {date} | {gen_seconds:.1f}s | {word_count} words',
            flush=True,
        )

        if args.dataset == 'cr':
            out = pd.DataFrame({
                'Name': [name],
                'Date': [date],
                'Query': [query],
                'GPT_description': [result],
                'prompt_version': [args.prompt_version],
                'gen_seconds': [round(gen_seconds, 2)],
            })
            timing_row = pd.DataFrame({
                'row_index': [i],
                'Name': [name],
                'Date': [date],
                'gen_seconds': [round(gen_seconds, 2)],
                'word_count': [word_count],
                'backend': [args.backend],
            })
        else:
            out = pd.DataFrame({
                'Corporation': [name],
                'Rating Date': [date],
                'Query': [query],
                'GPT_description': [result],
                'prompt_version': [args.prompt_version],
                'gen_seconds': [round(gen_seconds, 2)],
            })
            timing_row = pd.DataFrame({
                'row_index': [i],
                'Corporation': [name],
                'Rating Date': [date],
                'gen_seconds': [round(gen_seconds, 2)],
                'word_count': [word_count],
                'backend': [args.backend],
            })

        write_header = not out_csv.exists() or out_csv.stat().st_size == 0
        with open(out_csv, 'a', encoding='utf-8') as f:
            out.to_csv(f, header=write_header, index=False)

        write_timing_header = not timing_log.exists() or timing_log.stat().st_size == 0
        with open(timing_log, 'a', encoding='utf-8') as f:
            timing_row.to_csv(f, header=write_timing_header, index=False)

        done_keys.add((name, date))


if __name__ == '__main__':
    main()
