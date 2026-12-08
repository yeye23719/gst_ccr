import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import pandas as pd
from fastapi_poe.client import get_bot_response
from fastapi_poe.types import ProtocolMessage

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from crmm.gpt_description.prompt_templates import (
    PROMPT_VERSION_LEGACY,
    PROMPT_VERSION_V2,
    build_generation_prompt,
)


async def chat(prompt, api_key: str, bot_name: str):
    response_content = []
    message = ProtocolMessage(role="user", content=prompt)
    while True:
        try:
            async for response in get_bot_response(
                    messages=[message],
                    bot_name=bot_name,
                    api_key=api_key,
            ):
                response_content.append(response.text)
            break
        except Exception as e:
            print(f"Error occurred: {e}")
            print("Retrying in 5 seconds...")
            time.sleep(5)
    return response_content


async def main():
    api_key = os.environ.get(
        'POE_API_KEY',
        'AX7j2wByF-f2OY2i7L17p8rIAWyfraEr4MX8a6GFie4',
    )
    bot_name = os.environ.get('POE_BOT_NAME', 'GPT-3.5-Turbo')

    for i in range(num_sample):
        print('*' * 60)
        row = data.iloc[i]
        if dataset == 'cr':
            name, date = row['Name'], row['Date']
            label = int(row['binaryRating'])
            print(f'{i}: {name} {date} label={label}')
        else:
            name, date = row['Corporation'], row['Rating Date']
            label = int(row['Binary Rating'])
            print(f'{i}: {name} {date} label={label}')

        query = build_generation_prompt(
            dataset,
            row,
            version=prompt_version,
            label=label if prompt_version == PROMPT_VERSION_LEGACY else None,
        )
        print(f'@@QUERY@@ ({prompt_version}):\n{query}')
        print()
        result = await chat(query, api_key, bot_name)
        result = ''.join(result)
        print(f'@@RESPONSE@@: {result}')

        if dataset == 'cr':
            out = pd.DataFrame({
                'Name': [name],
                'Date': [date],
                'Query': [query],
                'GPT_description': [result],
                'prompt_version': [prompt_version],
            })
        else:
            out = pd.DataFrame({
                'Corporation': [name],
                'Rating Date': [date],
                'Query': [query],
                'GPT_description': [result],
                'prompt_version': [prompt_version],
            })

        with open(out_csv, 'a', encoding='utf-8') as f:
            out.to_csv(f, header=f.tell() == 0, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate GPT descriptions via Poe API')
    parser.add_argument('--dataset', type=str, default='cr', choices=['cr', 'cr2'])
    parser.add_argument('--data_type', type=str, default='train')
    parser.add_argument(
        '--prompt_version',
        type=str,
        default=PROMPT_VERSION_V2,
        choices=[PROMPT_VERSION_V2, PROMPT_VERSION_LEGACY],
        help='v2_analyst: structured analysis, no rating in prompt; legacy_summary: original',
    )
    parser.add_argument('--max_samples', type=int, default=None, help='Limit rows for pilot runs')
    parser.add_argument(
        '--output_suffix',
        type=str,
        default='',
        help='e.g. _v2 → train_description_v2.csv',
    )
    args = parser.parse_args()
    dataset = args.dataset
    data_type = args.data_type
    prompt_version = args.prompt_version

    data = pd.read_csv(f'./data/{dataset}/{data_type}.csv', header=0)
    if args.max_samples is not None:
        data = data.head(args.max_samples)
    num_sample = len(data)

    suffix = args.output_suffix or ('_v2' if prompt_version == PROMPT_VERSION_V2 else '')
    out_csv = f'./data/{dataset}/{data_type}_description{suffix}.csv'
    if os.path.exists(out_csv) and args.max_samples is None:
        os.remove(out_csv)

    asyncio.run(main())
