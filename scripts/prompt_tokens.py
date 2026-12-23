"""Show the main notebook's prompt-level token features and summary."""

import pandas as pd
import tiktoken


def main():
    prompts = (pd.read_parquet('data/completions.parquet', columns=['instruction_id', 'source', 'instruction'])
               .drop_duplicates('instruction_id').reset_index(drop=True))
    texts = prompts['instruction'].fillna('').tolist()
    cl100k = tiktoken.get_encoding('cl100k_base')
    o200k = tiktoken.get_encoding('o200k_base')
    prompts['n_tokens_cl100k'] = [len(cl100k.encode(text, disallowed_special=())) for text in texts]
    prompts['n_tokens_o200k'] = [len(o200k.encode(text, disallowed_special=())) for text in texts]
    print(prompts.head())
    print(prompts[['n_tokens_cl100k', 'n_tokens_o200k']].agg(
        ['sum', 'median', lambda s: s.quantile(.9), 'max']).rename(index={'<lambda>': 'p90'}))


if __name__ == '__main__':
    main()
