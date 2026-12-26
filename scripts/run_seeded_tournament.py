"""Role-balanced fixed-policy tournament with independent dice and agent seeds."""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
import numpy as np
import torch

from scripts.evaluate_review import play_match
from scripts.seeded_reference import ReferencePool, RESULTS, match_seed, seed_match, role_rng


def run_tournament(output, games_per_pair=400, seed_base=93001):
    if games_per_pair < 2 or games_per_pair % 2:
        raise ValueError('Use an even positive match count')
    torch.set_num_threads(1)
    pool = ReferencePool(include_original=True)
    output.mkdir(parents=True, exist_ok=True)
    pair_dir = output / 'pairs'
    pair_dir.mkdir(exist_ok=True)
    cache = [{}, {}]
    settings = output / 'settings.txt'
    config = f'games={games_per_pair}\nseed={seed_base}\nplayers={",".join(pool.names)}\n'
    if settings.exists() and settings.read_text() != config:
        raise ValueError('Existing tournament settings differ')
    settings.write_text(config)
    pairs = list(combinations(pool.names, 2))
    for index, (left, right) in enumerate(pairs, 1):
        path = pair_dir / f'{left}__{right}.csv'
        if path.exists() and "steps" in pd.read_csv(path, nrows=0).columns:
            continue
        rows = []
        for game in range(games_per_pair):
            seed = match_seed(seed_base, game)
            seed_match(seed)
            position = game % 2
            a = pool.agent(left, role_rng(seed, position), cache[position])
            b = pool.agent(right, role_rng(seed, 1-position), cache[1-position])
            result = play_match(a, b, seed, position, collect_behavior=True)
            rows.append({'agent_a': left, 'agent_b': right, 'game': game, 'seed': seed,
                          'position_a': position, 'a_won': result['won'], 'rounds': result['rounds'],
                         **{key: result[key] for key in ('steps','bids','calls','bluffs','policy_actions',
                                'opponent_actions','policy_latency_sum_ms','opponent_latency_sum_ms',
                                'policy_latency_sq_sum_ms','opponent_latency_sq_sum_ms')}})
        temp = path.with_suffix('.tmp')
        pd.DataFrame(rows).to_csv(temp, index=False)
        temp.replace(path)
        if index % 10 == 0 or index == len(pairs):
            print(f'Tournament {index}/{len(pairs)} pairs complete', flush=True)
    matches = pd.concat([pd.read_csv(path) for path in sorted(pair_dir.glob('*.csv'))], ignore_index=True)
    if len(matches) != len(pairs) * games_per_pair:
        raise ValueError('Missing tournament matches')
    matches.to_csv(output / 'matches.csv', index=False)
    a = matches.rename(columns={'agent_a':'agent','agent_b':'opponent','a_won':'won','position_a':'position',
                               'policy_actions':'actions','policy_latency_sum_ms':'latency_sum_ms',
                               'policy_latency_sq_sum_ms':'latency_sq_sum_ms'})
    b = matches.rename(columns={'agent_b':'agent','agent_a':'opponent','a_won':'won','position_a':'position',
                               'opponent_actions':'actions','opponent_latency_sum_ms':'latency_sum_ms',
                               'opponent_latency_sq_sum_ms':'latency_sq_sum_ms'})
    b['won'] = 1 - b['won']
    b['position'] = 1 - b['position']
    both = pd.concat([a,b], ignore_index=True)
    pair_summary = both.groupby(['agent','opponent']).won.agg(games='size',wins='sum',win_rate='mean')
    pair_summary.to_csv(output / 'pair_summary.csv')
    pair_summary.win_rate.unstack().to_csv(output / 'win_rate_matrix.csv')
    both.groupby(['agent','opponent','position']).won.agg(games='size',wins='sum',win_rate='mean').to_csv(output/'role_summary.csv')
    summary = both.groupby('agent').won.agg(games='size',wins='sum',win_rate='mean')
    summary['p0_win_rate'] = both[both.position == 0].groupby('agent').won.mean()
    summary['p1_win_rate'] = both[both.position == 1].groupby('agent').won.mean()
    behavior = both.groupby('agent')[['steps','bids','calls','bluffs']].mean().add_prefix('avg_')
    latency = both.groupby('agent')[['actions','latency_sum_ms','latency_sq_sum_ms']].sum()
    latency['mean_ms'] = latency.latency_sum_ms / latency.actions
    latency['std_ms'] = np.sqrt((latency.latency_sq_sum_ms / latency.actions - latency.mean_ms**2).clip(lower=0))
    latency[['actions','mean_ms','std_ms']].to_csv(output / 'latency.csv')
    summary = summary.join(behavior).sort_values('win_rate',ascending=False)
    summary[['win_rate','avg_steps','avg_bids','avg_calls','avg_bluffs']].corr().to_csv(output/'behavior_correlation.csv')
    summary.to_csv(output / 'agent_summary.csv')
    print(summary.to_string(formatters={column: lambda x: f'{x:.1%}' for column in
                                       ('win_rate', 'p0_win_rate', 'p1_win_rate')},
                            float_format=lambda x: f'{x:.2f}'), flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=RESULTS/'tournament')
    parser.add_argument('--games',type=int,default=400)
    parser.add_argument('--seed',type=int,default=93001)
    args=parser.parse_args()
    run_tournament(args.output,args.games,args.seed)


if __name__=='__main__':
    main()
