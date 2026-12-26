"""Measure decision latency on the same seeded matches after training completes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_review import play_match
from scripts.evaluate_seeded_review import ReviewEvaluation
from scripts.seeded_reference import RESULTS, match_seed, seed_match, role_rng


def run_latency(output,games=20,seed_base=98001):
    evaluation=ReviewEvaluation()
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in ('BayesianAgent','ConservativeAgent','NashCFRAgent','GeneralistPPO','AdaptiveAgent'):
        cache={}
        for opponent_name in evaluation.pool.names:
            for game in range(games):
                seed=match_seed(seed_base,game);seed_match(seed);position=game%2
                if name=='AdaptiveAgent':
                    evaluation.portfolio.configure('adaptive',seed);policy=evaluation.portfolio
                else:policy=evaluation.pool.agent(name,role_rng(seed,position),cache)
                opponent=evaluation.opponent(opponent_name,seed,1-position)
                result=play_match(policy,opponent,seed,position,true_type=opponent_name,collect_behavior=True)
                rows.append({'agent':name,'opponent':opponent_name,'game':game,'position':position,'seed':seed,
                    **{k:result[k] for k in ('policy_actions','policy_latency_sum_ms','policy_latency_sq_sum_ms',
                          'tracking_actions','tracking_latency_sum_ms','tracking_latency_sq_sum_ms')}})
        print(f'{name}: {len(evaluation.pool.names)*games} matches',flush=True)
    data=pd.DataFrame(rows);data.to_csv(output/'latency_matches.csv',index=False)
    stats=data.groupby('agent')[['policy_actions','policy_latency_sum_ms','policy_latency_sq_sum_ms',
                                 'tracking_actions','tracking_latency_sum_ms','tracking_latency_sq_sum_ms']].sum()
    stats['decision_mean_ms']=stats.policy_latency_sum_ms/stats.policy_actions
    stats['decision_std_ms']=np.sqrt((stats.policy_latency_sq_sum_ms/stats.policy_actions-stats.decision_mean_ms**2).clip(lower=0))
    stats['tracking_mean_ms']=stats.tracking_latency_sum_ms/stats.tracking_actions.replace(0,np.nan)
    stats['combined_ms_per_decision']=(stats.policy_latency_sum_ms+stats.tracking_latency_sum_ms)/stats.policy_actions
    stats.to_csv(output/'latency_summary.csv')
    print(stats[['policy_actions','decision_mean_ms','decision_std_ms','tracking_mean_ms','combined_ms_per_decision']].to_string(float_format=lambda x:f'{x:.4f}'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=RESULTS/'latency');p.add_argument('--games',type=int,default=20);p.add_argument('--seed',type=int,default=98001)
    a=p.parse_args();run_latency(a.output,a.games,a.seed)
