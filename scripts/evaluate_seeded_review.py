"""Seed-corrected adaptation, misclassification-cost and unseen-type evaluations."""
import argparse
import csv
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from liars_dice.agents.bayesian_agent import BayesianAgent
from liars_dice.agents.llm_agent import LLMAdversaryAgent
from liars_dice.agents.ppo_agent import PPOAgent
from scripts.evaluate_review import PortfolioEvaluationAgent, play_match, UNSEEN_OPPONENTS
from scripts.seeded_reference import GENERALIST, LIBRARY, RESULTS, PROJECT_ROOT, ReferencePool, match_seed, seed_match, role_rng

CORE=('adaptive','random_specialist','generalist','bayesian')
LLMS=('gpt-4o-mini','gpt-4.1-mini','gpt-5.4-nano')
# Standard token prices in USD per million tokens (input, cached input, output).
# Update this table if the API pricing changes.
LLM_PRICES = {
    'gpt-4o-mini': (0.15, 0.075, 0.60),
    'gpt-4.1-mini': (0.40, 0.10, 1.60),
    'gpt-5.4-nano': (0.20, 0.02, 1.25),
}


def append_llm_usage(output, requested_model, condition, usage):
    path = Path(output) / 'llm_request_usage.csv'
    row = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
           'requested_model': requested_model, 'condition': condition, **usage}
    header = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if header:
            writer.writeheader()
        writer.writerow(row)


def summarize_llm_usage(output):
    """Estimate cost from recorded API usage, including incomplete matches."""
    path = Path(output) / 'llm_request_usage.csv'
    if not path.exists():
        return None
    usage = pd.read_csv(path)
    for model, (input_price, cached_price, output_price) in LLM_PRICES.items():
        rows = usage.requested_model == model
        cached = usage.loc[rows, 'cached_input_tokens']
        uncached = usage.loc[rows, 'input_tokens'] - cached
        usage.loc[rows, 'estimated_cost_usd'] = (
            uncached * input_price + cached * cached_price
            + usage.loc[rows, 'output_tokens'] * output_price
        ) / 1_000_000
    summary = usage.groupby(['requested_model', 'condition']).agg(
        requests=('response_id', 'size'), input_tokens=('input_tokens', 'sum'),
        output_tokens=('output_tokens', 'sum'), estimated_cost_usd=('estimated_cost_usd', 'sum'))
    summary.to_csv(Path(output) / 'llm_usage_summary.csv')
    return summary


class ReviewEvaluation:
    def __init__(self,library=LIBRARY):
        torch.set_num_threads(1)
        self.library=Path(library).resolve()
        self.pool=ReferencePool()
        self.portfolio=PortfolioEvaluationAgent(classifier_path=str(self.library/'neural_classifier.pt'),
                                                experts_dir=str(self.library),generalist_path=str(GENERALIST))
        if set(self.portfolio.experts)!=set(self.pool.specialist_names):
            raise RuntimeError('Trained library does not match reference types')
        self.generalist=PPOAgent(model_path=GENERALIST)
        self.cache={}
        self.unseen_cache={}

    def opponent(self,name,seed,position):
        if name in UNSEEN_OPPONENTS:
            cls=UNSEEN_OPPONENTS[name]
            if name in ('RoundSwitchingAgent','ScoreSwitchingAgent'):
                if name not in self.unseen_cache:
                    self.unseen_cache[name]=cls(ppo_path=GENERALIST)
                return self.unseen_cache[name]
            return cls()
        return self.pool.agent(name,role_rng(seed,position),self.cache)

    def rows(self,name,condition,games,seed_base,specialist=None,llm=None,start_game=0):
        for game in range(start_game,games):
            seed=match_seed(seed_base,game);seed_match(seed);torch.manual_seed(seed%2**63)
            position=game%2
            if condition=='generalist':policy=self.generalist
            elif condition=='bayesian':policy=BayesianAgent()
            else:
                self.portfolio.configure(condition,seed,specialist)
                policy=self.portfolio
            opponent=llm if llm is not None else self.opponent(name,seed,1-position)
            result=play_match(policy,opponent,seed,position,true_type=name,collect_behavior=True)
            result.pop('trajectory')
            yield {'opponent':name,'condition':condition,'specialist':specialist or '',
                   'game':game,'seed':seed,'position':position,**result}


def summarize(output,phase):
    paths=sorted((output/phase).glob('*.csv'))
    if not paths:return None
    matches=pd.concat([pd.read_csv(path,keep_default_na=False) for path in paths],ignore_index=True)
    matches.to_csv(output/f'{phase}_matches.csv',index=False)
    groups=['opponent','condition','specialist']
    summary=matches.groupby(groups).agg(games=('won','size'),wins=('won','sum'),win_rate=('won','mean'),
                                       invalid_llm_rounds=('invalid_llm_rounds','sum'))
    for position in (0,1):
        summary[f'p{position}_win_rate']=matches[matches.position==position].groupby(groups).won.mean()
    p,n=summary.win_rate,summary.games
    center=(p+1.96**2/(2*n))/(1+1.96**2/n)
    margin=1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/(1+1.96**2/n)
    summary['ci95_low']=(center-margin).clip(0,1);summary['ci95_high']=(center+margin).clip(0,1)
    summary.reset_index().to_csv(output/f'{phase}_summary.csv',index=False)
    if phase=='matrix':
        matrix=summary.reset_index().pivot(index='opponent',columns='specialist',values='win_rate')
        matrix.to_csv(output/'specialist_matrix.csv')
        costs=[]
        for name in matrix.index.intersection(matrix.columns):
            correct=matrix.loc[name,name];wrong=matrix.loc[name].drop(name).dropna()
            costs.append({'opponent':name,'correct_specialist':correct,'mean_wrong_specialist':wrong.mean(),
                          'worst_wrong_specialist':wrong.min(),'worst_wrong_name':wrong.idxmin(),
                          'uniform_random_specialist':matrix.loc[name].mean(),'mean_cost':correct-wrong.mean(),
                          'worst_cost':correct-wrong.min()})
        pd.DataFrame(costs).to_csv(output/'misclassification_cost.csv',index=False)
    if phase=='core':
        adaptive=matches[matches.condition=='adaptive'].copy()
        adaptive['identified']=adaptive.final_prediction==adaptive.opponent
        adaptive['first_correct_step']=pd.to_numeric(adaptive.first_correct_step,errors='coerce')
        ids=adaptive.groupby('opponent').agg(games=('won','size'),win_rate=('won','mean'),
                final_id_accuracy=('identified','mean'),correct_decisions=('correct_specialist_decisions','sum'),
                specialist_decisions=('specialist_decisions','sum'),all_decisions=('decisions','sum'),
                first_correct_mean=('first_correct_step','mean'),first_correct_std=('first_correct_step','std'),
                first_correct_median=('first_correct_step','median'),ever_correct=('first_correct_step','count'))
        ids['correct_decision_fraction']=ids.correct_decisions/ids.all_decisions
        ids['correct_specialist_fraction']=ids.correct_decisions/ids.specialist_decisions.replace(0,np.nan)
        ids.to_csv(output/'identification_summary.csv')
        latency=matches.groupby('condition')[['policy_actions','policy_latency_sum_ms','policy_latency_sq_sum_ms']].sum()
        latency['mean_ms']=latency.policy_latency_sum_ms/latency.policy_actions
        latency['std_ms']=np.sqrt((latency.policy_latency_sq_sum_ms/latency.policy_actions-latency.mean_ms**2).clip(lower=0))
        latency[['policy_actions','mean_ms','std_ms']].to_csv(output/'latency.csv')
    print(matches.groupby('condition').won.agg(games='size',wins='sum',win_rate='mean').to_string(),flush=True)
    return summary


def run_evaluation(phase,output=RESULTS/'adaptation',games=200,seed_base=95001,opponents=None,library=LIBRARY,
                   client=None,llm_conditions=('adaptive','generalist','bayesian'),llm_agent_cls=None):
    if games<2 or games%2:raise ValueError('Use an even positive match count')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    directory=output/phase;directory.mkdir(exist_ok=True)
    settings=directory/'settings.txt'
    parameters=f'games={games}\nseed={seed_base}\nlibrary={Path(library).resolve()}\n'
    if llm_agent_cls is not None:
        parameters += f'llm_agent={llm_agent_cls.__name__}\n'
    if settings.exists() and settings.read_text()!=parameters:raise ValueError('Existing run settings differ')
    settings.write_text(parameters)
    evaluation=ReviewEvaluation(library)
    if phase=='llm':
        if client is None:raise ValueError('Supply an initialized OpenAI client')
        try:
            for name in opponents or LLMS:
                for condition in llm_conditions:
                    def record_usage(usage):
                        append_llm_usage(output, name, condition, usage)

                    agent_class = llm_agent_cls or LLMAdversaryAgent
                    llm = agent_class(client, model=name, temperature=.7,
                                      usage_callback=record_usage)
                    path=directory/f'{name}_{condition}.csv'
                    saved = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame()
                    completed = len(saved)
                    if completed and (saved.game.tolist() != list(range(completed)) or completed > games):
                        raise ValueError(f'Existing match indices or target size differ: {path}')
                    for row in evaluation.rows(name,condition,games,seed_base,llm=llm,start_game=completed):
                        if llm_agent_cls is not None:
                            row.update(llm.metrics())
                            # Keep the completed match and assessment trace together, even on interruption.
                            saved = pd.concat([saved, pd.DataFrame([row])], ignore_index=True)
                            temp = path.with_suffix('.tmp')
                            saved.to_csv(temp, index=False)
                            temp.replace(path)
                        else:
                            pd.DataFrame([row]).to_csv(path,mode='a',header=not path.exists(),index=False)
                        print(f'{name} {condition}: {row["game"]+1}/{games}',flush=True)
                    summarize(output,phase)
        finally:
            # Emit partial results and usage even if API credit is exhausted during a match.
            summarize(output, phase)
            usage_summary = summarize_llm_usage(output)
            if usage_summary is not None:
                print('\nRecorded API token usage (since usage logging was enabled):')
                print(usage_summary.to_string(float_format=lambda value: f'{value:.4f}'))
        return summarize(output,phase)
    if phase=='matrix':names=evaluation.pool.specialist_names
    elif phase=='unseen':names=sorted(UNSEEN_OPPONENTS)
    elif phase=='core':names=evaluation.pool.names
    else:raise ValueError(phase)
    if opponents is not None:
        if not set(opponents)<=set(names):raise ValueError('Unknown opponent')
        names=opponents
    for index,name in enumerate(names,1):
        path=directory/f'{name}.csv'
        if path.exists():continue
        if phase=='matrix':
            conditions=[('fixed_specialist',expert) for expert in evaluation.pool.specialist_names]
        else:
            conditions=[(condition,None) for condition in CORE]
            if phase=='core' and name in evaluation.pool.specialist_names:
                conditions.append(('oracle',name))
        rows=[]
        for condition,specialist in conditions:
            rows.extend(evaluation.rows(name,condition,games,seed_base,specialist))
        temp=path.with_suffix('.tmp');pd.DataFrame(rows).to_csv(temp,index=False);temp.replace(path)
        print(f'{phase}: {index}/{len(names)} {name}, {len(rows)} matches',flush=True)
    return summarize(output,phase)


def local_openai_client():
    """Read the key in memory; never include it in notebook outputs or results."""
    from openai import OpenAI
    key=os.environ.get('OPENAI_API_KEY')
    if not key:
        path=PROJECT_ROOT.parent/'nueronudnik-assistant/.env'
        if path.exists():
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                if '=' in line and line.split('=',1)[0].strip()=='OPENAI_API_KEY':
                    key=line.split('=',1)[1].strip().strip('"\'');break
    if not key:raise RuntimeError('Set OPENAI_API_KEY in the local environment')
    return OpenAI(api_key=key,timeout=45,max_retries=2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('core','matrix','unseen','llm'),required=True)
    parser.add_argument('--output',type=Path,default=RESULTS/'adaptation')
    parser.add_argument('--library',type=Path,default=LIBRARY)
    parser.add_argument('--games',type=int,default=200)
    parser.add_argument('--seed',type=int,default=95001)
    parser.add_argument('--opponents',nargs='+')
    args=parser.parse_args()
    client=local_openai_client() if args.phase=='llm' else None
    run_evaluation(args.phase,args.output,args.games,args.seed,args.opponents,args.library,client)


if __name__=='__main__':main()
