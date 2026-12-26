"""Train a seed-corrected adaptive response library and LSTM classifier.

Every specialist is initialized from the new generalist and fine-tuned against
one reference policy with varied dice. The MCCFR checkpoint is used read-only.
Separate checkpoints are selected exclusively on validation matches.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from liars_dice.agents.ppo_agent import PPOAgent
from liars_dice.agents.adaptive_agent_utils.trajectory_encoder import TrajectoryEncoder
from scripts.train_seeded_classifier import train_classifier
from scripts.evaluate_review import play_match
from scripts.seeded_reference import GENERALIST, LIBRARY, RESULTS, ReferencePool, match_seed, seed_match, role_rng
from scripts.train_ppo_seeded import make_env, initialize_policy, ProgressCallback


def validate_target(checkpoint, pool, name, games, seed_base, output):
    threads = torch.get_num_threads()
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    rows = []
    try:
        torch.set_num_threads(1)
        policy = PPOAgent(model_path=checkpoint)
        cache = {}
        for game in range(games):
            seed = match_seed(seed_base, game)
            seed_match(seed)
            opponent = pool.agent(name, role_rng(seed, 1 - game % 2), cache)
            result = play_match(policy, opponent, seed, game % 2)
            rows.append({'opponent':name,'game':game,'seed':seed,'position':game%2,'won':result['won']})
    finally:
        torch.set_num_threads(threads)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
    data = pd.DataFrame(rows)
    data.to_csv(output, index=False)
    return float(data.won.mean())


def train_expert(pool, name, args, ordinal):
    destination = args.library / f'expert_{name}.zip'
    directory = args.output / 'experts' / name
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / 'summary.json'
    previous_summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    if destination.exists() and previous_summary is not None and not args.extend_existing:
        return previous_summary
    baseline_file = directory / 'generalist_validation.csv'
    if baseline_file.exists():
        baseline = pd.read_csv(baseline_file).won.mean()
    else:
        baseline = validate_target(GENERALIST, pool, name, args.validation_games,
                                   args.validation_seed, baseline_file)
    # The generalist already wins nearly all matches against most heuristics.
    # Reserve longer fine-tuning budgets for difficult head-to-head opponents.
    budget = args.hard_steps if name in ('BayesianAgent','GeneralistPPO','NashCFRAgent') else (
        args.medium_steps if baseline < 0.95 else args.easy_steps)
    if previous_summary is not None and (previous_summary['trained_steps'] >= budget or
                                          previous_summary['specialist_validation'] >= args.target):
        return previous_summary
    weights = np.zeros(len(pool.names))
    weights[pool.names.index(name)] = 1
    seed = args.seed + 1000 * ordinal
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = DummyVecEnv([make_env(pool, weights, seed+i, bid_probabilities=True) for i in range(args.envs)])
    curve = directory / 'validation_curve.csv'
    history = pd.read_csv(curve).to_dict('records') if curve.exists() else []
    saved = sorted(directory.glob('step_*.zip'))
    if saved:
        model = MaskablePPO.load(saved[-1], env=env, device='cpu')
        model.set_random_seed(seed + model.num_timesteps)
    else:
        model = MaskablePPO('MlpPolicy',env,seed=seed,device='cpu',verbose=0,n_steps=256,
                            batch_size=256,n_epochs=5,learning_rate=args.learning_rate,
                            gamma=.99,gae_lambda=.95,ent_coef=args.entropy,
                            policy_kwargs={'net_arch':[256,256]},
                            tensorboard_log=str(directory/'tensorboard'))
        initialize_policy(model, GENERALIST)
    print(f'{name}: generalist {baseline:.1%}, fine-tuning budget {budget:,}',flush=True)
    try:
        if saved and (not history or history[-1]['steps'] < model.num_timesteps):
            validation = validate_target(saved[-1],pool,name,args.validation_games,args.validation_seed,
                                         directory/f'validation_{model.num_timesteps:09d}.csv')
            history.append({'steps':model.num_timesteps,'win_rate':validation})
            pd.DataFrame(history).to_csv(curve,index=False)
        callback=ProgressCallback()
        while model.num_timesteps < budget and (not history or history[-1]['win_rate']<args.target):
            model.learn(total_timesteps=min(args.chunk_steps,budget-model.num_timesteps),
                        reset_num_timesteps=False,callback=callback)
            checkpoint=directory/f'step_{model.num_timesteps:09d}.zip'
            model.save(checkpoint)
            validation=validate_target(checkpoint,pool,name,args.validation_games,args.validation_seed,
                                       directory/f'validation_{model.num_timesteps:09d}.csv')
            history.append({'steps':model.num_timesteps,'win_rate':validation})
            pd.DataFrame(history).to_csv(curve,index=False)
            print(f'  {name}: {model.num_timesteps:,} steps, validation {validation:.1%}',flush=True)
        if not history:
            raise RuntimeError(f'No trained specialist checkpoint for {name}')
        best=max(history,key=lambda row:(row['win_rate'],-row['steps']))
        best_checkpoint=directory/f"step_{int(best['steps']):09d}.zip"
        if destination.exists():
            # An interrupted finalization may already have copied the selected checkpoint.
            if destination.read_bytes()!=best_checkpoint.read_bytes():
                if not args.extend_existing:
                    raise FileExistsError(f'Existing specialist differs: {destination}')
                # Individual step checkpoints remain immutable; preserve the
                # earlier selected copy before updating this run's library entry.
                prior = directory / f"previous_selected_{previous_summary['selected_steps']:09d}.zip"
                if not prior.exists():
                    shutil.copy2(destination, prior)
                replacement = destination.with_suffix('.tmp')
                shutil.copy2(best_checkpoint, replacement)
                replacement.replace(destination)
        else:
            shutil.copy2(best_checkpoint,destination)
        summary={'opponent':name,'generalist_validation':baseline,'specialist_validation':best['win_rate'],
                 'selected_steps':int(best['steps']),'trained_steps':int(model.num_timesteps),'checkpoint':str(destination)}
        summary_path.write_text(json.dumps(summary,indent=2))
        print(f"  Saved {name}: {best['win_rate']:.1%} ({int(best['steps']):,} steps)",flush=True)
        return summary
    finally:
        env.close()


def collect_classifier_data(pool, name, ordinal, args, directory):
    path=directory/f'{name}.npz'
    if path.exists():
        return
    encoder=TrajectoryEncoder()
    features,masks,groups=[],[],[]
    caches=[{},{}]
    for game in range(args.train_games):
        # A different seed range for every opponent; all prefixes of a match
        # retain its group ID so no prefix leaks across the held-out split.
        seed=10**12+args.seed*10**6+ordinal*100_000+game
        seed_match(seed)
        position=game%2
        probe_name='RandomAgent' if (game//2)%2==0 else 'GeneralistPPO'
        probe=pool.agent(probe_name,role_rng(seed,position),caches[0])
        opponent=pool.agent(name,role_rng(seed,1-position),caches[1])
        trajectory=play_match(probe,opponent,seed,position,collect_trajectory=True)['trajectory']
        if len(trajectory)<2:
            continue
        cutoffs=sorted(set([length for length in (2,4,7,15) if length<len(trajectory)]+[len(trajectory)]))
        for length in cutoffs:
            data,mask=encoder.encode_trajectory(trajectory[:length])
            features.append(data);masks.append(mask);groups.append(game)
    if not features:
        raise RuntimeError(f'No trajectories for {name}')
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,features=np.stack(features),masks=np.stack(masks),groups=groups)
    temp.replace(path)
    print(f'{name}: {len(features):,} sequences from {args.train_games:,} matches',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('all','experts','classifier'),default='all')
    parser.add_argument('--output',type=Path,default=RESULTS/'training')
    parser.add_argument('--library',type=Path,default=LIBRARY)
    parser.add_argument('--opponents',nargs='+')
    parser.add_argument('--extend-existing',action='store_true',
                        help='Continue selected specialists up to the configured budget')
    parser.add_argument('--seed',type=int,default=48001)
    parser.add_argument('--validation-seed',type=int,default=81001)
    parser.add_argument('--validation-games',type=int,default=100)
    parser.add_argument('--envs',type=int,default=12)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--chunk-steps',type=int,default=24576)
    parser.add_argument('--easy-steps',type=int,default=73728)
    parser.add_argument('--medium-steps',type=int,default=147456)
    parser.add_argument('--hard-steps',type=int,default=393216)
    parser.add_argument('--target',type=float,default=.98)
    parser.add_argument('--learning-rate',type=float,default=2e-4)
    parser.add_argument('--entropy',type=float,default=.008)
    parser.add_argument('--train-games',type=int,default=1000)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=256)
    args=parser.parse_args()
    if args.validation_games%2 or args.train_games%4:
        parser.error('Validation games must be even, classifier games divisible by four')
    args.output=args.output.resolve();args.library=args.library.resolve()
    args.output.mkdir(parents=True,exist_ok=True);args.library.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    pool=ReferencePool()
    names=pool.specialist_names
    selected=args.opponents or names
    if not set(selected)<=set(names):
        parser.error('Unknown or excluded reference type')
    settings = vars(args).copy()
    settings['output'] = str(args.output)
    settings['library'] = str(args.library)
    settings['generalist_checkpoint'] = str(GENERALIST)
    settings['opponents'] = selected
    for phase in ('experts','classifier') if args.phase == 'all' else (args.phase,):
        manifest = args.output / f'{phase}_configuration.json'
        if not manifest.exists():
            manifest.write_text(json.dumps(settings, indent=2))
    print(f'Classifier and specialist library: {len(names)} reference types',flush=True)
    if args.phase in ('all','experts'):
        reports=[]
        for name in selected:
            reports.append(train_expert(pool,name,args,names.index(name)))
        completed = [json.loads(path.read_text()) for path in (args.output/'experts').glob('*/summary.json')]
        pd.DataFrame(completed).sort_values('opponent').to_csv(args.output/'specialist_training_summary.csv',index=False)
    if args.phase in ('all','classifier'):
        directory=args.output/'trajectories'
        directory.mkdir(exist_ok=True)
        torch.set_num_threads(1)
        for ordinal,name in enumerate(selected):
            collect_classifier_data(pool,name,names.index(name),args,directory)
        torch.set_num_threads(args.threads)
        tracker=train_classifier(selected,directory,args.library/'neural_classifier.pt',args)
        print(f'Classifier saved with {len(tracker.opponent_types)} types.',flush=True)


if __name__=='__main__':
    main()
