"""Reproducible zero-shot transfer to 3- and 4-player Liar's Dice.

The original engine supports two players. This evaluator extends the same
round-winner-starts-next-round and loser-loses-a-die rules to active seats in
cyclic order, until a single player remains. The PPO checkpoint is frozen.
"""
import argparse
from itertools import permutations
from pathlib import Path
import random
from types import SimpleNamespace

import pandas as pd
import torch

from liars_dice.core.actions import BidAction, CallLiarAction
from liars_dice.core.config import GameConfig
from liars_dice.core.dice import roll_n
from liars_dice.core.rules import count_matches
from scripts.seeded_reference import ReferencePool, RESULTS, match_seed, seed_match, role_rng
from scripts.evaluate_review import play_match


CONFIGURATIONS={
    '3_heuristics':('BayesianAgent','ConservativeAgent','ProbabilityMaxRaiseAgent'),
    '3_with_ppo':('BayesianAgent','ConservativeAgent','GeneralistPPO'),
    '4_with_ppo':('BayesianAgent','ConservativeAgent','ProbabilityMaxRaiseAgent','GeneralistPPO'),
}


def multiplayer_match(agents,seed):
    num_players=len(agents)
    cfg=GameConfig(num_players=num_players,total_dice=5,rng_seed=seed)
    rng=random.Random(seed)
    for agent in agents:
        if hasattr(agent,'reset'):agent.reset()
    dice_counts=[5]*num_players
    turns=[0]*num_players
    rounds=0;starter=0
    while sum(count>0 for count in dice_counts)>1:
        rounds+=1
        hands=[roll_n(count,rng) for count in dice_counts]
        public=SimpleNamespace(round_index=rounds,turn_index=0,current_player=starter,
                               last_bid=None,bid_history=[],dice_counts=tuple(dice_counts),
                               status='BIDDING',winner=None,loser=None)
        bidder=None
        while True:
            current=public.current_player
            view={'player_id':current,'public':public,'my_dice':tuple(hands[current]),'config':cfg}
            action=agents[current].choose_action(view)
            turns[current]+=1
            if isinstance(action,BidAction):
                bid=action.bid
                if not (1<=bid.quantity<=sum(dice_counts) and bid.is_higher_than(public.last_bid)):
                    raise ValueError(f'Illegal bid: {bid}')
                bid.validate(cfg)
                public.last_bid=bid;public.bid_history.append(bid);bidder=current
                public.turn_index+=1
                public.current_player=next((current+i)%num_players for i in range(1,num_players+1)
                                           if dice_counts[(current+i)%num_players]>0)
            elif isinstance(action,CallLiarAction):
                if public.last_bid is None:raise ValueError('Illegal opening challenge')
                actual=count_matches(dict(enumerate(hands)),public.last_bid.face,cfg.ones_wild)
                winner,loser=(bidder,current) if actual>=public.last_bid.quantity else (current,bidder)
                dice_counts[loser]-=1;starter=winner
                break
            else:raise TypeError(action)
    return next(i for i,count in enumerate(dice_counts) if count>0),turns,rounds


def validate_two_player_parity(pool):
    for game in range(12):
        seed=match_seed(94100,game);seed_match(seed)
        first=pool.agent('BayesianAgent',role_rng(seed,0),{})
        second=pool.agent('ConservativeAgent',role_rng(seed,1),{})
        expected=play_match(first,second,seed,0)
        seed_match(seed)
        first=pool.agent('BayesianAgent',role_rng(seed,0),{})
        second=pool.agent('ConservativeAgent',role_rng(seed,1),{})
        winner,_,rounds=multiplayer_match([first,second],seed)
        assert int(winner==0)==expected['won'] and rounds==expected['rounds']
    print('12 two-player parity checks passed.',flush=True)


def run_transfer(output,games=1000,seed_base=94001):
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    pool=ReferencePool()
    validate_two_player_parity(pool)
    rows=[]
    for index,(setting,names) in enumerate(CONFIGURATIONS.items()):
        orders=list(permutations(names))
        caches=[{} for _ in names]
        for game in range(games):
            seed=match_seed(seed_base+index,game);seed_match(seed)
            order=orders[game%len(orders)]
            agents=[pool.agent(name,role_rng(seed,position),caches[position]) for position,name in enumerate(order)]
            winner,turns,rounds=multiplayer_match(agents,seed)
            rows.extend({'setting':setting,'game':game,'seed':seed,'agent':name,'position':position,
                         'won':int(winner==position),'turns':turns[position],'rounds':rounds}
                        for position,name in enumerate(order))
        print(f'{setting}: {games:,} matches',flush=True)
    data=pd.DataFrame(rows);data.to_csv(output/'matches.csv',index=False)
    summary=data.groupby(['setting','agent']).agg(games=('won','size'),wins=('won','sum'),win_rate=('won','mean'),avg_turns=('turns','mean'))
    summary.to_csv(output/'summary.csv');print(summary.to_string(float_format=lambda x:f'{x:.3f}'),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=RESULTS/'multiagent_transfer')
    parser.add_argument('--games',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=94001)
    args=parser.parse_args();run_transfer(args.output,args.games,args.seed)


if __name__=='__main__':main()
