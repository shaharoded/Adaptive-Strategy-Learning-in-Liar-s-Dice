"""Recalculate policy diagnostics on sampled private hands and exact action probabilities."""
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch

from liars_dice.agents.nash_agent import NashCFRAgent
from liars_dice.agents.ppo_agent import PPOAgent
from liars_dice.core.bid import Bid
from scripts.seeded_reference import GENERALIST, RESULTS
from scripts.train_ppo_seeded import ORIGINAL_PPO


def ppo_probabilities(agent, hands, bid):
    history = [] if bid is None else [[0.,1.,bid.quantity/10,bid.face/6]]
    agent.encoder.history_buffer = history
    observations=np.stack([agent.encoder.encode(Counter(hand),5,5) for hand in hands])
    masks=np.zeros((len(hands),61),dtype=bool)
    if bid is None:
        masks[:,1:]=True
        impossible=np.zeros(len(hands),dtype=bool)
    else:
        masks[:,0]=True
        masks[:,(bid.quantity-1)*6+bid.face+1:]=True
        impossible=np.sum(hands==bid.face,axis=1)+5<bid.quantity
        masks[impossible,:]=False
        masks[impossible,0]=True
    with torch.no_grad():
        distribution=agent.model.policy.get_distribution(torch.as_tensor(observations,device=agent.model.device),action_masks=masks)
        probs=distribution.distribution.probs.cpu().numpy()
    return probs


def mccfr_probabilities(agent,hands,bid):
    table=agent.policy_dict[((5,5),tuple(range(1,7)))]
    matrix=np.zeros((len(hands),61))
    for i,hand in enumerate(hands):
        key=(tuple(sorted(hand)),None if bid is None else bid.quantity,None if bid is None else bid.face)
        strategy=table.get(key,{})
        valid={}
        for action,p in strategy.items():
            if action=='call_liar':
                if bid is not None: valid[0]=p
            else:
                q,f=action
                if 1<=q<=10 and Bid(q,f).is_higher_than(bid):
                    valid[(q-1)*6+f]=p
        total=sum(strategy.values())
        valid_total=sum(valid.values())
        # The frozen policy samples up to len(strategy) attempts before its
        # implemented fallback. Account for rejected actions and missing states.
        residual=(1-valid_total/total)**len(strategy) if total>0 else 1.
        if valid_total>0:
            for idx,p in valid.items(): matrix[i,idx]=(1-residual)*p/valid_total
        if bid is None:
            matrix[i,1:7]+=residual/6
        elif (hand==bid.face).sum()+5<bid.quantity or (bid.quantity==10 and bid.face==6):
            matrix[i,0]+=residual
        else:
            matrix[i,(bid.quantity-1)*6+bid.face+1]+=residual
    return matrix


def run_probes(output, hands_per_context=1000, seed=57101):
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    hands=rng.integers(1,7,size=(hands_per_context,5))
    new=PPOAgent(model_path=GENERALIST)
    old=PPOAgent(model_path=ORIGINAL_PPO)
    nash=NashCFRAgent()
    agents={'GeneralistPPO':lambda bid:ppo_probabilities(new,hands,bid),
            'OriginalPPO':lambda bid:ppo_probabilities(old,hands,bid),
            'NashCFRAgent':lambda bid:mccfr_probabilities(nash,hands,bid)}
    opening=[];calls=[];raw=[]
    for name,probabilities in agents.items():
        matrix=probabilities(None)
        assert np.allclose(matrix.sum(axis=1),1,atol=1e-5)
        for index,value in enumerate(matrix.mean(axis=0)[1:],1):
            opening.append({'agent':name,'quantity':(index-1)//6+1,'face':(index-1)%6+1,'probability':value,'hands':len(hands)})
        for q in range(2,11):
            for face in range(1,7):
                matrix=probabilities(Bid(q,face))
                assert np.allclose(matrix.sum(axis=1),1,atol=1e-5)
                p=matrix[:,0]
                mean=float(p.mean());se=float(p.std(ddof=1)/np.sqrt(len(p)))
                calls.append({'agent':name,'quantity':q,'face':face,'call_liar_rate':mean,'hands':len(p),
                              'ci95_low':max(0,mean-1.96*se),'ci95_high':min(1,mean+1.96*se)})
                raw.extend({'agent':name,'quantity':q,'face':face,'hand':i,'call_probability':value} for i,value in enumerate(p))
        print(f'{name}: 54 challenge contexts and opening bids',flush=True)
    opening=pd.DataFrame(opening);calls=pd.DataFrame(calls)
    opening.to_csv(output/'opening_probabilities.csv',index=False)
    calls.to_csv(output/'challenge_rates.csv',index=False)
    pd.DataFrame(raw).to_csv(output/'challenge_by_hand.csv',index=False)
    print(calls.groupby('agent').call_liar_rate.mean().to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=RESULTS/'policy_probes')
    parser.add_argument('--hands',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=57101)
    args=parser.parse_args();run_probes(args.output,args.hands,args.seed)


if __name__=='__main__':main()
