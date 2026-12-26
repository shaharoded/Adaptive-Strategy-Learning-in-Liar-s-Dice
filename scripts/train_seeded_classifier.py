"""Fit a classifier on match-grouped trajectory prefixes."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from liars_dice.agents.adaptive_agent_utils.neural_belief_tracker import NeuralBeliefTracker
from scripts.evaluate_review import seed_match

def make_loaders(directory, names, games, batch_size, seed):
    partitions = {part: [[], [], []] for part in ('train', 'validation')}
    for label, name in enumerate(names):
        data = np.load(directory / f'{name}.npz')
        # Partition by original match, so related prefixes cannot span partitions.
        split_rng = np.random.default_rng(seed)
        validation_games = split_rng.choice(games, size=max(1, games // 5), replace=False)
        validation = np.isin(data['groups'], validation_games)
        for part, selection in [('train', ~validation), ('validation', validation)]:
            partitions[part][0].append(data['features'][selection])
            partitions[part][1].append(data['masks'][selection])
            partitions[part][2].append(np.full(selection.sum(), label, dtype=np.int64))
    loaders = []
    for part, arrays in partitions.items():
        dataset = TensorDataset(*(torch.from_numpy(np.concatenate(a)) for a in arrays))
        loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=part == 'train',
                                  generator=torch.Generator().manual_seed(seed)))
    return loaders


def train_classifier(names, directory, checkpoint, args):
    if checkpoint.exists() and checkpoint.with_suffix('.csv').exists():
        from liars_dice.agents.adaptive_agent_utils.adaptive_training import load_neural_classifier
        tracker = load_neural_classifier(str(checkpoint.resolve()), device='cpu')
        if tracker.opponent_types != names:
            raise ValueError('Existing checkpoint has a different opponent set')
        return tracker
    seed_match(args.seed)
    train_loader, val_loader = make_loaders(directory, names, args.train_games, args.batch_size, args.seed)
    tracker = NeuralBeliefTracker(names, device='cpu')
    if checkpoint.exists():
        tracker.load_model(str(checkpoint))
    model = tracker.model
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    best_loss, patience = float('inf'), 0
    history = []
    for epoch in range(args.epochs):
        metrics = {'epoch': epoch + 1}
        for part, loader in [('train', train_loader), ('validation', val_loader)]:
            train = part == 'train'
            model.train(train)
            total_loss, correct, n = 0., 0, 0
            with torch.set_grad_enabled(train):
                for features, masks, labels in loader:
                    length = int(masks.sum(dim=1).max().item())
                    logits, _ = model(features[:, :length], masks[:, :length])
                    loss = criterion(logits, labels)
                    if train:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total_loss += loss.item() * labels.numel()
                    correct += (logits.argmax(dim=1) == labels).sum().item()
                    n += labels.numel()
            metrics[f'{part}_loss'] = total_loss / n
            metrics[f'{part}_accuracy'] = correct / n
        history.append(metrics)
        val_loss = metrics['validation_loss']
        scheduler.step(val_loss)
        print(f'{checkpoint.stem}: epoch {epoch+1}, validation loss {val_loss:.4f}, '
              f'accuracy {metrics["validation_accuracy"]:.1%}', flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss, patience = val_loss, 0
            tracker.save_model(str(checkpoint))
        else:
            patience += 1
            if patience >= 5:
                break
    pd.DataFrame(history).to_csv(checkpoint.with_suffix('.csv'), index=False)
    tracker.load_model(str(checkpoint))
    tracker.eval_mode()
    return tracker
