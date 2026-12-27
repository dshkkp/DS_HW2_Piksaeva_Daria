import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from .models import CustomCNN, ResNet18Linear, ResNet18Partial, ResNet18Full
from .data import load_dataset, load_splits, nested_subsets, make_loader, seed_everything, mixup_batch
from .data import base_transform, geo_transform, color_transform, bad_transform, BATCH_SIZE

EXPERIMENTS = {
    'cnn_baseline': (CustomCNN, base_transform, None),
    'cnn_geo': (CustomCNN, geo_transform, None),
    'cnn_color': (CustomCNN, color_transform, None),
    'cnn_mixup': (CustomCNN, color_transform, mixup_batch),
    'cnn_bad_aug': (CustomCNN, bad_transform, None),
    'resnet18_linear': (ResNet18Linear, base_transform, None),
    'resnet18_partial': (ResNet18Partial, base_transform, None),
    'resnet18_full': (ResNet18Full, base_transform, None),
    'resnet18_geo': (ResNet18Full, geo_transform, None),
    'resnet18_color': (ResNet18Full, color_transform, None),
    'resnet18_mixup': (ResNet18Full, color_transform, mixup_batch),
    'resnet18_bad_aug': (ResNet18Full, bad_transform, None)
}
criterion = nn.CrossEntropyLoss()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, predictions, targets = 0, [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(y.cpu().tolist())
    return {'loss': total_loss / len(targets), 'accuracy': np.mean(np.array(predictions) == np.array(targets)),
            'macro_f1': f1_score(targets, predictions, average='macro', zero_division=0)}


def train_model(model_factory, loader_factory, val_loader, run_dir, device, epochs=10, lr=1e-3, seed=0, mix_fn=None):
    seed_everything(seed)
    model = model_factory().to(device)
    loader = loader_factory()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(loader))
    AMP = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=AMP)
    run_dir.mkdir(parents=True, exist_ok=True)
    history, best_f1 = [], -1
    start_time = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_samples = 0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if mix_fn is not None:
                x, y = mix_fn(x, y)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=AMP):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            batch_size = x.size(0)
            predictions = logits.detach().argmax(dim=1)
            train_loss += loss.item() * batch_size
            train_samples += batch_size
            if y.ndim == 1:
                train_correct += (predictions == y).sum().item()
            else:
                train_correct += y.gather(1, predictions.unsqueeze(1)).sum().item()

        val = evaluate(model, val_loader, device)
        row = {'epoch': epoch + 1, 'train_loss': train_loss / train_samples, 'train_acc': train_correct / train_samples,
               'val_loss': val['loss'], 'val_acc': val['accuracy'], 'val_f1': val['macro_f1']}
        history.append(row)
        if row['val_f1'] > best_f1:
            best_f1 = row['val_f1']
            torch.save(model.state_dict(), run_dir / 'best.pth')
        pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
        print(f"Epoch {epoch + 1:02d}/{epochs} | Train loss: {row['train_loss']:.4f} | Train acc: {row['train_acc']:.4f} | Val loss: {row['val_loss']:.4f} | Val acc: {row['val_acc']:.4f} | Val F1: {row['val_f1']:.4f}", flush=True)
    print(f'Лучший Val Macro-F1: {best_f1:.4f} | Время: {(time.perf_counter() - start_time) / 60:.2f} мин.')
    return pd.DataFrame(history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('data/EuroSAT_RGB'))
    parser.add_argument('--split', type=Path, default=Path('data/split_indices.npz'))
    parser.add_argument('--output', type=Path, default=Path('runs'))
    parser.add_argument('--experiment', choices=['all', 'final', 'data-study', *EXPERIMENTS], default='final')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = load_dataset(args.data_dir)
    train_idx, val_idx, _ = load_splits(dataset, args.split)
    val_loader = make_loader(dataset, val_idx, base_transform, batch_size=args.batch_size, workers=args.workers, pin_memory=device.type == 'cuda')
    args.output.mkdir(parents=True, exist_ok=True)
    names = list(EXPERIMENTS) if args.experiment == 'all' else ['cnn_baseline', 'resnet18_geo'] if args.experiment in ('final', 'data-study') else [args.experiment]
    summary = []

    def run(name, config, indices, seed, percent):
        model_factory, transform, mix_fn = config
        print(f'\n{name} | Seed: {seed}')
        history = train_model(lambda: model_factory(len(dataset.classes)),
            lambda: make_loader(dataset, indices, transform, seed=seed, shuffle=True, batch_size=args.batch_size, workers=args.workers, pin_memory=device.type == 'cuda'),
            val_loader, args.output / f'{name}_seed{seed}', device, args.epochs, args.lr, seed, mix_fn)
        best = history.loc[history['val_f1'].idxmax()]
        summary.append({'Experiment': name, 'Data (%)': percent, 'Seed': seed, 'Best epoch': int(best['epoch']),
                        'Val Accuracy': best['val_acc'], 'Val Macro-F1': best['val_f1']})
        pd.DataFrame(summary).to_csv(args.output / 'results.csv', index=False)

    for name in names:
        for seed in args.seeds:
            run(name, EXPERIMENTS[name], train_idx, seed, 100)

    if args.experiment in ('all', 'data-study'):
        for seed in args.seeds:
            subset_path = args.split.parent / f'data_subsets_seed{seed}.npz'
            if subset_path.exists():
                with np.load(subset_path) as saved:
                    subsets = {int(p): saved[p] for p in saved.files}
            else:
                subsets = nested_subsets(train_idx, np.array(dataset.targets), seed)
            for percent in [10, 25, 50]:
                run(f'data_CustomCNN_{percent}', EXPERIMENTS['cnn_baseline'], subsets[percent], seed, percent)
                run(f'data_ResNet18_{percent}', EXPERIMENTS['resnet18_geo'], subsets[percent], seed, percent)
    print(pd.DataFrame(summary))


if __name__ == '__main__':
    main()
