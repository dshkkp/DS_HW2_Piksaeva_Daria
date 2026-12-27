import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from .models import CustomCNN, ResNet18Full
from .data import load_dataset, load_splits, make_loader, base_transform, CLASS_NAMES


@torch.inference_mode()
def get_predictions(model, loader, device):
    model.eval()
    predictions, labels, confidences = [], [], []
    for x, y in loader:
        probabilities = torch.softmax(model(x.to(device)), dim=1)
        confidence, predicted = probabilities.max(dim=1)
        predictions.extend(predicted.cpu().numpy())
        labels.extend(y.numpy())
        confidences.extend(confidence.cpu().numpy())
    return np.array(labels), np.array(predictions), np.array(confidences)


def best_checkpoint(runs_dir, name):
    results = pd.read_csv(runs_dir / 'results.csv')
    results = results[results['Experiment'] == name]
    seed = int(results.loc[results['Val Macro-F1'].idxmax(), 'Seed'])
    return runs_dir / f'{name}_seed{seed}' / 'best.pth'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('data/EuroSAT_RGB'))
    parser.add_argument('--split', type=Path, default=Path('data/split_indices.npz'))
    parser.add_argument('--cnn-weights', type=Path, default=Path('weights/custom_cnn.pth'))
    parser.add_argument('--resnet-weights', type=Path, default=Path('weights/resnet18.pth'))
    parser.add_argument('--runs-dir', type=Path, help='Выбор чекпоинтов после нового обучения по Validation')
    parser.add_argument('--output', type=Path, default=Path('runs/test'))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = load_dataset(args.data_dir)
    _, _, test_idx = load_splits(dataset, args.split)
    loader = make_loader(dataset, test_idx, base_transform, workers=args.workers, pin_memory=device.type == 'cuda')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.runs_dir:
        args.cnn_weights = best_checkpoint(args.runs_dir, 'cnn_baseline')
        args.resnet_weights = best_checkpoint(args.runs_dir, 'resnet18_geo')
    models = {'Custom CNN': (CustomCNN(), args.cnn_weights), 'ResNet-18': (ResNet18Full(pretrained=False), args.resnet_weights)}
    rows, saved = [], {'test_indices': test_idx}
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, (name, (model, path)) in zip(axes, models.items()):
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.to(device)
        labels, preds, conf = get_predictions(model, loader, device)
        rows.append({'Model': name, 'Accuracy': accuracy_score(labels, preds), 'Macro-F1': f1_score(labels, preds, average='macro')})
        prefix = 'cnn' if name == 'Custom CNN' else 'resnet'
        saved['y_true'] = labels
        saved[f'{prefix}_preds'], saved[f'{prefix}_conf'] = preds, conf
        report = pd.DataFrame(classification_report(labels, preds, labels=range(len(CLASS_NAMES)), target_names=CLASS_NAMES, output_dict=True, zero_division=0)).T
        report.to_csv(args.output / f'{prefix}_classification_report.csv')
        cm = confusion_matrix(labels, preds, labels=range(len(CLASS_NAMES)))
        ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap='Blues', xticks_rotation=45, colorbar=False)
        ax.set_title(name)
    results = pd.DataFrame(rows)
    print(results)
    results.to_csv(args.output / 'test_results.csv', index=False)
    np.savez(args.output / 'test_predictions.npz', **saved)
    fig.tight_layout()
    fig.savefig(args.output / 'confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
