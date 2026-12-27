import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load_dataset, load_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('data/EuroSAT_RGB'))
    parser.add_argument('--split', type=Path, default=Path('data/split_indices.npz'))
    args = parser.parse_args()
    dataset = load_dataset(args.data_dir)
    train_idx, val_idx, test_idx = load_splits(dataset, args.split)
    targets = np.array(dataset.targets)
    stats = pd.DataFrame({'Train': np.bincount(targets[train_idx], minlength=len(dataset.classes)),
                          'Validation': np.bincount(targets[val_idx], minlength=len(dataset.classes)),
                          'Test': np.bincount(targets[test_idx], minlength=len(dataset.classes))}, index=dataset.classes)
    stats['Total'] = stats.sum(axis=1)
    print(stats)
    print('Train:', len(train_idx), '| Validation:', len(val_idx), '| Test:', len(test_idx))


if __name__ == '__main__':
    main()
