import copy
import random
from pathlib import Path
import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

SEED = 42
IMG_SIZE = 64
BATCH_SIZE = 128
CLASS_NAMES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
normalize = [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
geometry = [transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5), transforms.RandomCrop(IMG_SIZE, padding=4, padding_mode='reflect'), transforms.RandomRotation(15)]
base_transform = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), *normalize])
geo_transform = transforms.Compose([*geometry, *normalize])
color_transform = transforms.Compose([*geometry, transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02), *normalize])
bad_transform = transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE, scale=(0.02, 0.08)), *normalize])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset(data_dir):
    ds = datasets.ImageFolder(Path(data_dir), transform=base_transform)
    if ds.classes != CLASS_NAMES or len(ds) != 27000:
        raise ValueError('Ожидается исходный EuroSAT_RGB: 27000 изображений, 10 классов')
    return ds


def load_splits(dataset, split_path):
    split_path = Path(split_path)
    targets = np.array(dataset.targets)
    if split_path.exists():
        with np.load(split_path) as splits:
            train_idx, val_idx, test_idx = splits['train'], splits['val'], splits['test']
    else:
        indices = np.arange(len(dataset))
        train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=SEED, stratify=targets)
        val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=SEED, stratify=targets[temp_idx])
        split_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(split_path, train=train_idx, val=val_idx, test=test_idx)
    assert tuple(map(len, (train_idx, val_idx, test_idx))) == (18900, 4050, 4050)
    assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx, test_idx])), np.arange(len(dataset)))
    return train_idx, val_idx, test_idx


def nested_subsets(train_idx, targets, seed):
    subsets = {100: np.array(train_idx)}
    for percent, previous in [(50, 100), (25, 50), (10, 25)]:
        pool = subsets[previous]
        selected, _ = train_test_split(pool, train_size=int(len(train_idx) * percent / 100), random_state=seed, stratify=targets[pool])
        subsets[percent] = selected
    return subsets


def make_loader(dataset, indices, transform, seed=0, shuffle=False, batch_size=BATCH_SIZE, workers=2, pin_memory=False):
    ds = copy.copy(dataset)
    ds.transform = transform
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(Subset(ds, indices), batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=pin_memory, generator=generator, persistent_workers=shuffle and workers > 0)


def mixup_batch(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    indices = torch.randperm(x.size(0), device=x.device)
    y = torch.nn.functional.one_hot(y, num_classes=len(CLASS_NAMES)).float()
    return lam * x + (1 - lam) * x[indices], lam * y + (1 - lam) * y[indices]
