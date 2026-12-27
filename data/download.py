import argparse
import shutil
from pathlib import Path

DATASET = 'waseemalastal/eurosat-rgb-dataset'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('data/EuroSAT_RGB'))
    args = parser.parse_args()
    if (args.output / 'AnnualCrop').is_dir():
        print('Датасет уже загружен:', args.output)
        return
    import kagglehub
    source = Path(kagglehub.dataset_download(DATASET))
    source = next(source.rglob('AnnualCrop')).parent
    shutil.copytree(source, args.output, dirs_exist_ok=True)
    print('Датасет:', args.output)


if __name__ == '__main__':
    main()
