# Данные

EuroSAT RGB: https://www.kaggle.com/datasets/waseemalastal/eurosat-rgb-dataset

В репозитории сохранены точные индексы Train/Validation/Test и вложенных подвыборок (10%, 25%, 50%, 100%) для сидов 0, 1, 2. Индексы соответствуют порядку файлов `torchvision.datasets.ImageFolder` исходного датасета. Изображения не дублируются в GitHub.

Загрузка из корня репозитория:

```bash
python data/download.py
```
