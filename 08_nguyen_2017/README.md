# 08 · Nguyen (2017) · AlexNet, PCA и SVM

Модифицированная AlexNet извлекает признаки. После уменьшения размерности методом PCA решение принимает линейный SVM.

PCA и линейный SVM реализованы в [общем модуле классификаторов](../pad_baselines/PAD14/pad14/classifiers.py).

Код метода — [alex.py](alex.py), [recover.py](recover.py).

В общем эксперименте метод обозначен `nguyen2017`. Точка входа в код — `pad14.alex`.

## Как запустить

Скачайте репозиторий целиком. Из папки `pad_baselines/PAD14` выполните [инструкцию запуска](../pad_baselines/PAD14/README.md). В [ноутбуке](../pad_baselines/PAD14/PAD14.ipynb) можно посмотреть выполненный пример.

[Методика и ограничения](../pad_baselines/PAD14/METHODS.md) · [Все 14 методов](../README.md) · [Результаты на синтетических данных](../pad_baselines/PAD14/evidence/comparison.csv) — строки `item = 8`.
