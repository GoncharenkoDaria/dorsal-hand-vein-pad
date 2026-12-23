# 03 · Tomé (2015) · GUC

Фильтры BSIF трёх размеров описывают текстуру изображения. Гистограммы кодов объединяются в один вектор.

Загрузку и проверку фильтров выполняет [assets.py](../pad_baselines/Tome2015/tome_pad/assets.py).

Код метода — [guc.py](guc.py).

Обучение и принятие решения описаны в [model.py](../pad_baselines/Tome2015/tome_pad/model.py). В общем эксперименте метод обозначен `guc`. Точка входа в код — `tome_pad.guc`.

## Как запустить

Скачайте репозиторий целиком. Из папки `pad_baselines/Tome2015` выполните [инструкцию запуска](../pad_baselines/Tome2015/README.md). В [ноутбуке](../pad_baselines/Tome2015/Tome_2015.ipynb) можно посмотреть выполненный пример.

[Методика и ограничения](../pad_baselines/Tome2015/docs/METHODS.md) · [Все 14 методов](../README.md) · [Результаты на синтетических данных](../pad_baselines/PAD14/evidence/comparison.csv) — строки `item = 3`.
