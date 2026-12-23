# 02 · Tomé (2015) · Idiap

После выравнивания гистограммы FSBE вычисляет долю строк частотного профиля, для которых логарифм мощности превышает порог.

Код метода — [idiap.py](idiap.py).

Обучение и принятие решения описаны в [model.py](../pad_baselines/Tome2015/tome_pad/model.py). В общем эксперименте метод обозначен `idiap`. Точка входа в код — `tome_pad.idiap`.

## Как запустить

Скачайте репозиторий целиком. Из папки `pad_baselines/Tome2015` выполните [инструкцию запуска](../pad_baselines/Tome2015/README.md). В [ноутбуке](../pad_baselines/Tome2015/Tome_2015.ipynb) можно посмотреть выполненный пример.

[Методика и ограничения](../pad_baselines/Tome2015/docs/METHODS.md) · [Все 14 методов](../README.md) · [Результаты на синтетических данных](../pad_baselines/PAD14/evidence/comparison.csv) — строки `item = 2`.
