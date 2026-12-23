# 12 · Haralick и GLCM · Vorderleitner и Uhl (2025)

Признаки Харалика рассчитываются по матрицам совместной встречаемости уровней серого на разных расстояниях.

Код метода — [glcm.py](glcm.py).

Обучение и принятие решения описаны в [model.py](../pad_baselines/VeinPAD/vein_pad/model.py). В общем эксперименте метод обозначен `haralick`. Точка входа в код — `vein_pad.glcm`.

## Как запустить

Скачайте репозиторий целиком. Из папки `pad_baselines/VeinPAD` выполните [инструкцию запуска](../pad_baselines/VeinPAD/README.md). В [ноутбуке](../pad_baselines/VeinPAD/VeinPAD_09_12_13.ipynb) можно посмотреть выполненный пример.

[Методика и ограничения](../pad_baselines/VeinPAD/docs/METHODS.md) · [Все 14 методов](../README.md) · [Результаты на синтетических данных](../pad_baselines/PAD14/evidence/comparison.csv) — строки `item = 12`.
