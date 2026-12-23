# 13 · Dense SIFT и BoVW · Vorderleitner и Uhl (2025)

SIFT-дескрипторы вычисляются на регулярной сетке. Кластеризация формирует словарь визуальных слов, а гистограмма слов описывает кадр.

Код метода — [sift.py](sift.py).

Обучение и принятие решения описаны в [model.py](../pad_baselines/VeinPAD/vein_pad/model.py). В общем эксперименте метод обозначен `sift`. Точка входа в код — `vein_pad.sift`.

## Как запустить

Скачайте репозиторий целиком. Из папки `pad_baselines/VeinPAD` выполните [инструкцию запуска](../pad_baselines/VeinPAD/README.md). В [ноутбуке](../pad_baselines/VeinPAD/VeinPAD_09_12_13.ipynb) можно посмотреть выполненный пример.

[Методика и ограничения](../pad_baselines/VeinPAD/docs/METHODS.md) · [Все 14 методов](../README.md) · [Результаты на синтетических данных](../pad_baselines/PAD14/evidence/comparison.csv) — строки `item = 13`.
