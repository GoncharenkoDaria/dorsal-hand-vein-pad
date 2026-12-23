# 09 · Debiasi (2020) · NSS

Метод описывает контраст и связи соседних пикселей через 36 статистик естественных изображений. Классификатор — SVM с радиальным ядром.

Для отдельной проверки на половинах выборки предусмотрен [debiasi50.py](debiasi50.py).

Код метода — [debiasi.py](debiasi.py), [debiasi50.py](debiasi50.py).

Обучение и принятие решения описаны в [model.py](../pad_baselines/VeinPAD/vein_pad/model.py). В общем эксперименте метод обозначен `debiasi`. Точка входа в код — `vein_pad.debiasi`.

## Как запустить

Скачайте репозиторий целиком. Из папки `pad_baselines/VeinPAD` выполните [инструкцию запуска](../pad_baselines/VeinPAD/README.md). В [ноутбуке](../pad_baselines/VeinPAD/VeinPAD_09_12_13.ipynb) можно посмотреть выполненный пример.

[Методика и ограничения](../pad_baselines/VeinPAD/docs/METHODS.md) · [Все 14 методов](../README.md) · [Результаты на синтетических данных](../pad_baselines/PAD14/evidence/comparison.csv) — строки `item = 9`.
