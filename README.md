# Обнаружение атак на биометрические системы по венозному рисунку

**Проект №2805 · МИЭМ НИУ ВШЭ**

В проекте сравниваем 14 способов отличить подлинное предъявление от имитации. Проверяем, как меняются ошибки при переходе от полного кадра к области интереса и при нормализации яркости.

[Сравнение 14 методов](pad_baselines/PAD14/evidence/comparison.csv) · [Краткий отчёт](pad_baselines/PAD14/PAD14_report.pdf) · [Выполненный ноутбук](pad_baselines/PAD14/PAD14.ipynb)

В демонстрации используются синтетические изображения. Результаты помогают проверить реализацию и порядок расчётов. Для оценки качества на реальных снимках кисти нужна отдельная выборка.

## Алгоритмы

Нумерация совпадает с исходным планом и столбцом `item` в таблице сравнения. В каждой папке есть код, описание метода и ссылка на инструкцию запуска.

| № | Алгоритм | Папка с кодом |
|---:|---|---|
| 01 | Nguyen (2013) | [01_nguyen_2013](01_nguyen_2013/) |
| 02 | Tomé (2015) · Idiap | [02_tome_idiap](02_tome_idiap/) |
| 03 | Tomé (2015) · GUC | [03_tome_guc](03_tome_guc/) |
| 04 | Tomé (2015) · B-Lab | [04_tome_blab](04_tome_blab/) |
| 05 | Tomé (2015) · GRIP-PRIAMUS | [05_tome_grip](05_tome_grip/) |
| 06 | Qiu (2018) · TV-LBP | [06_qiu_2018](06_qiu_2018/) |
| 07 | Qiu (2017) · FPNet | [07_qiu_fpnet](07_qiu_fpnet/) |
| 08 | Nguyen (2017) · AlexNet, PCA и SVM | [08_nguyen_2017](08_nguyen_2017/) |
| 09 | Debiasi (2020) · NSS | [09_debiasi_nss](09_debiasi_nss/) |
| 10 | Schuiki (2022) · объединение оценок | [10_schuiki_fusion](10_schuiki_fusion/) |
| 11 | Shaheed (2022) · DSC-LSVM | [11_shaheed_dsc_lsvm](11_shaheed_dsc_lsvm/) |
| 12 | Haralick и GLCM · Vorderleitner и Uhl (2025) | [12_haralick_glcm](12_haralick_glcm/) |
| 13 | Dense SIFT и BoVW · Vorderleitner и Uhl (2025) | [13_dense_sift_bovw](13_dense_sift_bovw/) |
| 14 | Asaari (2026) · одноклассовый детектор | [14_asaari_2026](14_asaari_2026/) |

## Где запускать эксперименты

Скачайте весь репозиторий. Модули в пронумерованных папках используют общие средства подготовки данных, обучения и оценки из [pad_baselines](pad_baselines/README.md). Оригинальные [ноутбуки Nguyen 2013](01_nguyen_2013/nguyen_2013_readme.md) Дарьи Гончаренко можно запускать отдельно.

Для проверки сохранённых результатов из корня репозитория в PowerShell с Python 3.10 выполните

```powershell
cd pad_baselines/PAD14
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pad14 verify evidence
& $py -m pytest -q
```

[Инструкция к общему эксперименту](pad_baselines/PAD14/README.md) описывает повторное обучение и проверку отдельных этапов. Названия PAD10 и PAD14 обозначают количество методов в соответствующей серии. Например, реализация №14 добавлена в серию PAD10.
