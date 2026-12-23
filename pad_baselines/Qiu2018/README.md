# Пункт №6 · TV-LBP по Qiu и соавторам

Код методов в этой серии — [06 qiu](../../06_qiu_2018/).

Для запуска сохраните структуру [всего репозитория](../../README.md). Команды ниже выполняются из `pad_baselines/Qiu2018`.

**Проект №2805 · МИЭМ НИУ ВШЭ · Ваге Габриелян · 21 декабря 2026 года**

Детектор оценивает подлинность предъявления по текстуре ИК-кадра. Из одного снимка он получает две карты, извлекает 472 признака и выдаёт оценку. Для решения по нескольким кадрам используется средняя оценка. Процедура идентификации человека в этот модуль не входит.

**Состояние работы.** Реализован и проверен прототип. Код совместим с CSV для Tomé №2–5. Все восемь вариантов из таблицы V можно обучить для полных кадров и выделенных областей. Измерений качества на тыльной стороне кисти пока нет.

## С чего начать

| Задача | Что открыть |
|---|---|
| Показать один пример без Python | [Интерактивная демонстрация](Qiu2805_demo.html) |
| Отправить краткий результат руководителю | [Отчёт на двух страницах](Qiu2805_report.pdf) |
| Изучить вычисления от изображения до решения | [Выполненный Jupyter Notebook](Qiu_2018.ipynb) |
| Повторить запуск в Windows | `run_demo.cmd` из папки `Qiu2018` |
| Сверить реализацию со статьёй | [Метод и допущения](docs/METHODS.md) |
| Подготовить данные и сопоставить результаты с Tomé | [Протокол](docs/PROTOCOL.md) |
| Подготовиться к встрече | [Тезисы и открытые вопросы](docs/STATUS.md) |

## Быстрый запуск

В Windows можно дважды нажать `run_demo.cmd`. Скрипт использует локальное окружение проекта или совместимое окружение соседней папки Tome2015. При их отсутствии создаёт .venv и устанавливает зависимости из PyPI. Первый запуск в новом окружении требует интернета. Скрипт не загружает биометрию. Новый результат появляется в `runs\demo_...\out`.

Для ручного запуска из папки Qiu2018 с Python 3.10–3.12 в PowerShell выполните команды ниже. Укажите установленную версию Python в первой строке.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m qiu_pad demo --study --out runs/demo01
```

В активном окружении можно писать `python` вместо пути к интерпретатору. Для повторного выполнения ноутбука установите `python -m pip install -r requirements-notebook.txt` и выберите этот интерпретатор в Jupyter или VS Code. Сохранённые результаты уже видны без вычислений.

## Работа с модулем

```powershell
python -m qiu_pad --help
python -m qiu_pad extract runs/demo01/textures/s11_p0_f0.png
python -m qiu_pad predict runs/demo01/out/models/qiu_full.npz runs/demo01/textures/s11_p0_f0.png runs/demo01/textures/s11_p0_f1.png
python -m qiu_pad run runs/demo01/textures/manifest.csv --out runs/oof01 --protocol oof --dataset synthetic_software_test
```

Пример вызова из Python для одного предъявления после демонстрационного запуска.

```python
from pathlib import Path
from qiu_pad import extract, read_frame
from qiu_pad.experiment import predict

root = Path("runs/demo01")
frames = [read_frame(root / "textures" / f"s11_p0_f{i}.png") for i in (0, 1)]
assert extract(frames[0]).shape == (472,)
result = predict(root / "out" / "models" / "qiu_full.npz", frames)
print(result["score"], result["threshold"], result["decision"])
```

Модель `qiu_cropped.npz` принимает уже выделенную область. Предобработка должна соответствовать обучению. Модели демонстрации обучены на искусственных текстурах и предназначены только для проверки программы.

## Что удалось проверить

- 69 тестов проверяют численное решение, гистограммы, независимый расчёт каскада, сохранение, разметку и протокол. Для запуска тестов снимки людей не нужны.
- На 16 открытых иллюстрациях VERA для участника 029 и одном снимке кисти проверены разложение и признаки. [Таблица проверок](evidence/frame_checks.csv) содержит только численные итоги. Эталонных оценок авторов Qiu для этих файлов у нас нет.
- На 96 искусственных кадрах выполнено обучение и тестирование 8 вариантов в двух режимах. [Все 16 конфигураций](evidence/table_v/summary.csv), [основной вариант](evidence/paper80/summary.csv), [дополнительная проверка по участникам](evidence/oof/summary.csv).
- Сверены сохранённые результаты №2–5 и №6 на одинаковых искусственных предъявлениях. [Десять строк сравнения](evidence/matched_tome.csv) проверяют совместимость. Их нельзя использовать для выбора метода защиты.

**Источник.** Xinwei Qiu, Wenxiong Kang, Senping Tian, Wei Jia, Zhixing Huang. *Finger Vein Presentation Attack Detection Using Total Variation Decomposition*. IEEE Transactions on Information Forensics and Security, 2018. [DOI 10.1109/TIFS.2017.2756598](https://doi.org/10.1109/TIFS.2017.2756598). Модуль написан по описанию статьи. Исходный код авторов и полные базы из публикации не использовались.
