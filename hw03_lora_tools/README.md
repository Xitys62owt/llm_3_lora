# ДЗ 3. LoRA для вызова инструментов

## ФИО и группа

Мартыненко Арсений Дмитриевич, М05-607

## Обучение

В Colab загрузить `train.ipynb`, выбрать T4 GPU, загрузить `train.jsonl`, `dev.jsonl` и `test_inputs.jsonl` в `/content`
и выполнить все ячейки

```bash
cd /content/hw03_lora_tools
python run_experiments.py --data-dir /content --smoke --output-dir runs/smoke
python run_experiments.py --data-dir /content --output-dir runs/full
```

## Генерация ответов

Указать в `ADAPTER` путь к распакованному адаптеру или его ID на Hugging Face Hub

```bash
python -m pip install -r requirements.txt
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
ADAPTER=./adapter
python predict.py --adapter "$ADAPTER" --input data/test_inputs.jsonl --output test_answers.jsonl
```

## Ссылка на адаптер

Итоговый адаптер не опубликован из-за недостатка времени, слишком поздно запустил итоговый прогон (
