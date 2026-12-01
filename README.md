---
title: Job Hunt Agent
emoji: 💼
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Job Hunt Agent: асистент пошуку роботи

LLM-агент, який шукає вакансії (DOU, Remotive), читає сторінки вакансій і компаній, оцінює збіг з профілем
кандидата, веде трекер відгуків і власну базу знань з семантичним пошуком за ембедінгами.

Запуск локально:

```
pip install -r requirements.txt
python app.py
```

API-ключ вводиться в інтерфейсі (або через змінну середовища `GEMINI_API_KEY` / `GROK_API_KEY`).
Безкоштовний ключ Gemini: https://aistudio.google.com/apikey
