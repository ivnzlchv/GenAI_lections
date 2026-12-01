# Лабораторная работа 1 — вариант 6

Исходный номер 31, в PDF 25 вариантов: 31 − 25 = 6. Я добавил
`YoutubeTranscriptTool`: получение субтитров YouTube и суммаризация в Ollama.
В `core_v2.py` новый инструмент добавлен к калькулятору и поиску.
Ранее реализованные инструменты PDF и телефонов также сохранены в реестре.

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama serve
```

В другом терминале из этой же папки:

```bash
source .venv/bin/activate
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
python main.py
```

Для прямого вызова, минуя планировщик:

```bash
python -c 'from llm_agent.tool_youtube_transcript import YoutubeTranscriptTool; print(YoutubeTranscriptTool().use("https://www.youtube.com/watch?v=aircAruvnKk"))'
```

У видео должны быть русские или английские субтитры. Если YouTube ограничивает
доступ, инструмент возвращает ошибку, а не выдумывает содержание видео.
Суммаризатор использует локальную Ollama и работает без ключа OpenRouter.

## Тесты и покрытие

```bash
python -m pytest -m 'not integration' --cov=llm_agent.tool_youtube_transcript --cov-report=term-missing --cov-report=xml:coverage.xml
python tools/coverage_badge.py
```

![Покрытие нового инструмента](coverage.svg)

CI запускает юнит-тесты при push и pull request, заново рассчитывает процент
покрытия и сохраняет SVG и XML в артефакте `youtube-coverage`. Локальный SVG в
README отражает последний сохранённый локальный прогон; обновлённый CI-бейдж
находится в артефакте соответствующего запуска, а не публикуется автоматически
в ветку. Интеграционные тесты исходного проекта запускаются отдельно, потому что
требуют работающую модель и доступ к поиску.

Подробное объяснение: `ОТЧЕТ.md` рядом с этим README.
