# Разработка и виртуальное окружение

Документ для домашнего задания по подготовке проекта к production: как поднять
окружение, поставить линтеры и включить проверки перед коммитом.

## Виртуальное окружение

Окружение создаётся локально и в Git не попадает: каталог `.venv/` исключён в
`.gitignore`. В репозитории хранится только описание зависимостей.

Быстрый путь через pip, как в `README.md`:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Путь через Poetry (файл `pyproject.toml`, проект в режиме `package-mode = false`):

```sh
poetry env use python3.12
poetry install
poetry run python -B tests/test_package.py
```

Версии Python и пакетов зафиксированы: `requirements.txt` содержит точные версии,
`pyproject.toml` повторяет их для Poetry. Файл блокировки `poetry.lock` в
репозитории отсутствует: он не генерировался в офлайн-подготовке, это надо
сделать при первом `poetry install` с доступом к сети.

## Линтеры

Настроен Ruff: правила E, F, I, UP, B, SIM, длина строки 120, целевая версия
Python 3.12, каталоги `.venv`, `inputs`, `data` и фикстуры тестов исключены.

```sh
poetry run ruff check .
poetry run ruff format --check .
```

## Pre-commit

Файл `.pre-commit-config.yaml` подключает Ruff с автоисправлением и
форматированием, плюс проверки YAML, конца файла и хвостовых пробелов.

```sh
poetry run pre-commit install
poetry run pre-commit run --all-files
```

Ревизии хуков (`v0.7.4`, `v4.6.0`) записаны по памяти и не проверены запуском:
в офлайн-подготовке pre-commit не устанавливался. При первом запуске с сетью
проверить, что указанные ревизии существуют, и при необходимости зафиксировать
актуальные.

## Что проверено, а что нет

- Проверено: `python -B tests/test_package.py` проходит в чистом окружении без
  установки зависимостей; `tools/check_package.py` сверяет инвентарь и хеши.
- Проверено: состав репозитория и отсутствие абсолютных путей, секретов и
  контактных данных в файлах.
- Не проверено: `poetry install`, `pre-commit run` и `ruff check` в этом
  окружении не запускались: нужен доступ к сети и установка пакетов.
