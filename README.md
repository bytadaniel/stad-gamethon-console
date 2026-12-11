<p align="center">
  <img src="docs/logo.svg" alt="Stad Gamethon Console" width="540" />
</p>

<p align="center">
  <strong>Self-hosted Web Console &amp; Docker Orchestrator для управления ботами, раундами, дашбордами и визуализаторами на геймтонах.</strong>
</p>

<p align="center">
  <img src="docs/console-ui.png" alt="Stad Gamethon Console UI" width="100%" />
</p>

---

## Зачем это нужно

Во время геймтона приходится одновременно держать ботов для разных сред (`local`, `test`, `prod`), переключать токены команд, следить за расписанием раундов, анализировать логи в реальном времени и не ронять вспомогательные сервисы при правках кода бота.

**Stad Gamethon Console** объединяет всё это в единой панели на `http://127.0.0.1:8090`:
- Изолированные Docker-контейнеры для каждого типа сервиса (`bot`, `dashboard`, `visualizer`, `round_runner`).
- Независимая пересборка отдельного образа без остановки остальных работающих контейнеров.
- Автоматическое подхватывание запущенных контейнеров при перезапуске самой консоли.
- Хранение всей конфигурации в SQLite (управляется через `.env`).

---

## Модель сущностей

Консоль строится вокруг чёткой иерархии:

```text
World (игра / правила)
 └── Team (команда)
      └── Host (среда: local / test / prod + URL + X-Auth-Token)
           └── Image (конфигурация запуска: bot | dashboard | visualizer | round_runner)
                └── Container (живой runtime, логи, порт или round_n.jsonl)
```

- **Worlds** — описание игры (`slug`, `name`, `entrypoint` для бота).
- **Teams** — команды внутри мира.
- **Hosts** — эндпоинты (`local`, `test`, `prod`) и привязанный к паре `(Team, Host)` секретный токен (маскируется в API, UI и логах).
- **Images** — шаблоны запуска с привязкой к `World`, `Team`, `Host` и директорией логов (`logs/<world>/<log_dir>/`).
- **Containers** — запущенные или остановленные экземпляры. В одном мире одновременно может работать до **1 активного контейнера каждого типа** (`bot`, `dashboard`, `visualizer`, `scheduler`).
- **Web Views** — встроенный reverse-proxy (`/proxy/dashboard/<id>/`), открывающий интерфейсы запущенных `dashboard` и `visualizer` контейнеров прямо внутри `localhost:8090`.

---

## Типы образов

| Тип | Образ Docker | Назначение |
|---|---|---|
| `bot` | `datsescape-bot:local` | Игровой бот. Пишет состояния в `logs/<world>/<log_dir>/<round>.jsonl` и stdout в `runtime.log`. |
| `dashboard` | `datsescape-dashboard:local` | Веб-дашборд игры (текущий и следующий раунд, таймеры, лидерборд `/stats`, серверные логи, автообновление `Refresh in`). |
| `visualizer` | `datsescape-visualizer:local` | Интерактивный 3D-визуализатор `.jsonl`-логов с режимами `LIVE` и `TIMELINE` и байтовым индексом (работает на файлах 300+ МБ с минимальным расходом RAM). |
| `scheduler` *(round_runner)* | `datsescape-round-runner:local` | Оркестратор раундов: опрашивает `/api/rounds` и автоматически запускает, ротирует и останавливает целевой `bot`-контейнер по границам раундов через API консоли. |

---

## Структура репозитория

```text
console/
├── cli.sh                  # CLI для сборки, запуска и статуса стека
├── docker-compose.yaml     # Описание образов и сервиса console
├── .env.example            # Шаблон переменных окружения
├── core/                   # Ядро консоли (HTTP API, SQLite, Docker runner, Web UI)
├── bots/                   # Боты по мирам (snake3d/, datsescape/) + Dockerfile
├── dashboards/             # Веб-дашборды по мирам (snake3d/) + Dockerfile
├── visualizers/            # Веб-визуализаторы по мирам (snake3d/) + Dockerfile
└── round_runners/          # Авто-оркестраторы раундов по мирам (snake3d/) + Dockerfile
```

---

## Быстрый старт

### 1. Настройка `.env`

```bash
cp .env.example .env
```

Задайте в `.env` собственный `CONSOLE_AUTH_PASS` и при необходимости
`CONSOLE_AUTH_USER` (по умолчанию `admin`). Без пароля консоль не запускается;
пароль `change-me-now` также запрещён. Общего пароля по умолчанию нет.

Основные переменные:
- `BOT_CONSOLE_PORT` — порт консоли (по умолчанию `8090`).
- `CONSOLE_DATA_DIR` / `CONSOLE_DB_FILE` — директория и имя файла SQLite-БД (по умолчанию `./data` и `console.db`).
- `CONSOLE_LOGS_DIR` — директория логов и `.jsonl`-записей (по умолчанию `./logs`).
- `CONSOLE_AUTH_USER` / `CONSOLE_AUTH_PASS` — логин и пароль оператора.
- `CONSOLE_AUTH_COOKIE_SECURE=1` — для доступа через HTTPS reverse proxy,
  сохраняющий внешний `Host`; для локального HTTP оставьте `0`.

### 2. Сборка и запуск

```bash
bash cli.sh up
```

После старта консоль доступна по адресу `http://127.0.0.1:8090`.

Войдите с логином и паролем из `.env`. Вход защищает интерфейс, API, логи,
управление контейнерами и встроенные Web Views. Сессия действует сутки;
**Sign Out** отзывает её сразу, перезапуск консоли сбрасывает все сессии.
После пяти неудачных попыток с одного IP вход блокируется на минуту.
Изменяющие запросы с чужого сайта отклоняются.

Порт по умолчанию опубликован только на `127.0.0.1`. Для удалённого доступа
используйте HTTPS reverse proxy и включите `CONSOLE_AUTH_COOKIE_SECURE=1`.
Планировщики получают служебный токен автоматически; после смены пароля
пересоздайте консоль и перезапустите scheduler-контейнеры. При первом переходе
на авторизацию пересоберите образы `console` и `round-runner` и перезапустите
планировщики, чтобы они получили новый клиент и токен.

### 3. Частичная пересборка без остановки остальных сервисов

Если вы поменяли код только бота (или только визуализатора/дашборда), пересоберите нужный образ — работающие `round_runner` и другие контейнеры не остановятся:

```bash
bash cli.sh build bot          # пересобрать только ботов
bash cli.sh build dashboard    # пересобрать только дашборды
bash cli.sh build visualizer   # пересобрать только визуализаторы
bash cli.sh build round-runner # пересобрать только оркестраторы раундов
bash cli.sh build console      # пересобрать саму консоль
```

После пересборки нажмите **Restart** только у обновлённого контейнера во вкладке **Containers**.

### Сервисы для мира с произвольным slug

Поле Entrypoint у World задаёт скрипт бота. Для dashboard, visualizer и
scheduler пустой Entrypoint у Image означает путь по шаблону
`console/<service>/<world_slug>/...`. Если новый мир использует код другой
игры, задайте Entrypoint отдельно у каждого такого Image.

Например, для мира `local`, работающего по протоколу DatsEscape:

| Kind | Entrypoint у Image | Extra Arguments |
|---|---|---|
| visualizer | `console/visualizers/datsescape/visualizer.py` | `--logs-dir logs/local` |
| dashboard | `console/dashboards/datsescape/dashboard.py` | |
| scheduler | `console/round_runners/datsescape/scheduler.py` | |

Для visualizer каталог должен совпадать с каталогом записей бота.
Консольный бот мира `local` пишет в `logs/local/<log_name>/`, а скрипт
`run_stadescape_bot.sh` — в `logs/stadescape/bot/`. Для мира со slug
`stadescape` и консольного бота используйте `--logs-dir logs/stadescape`.
Эти параметры меняются через **Images → Edit**; затем сохраните настройки
и перезапустите контейнер. Пересборка образа при изменении параметров не нужна.

### 4. Прочие команды CLI

```bash
bash cli.sh status   # статус консоли и всех активных подов
bash cli.sh logs     # логи самой консоли
bash cli.sh stop     # остановить стек консоли
```

---

## Тесты

```bash
python3 -m unittest discover -s core/tests -v
```
