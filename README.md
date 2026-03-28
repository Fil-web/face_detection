# Face Recognition App

Локальное веб-приложение для распознавания лиц через камеру браузера.

## Что умеет

- показывает видео с камеры в браузере
- находит и распознаёт лица по базе фотографий
- позволяет добавлять людей через интерфейс
- сохраняет найденные кадры
- ведёт журнал событий
- поддерживает выбор камеры, тему, компактный режим и настройки качества

## Быстрый старт

1. Открой терминал.
2. Перейди в папку проекта:

```bash
cd /Users/fil/Desktop/face_recognition
```

3. Запусти приложение:

```bash
./start
```

4. Открой в браузере:

[http://127.0.0.1:5002](http://127.0.0.1:5002)

5. Разреши доступ к камере.

## Запуск

```bash
cd /Users/fil/Desktop/face_recognition
./start
```

Открыть в браузере:

[http://127.0.0.1:5002](http://127.0.0.1:5002)

Остановка:

```bash
./stop
```

## Структура

- [examples/browser_face_recognition_app.py](/Users/fil/Desktop/face_recognition/examples/browser_face_recognition_app.py) — основное приложение
- [known_people](/Users/fil/Desktop/face_recognition/known_people) — база фотографий людей
- [detections](/Users/fil/Desktop/face_recognition/detections) — сохранённые кадры
- [logs](/Users/fil/Desktop/face_recognition/logs) — журнал и настройки
- [start](/Users/fil/Desktop/face_recognition/start) — запуск
- [stop](/Users/fil/Desktop/face_recognition/stop) — остановка

## Docker

Docker-файлы в проекте подготовлены, но для обычного локального использования не нужны.

## Частые проблемы

`Не открывается 5002`

- запусти ещё раз:

```bash
./start
```

- проверь, что сервер слушает порт:

```bash
lsof -nP -iTCP:5002 -sTCP:LISTEN
```

- если порт занят или процесс завис, останови приложение и запусти снова:

```bash
./stop
./start
```

`Браузер не даёт доступ к камере`

- проверь, что открыт именно адрес [http://127.0.0.1:5002](http://127.0.0.1:5002)
- разреши доступ к камере в браузере
- закрой другие приложения, которые могут держать камеру
- в интерфейсе открой вкладку `Настройки` и выбери нужную камеру

`После запуска открывается пустая страница или старая ошибка`

- сделай жёсткое обновление:

```bash
Cmd + Shift + R
```

- или закрой вкладку и открой адрес заново

`Не сохраняются лица`

- проверь, что у человека есть фотографии в папке [known_people](/Users/fil/Desktop/face_recognition/known_people)
- или добавь человека через интерфейс во вкладке `База лиц`

`Не работает Docker`

- для этого проекта Docker не обязателен
- основной рабочий запуск: `./start`

## GitHub

Если будешь заливать в новый репозиторий:

```bash
git add .
git commit -m "Initial app version"
git branch -M main
git remote add origin https://github.com/ТВОЙ_ЛОГИН/ИМЯ_РЕПО.git
git push -u origin main
```
