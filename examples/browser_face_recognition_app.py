import base64
import io
import json
import math
import re
import tempfile
import time
import zipfile
from pathlib import Path

import face_recognition
import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image
from sklearn import neighbors


BASE_DIR = Path(__file__).resolve().parent.parent
KNOWN_PEOPLE_DIR = BASE_DIR / "known_people"
DETECTIONS_DIR = BASE_DIR / "detections"
LOGS_DIR = BASE_DIR / "logs"
EVENT_LOG_PATH = LOGS_DIR / "recognition_log.jsonl"
SETTINGS_PATH = LOGS_DIR / "app_settings.json"
BACKUPS_DIR = LOGS_DIR / "backups"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DISTANCE_THRESHOLD = 0.48
SAVE_COOLDOWN_SECONDS = 3
MAX_LOG_ENTRIES = 50
DEFAULT_SETTINGS = {
    "show_points": True,
    "mirrored": True,
    "threshold": 0.48,
    "save_mode_policy": "known_only",
    "gallery_limit": 120,
    "gallery_sort": "newest",
    "quiet_mode": False,
    "profile": "home",
    "camera_id": "",
    "quality_mode": "balanced",
    "compact_mode": False,
    "theme_mode": "dark",
}

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

_recognizer = None
_last_saved_at = 0.0


HTML_PAGE = """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Распознавание лиц</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0e1411;
      --panel: #15201a;
      --accent: #8ef7b1;
      --accent-2: #4fcf87;
      --text: #eef7f0;
      --muted: #9ab7a0;
      --danger: #ff7d7d;
    }
    body.light-theme {
      color-scheme: light;
      --bg: #eef4ef;
      --panel: #ffffff;
      --accent: #58cb83;
      --accent-2: #2ea966;
      --text: #173224;
      --muted: #5f7e6d;
      --danger: #cf5f5f;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "SF Mono", "Menlo", monospace;
      background:
        radial-gradient(circle at top, rgba(79, 207, 135, 0.18), transparent 30%),
        linear-gradient(180deg, #0c120f, var(--bg));
      color: var(--text);
      min-height: 100vh;
    }
    body.light-theme {
      background:
        radial-gradient(circle at top, rgba(79, 207, 135, 0.12), transparent 28%),
        linear-gradient(180deg, #f7fbf7, var(--bg));
    }
    body.compact .panel {
      padding: 12px;
      border-radius: 14px;
    }
    body.compact .subtitle,
    body.compact .small,
    body.compact .meta {
      display: none;
    }
    body.compact .wrap {
      gap: 12px;
      margin: 16px auto;
    }
    body.compact .controls {
      gap: 8px;
    }
    body.compact button {
      padding: 10px 14px;
    }
    body.compact .list {
      gap: 8px;
    }
    .wrap {
      width: min(1240px, calc(100vw - 32px));
      margin: 24px auto;
      display: grid;
      gap: 16px;
    }
    .panel {
      background: linear-gradient(180deg, rgba(29, 45, 36, 0.94), rgba(21, 32, 26, 0.94));
      border: 1px solid rgba(142, 247, 177, 0.16);
      border-radius: 18px;
      padding: 16px;
      box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
    }
    body.light-theme .panel {
      background: linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(243, 249, 244, 0.98));
      border: 1px solid rgba(46, 169, 102, 0.14);
      box-shadow: 0 16px 40px rgba(38, 71, 49, 0.08);
    }
    .title {
      margin: 0 0 8px;
      font-size: clamp(24px, 4vw, 40px);
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
    .subtitle {
      margin: 0;
      color: var(--muted);
      line-height: 1.5;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
    }
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }
    .tab-btn {
      border: 1px solid rgba(142, 247, 177, 0.16);
      background: rgba(255, 255, 255, 0.03);
      color: var(--text);
    }
    .tab-btn.active {
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #072111;
    }
    .toggles {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
      margin-left: auto;
    }
    .toggle {
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
    }
    .toggle input[type="checkbox"] {
      width: 16px;
      height: 16px;
      accent-color: var(--accent-2);
    }
    .range-wrap {
      min-width: 220px;
      display: grid;
      gap: 4px;
      color: var(--muted);
      font-size: 13px;
    }
    .range-wrap input[type="range"] {
      width: 100%;
      accent-color: var(--accent-2);
    }
    button {
      border: 0;
      border-radius: 999px;
      padding: 12px 18px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #072111;
      font-weight: 700;
      cursor: pointer;
    }
    button.secondary {
      background: linear-gradient(135deg, #d4ffd8, #8ef7b1);
    }
    button:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }
    input[type="text"], input[type="file"] {
      width: 100%;
      border: 1px solid rgba(255,255,255,0.14);
      background: rgba(255,255,255,0.04);
      color: var(--text);
      border-radius: 12px;
      padding: 12px;
      font: inherit;
    }
    label {
      display: grid;
      gap: 8px;
      color: var(--muted);
      font-size: 14px;
    }
    .form {
      display: grid;
      gap: 12px;
    }
    .status {
      color: var(--muted);
    }
    .danger {
      color: var(--danger);
    }
    .grid {
      display: grid;
      gap: 16px;
      grid-template-columns: 2fr 1fr;
    }
    .camera-layout {
      display: grid;
      gap: 16px;
    }
    .tab-panel {
      display: none;
    }
    .tab-panel.active {
      display: grid;
      gap: 16px;
    }
    .video-shell {
      position: relative;
      overflow: hidden;
      border-radius: 18px;
      background: #09100c;
      aspect-ratio: 16 / 9;
      display: grid;
      place-items: center;
    }
    video {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      transform: scaleX(-1);
      opacity: 0;
      pointer-events: none;
    }
    canvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .stack {
      display: grid;
      gap: 16px;
    }
    .list {
      margin: 0;
      padding: 0;
      list-style: none;
      display: grid;
      gap: 10px;
      max-height: 320px;
      overflow: auto;
    }
    .chip {
      padding: 10px 12px;
      border-radius: 12px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.06);
      line-height: 1.45;
    }
    .small {
      font-size: 12px;
      color: var(--muted);
    }
    code {
      color: #d8ffe5;
    }
    .people-list {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
      gap: 14px;
      margin-top: 10px;
    }
    .person-card {
      display: grid;
      gap: 12px;
      padding: 14px;
      border-radius: 16px;
      background: rgba(255,255,255,0.05);
      border: 1px solid rgba(255,255,255,0.08);
    }
    .person-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .person-pill {
      padding: 6px 10px;
      border-radius: 999px;
      background: rgba(255,255,255,0.06);
      border: 1px solid rgba(255,255,255,0.08);
      font-size: 12px;
    }
    .person-photos {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(88px, 1fr));
      gap: 10px;
    }
    .person-photo-card {
      display: grid;
      gap: 6px;
    }
    .person-photo-select {
      display: flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
    }
    .person-photo-card img {
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      border-radius: 10px;
      background: #0b120e;
    }
    .tiny-btn {
      padding: 8px 10px;
      border-radius: 10px;
      font-size: 12px;
    }
    .gallery-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
      gap: 14px;
    }
    .pager {
      display: flex;
      gap: 10px;
      align-items: center;
      justify-content: center;
      margin-top: 16px;
      color: var(--muted);
    }
    .gallery-card {
      display: grid;
      gap: 10px;
      padding: 12px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.07);
    }
    .gallery-card img {
      width: 100%;
      aspect-ratio: 4 / 3;
      object-fit: cover;
      border-radius: 12px;
      background: #0b120e;
    }
    .gallery-actions {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .ghost-btn {
      border: 1px solid rgba(255, 255, 255, 0.1);
      background: rgba(255, 255, 255, 0.04);
      color: var(--text);
    }
    .ghost-btn.active {
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #072111;
      border-color: transparent;
    }
    .danger-btn {
      background: linear-gradient(135deg, #ff9d9d, #ff7d7d);
      color: #301010;
    }
    .meta {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }
    @media (max-width: 980px) {
      .grid {
        grid-template-columns: 1fr;
      }
      .toggles {
        margin-left: 0;
      }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="panel tabs">
      <button class="tab-btn active" data-tab="screen">Экран</button>
      <button class="tab-btn" data-tab="faces">Лица</button>
      <button class="tab-btn" data-tab="gallery">Галерея</button>
      <button class="tab-btn" data-tab="people">База лиц</button>
      <button class="tab-btn" data-tab="settings">Настройки</button>
      <button class="tab-btn" data-tab="logs">Журнал</button>
    </section>

    <section id="panel-screen" class="tab-panel active camera-layout">
      <section class="panel controls">
        <button id="startBtn">Запустить камеру</button>
        <button id="stopBtn" disabled>Остановить</button>
        <button id="snapshotBtn" class="secondary" disabled>Сделать снимок</button>
        <span id="status" class="status">Ожидание запуска</span>
      </section>

      <section class="panel">
        <div class="video-shell">
          <video id="video" autoplay playsinline muted></video>
          <canvas id="overlay"></canvas>
        </div>
      </section>
    </section>

    <section id="panel-faces" class="tab-panel">
      <section class="panel">
        <h2 style="margin-top:0;">Распознанные лица</h2>
        <ul id="faces" class="list">
          <li class="chip">Лица пока не найдены</li>
        </ul>
        <p id="saveInfo" class="subtitle" style="margin-top:14px;"></p>
      </section>
    </section>

    <section id="panel-gallery" class="tab-panel">
      <section class="panel">
        <div class="controls">
          <h2 style="margin:0;">Галерея кадров</h2>
          <button id="refreshGalleryBtn" class="secondary">Обновить галерею</button>
          <button id="clearGalleryBtn" class="danger-btn">Очистить detections</button>
          <label class="range-wrap" style="min-width:200px;">
            <span>Сортировка галереи</span>
            <select id="gallerySort" style="width:100%; border: 1px solid rgba(255,255,255,0.14); background: rgba(255,255,255,0.04); color: var(--text); border-radius: 12px; padding: 10px; font: inherit;">
              <option value="newest">Сначала новые</option>
              <option value="oldest">Сначала старые</option>
              <option value="name_asc">По имени A-Z</option>
              <option value="name_desc">По имени Z-A</option>
            </select>
          </label>
        </div>
        <p id="galleryStatus" class="subtitle" style="margin-top:12px;">Здесь можно просматривать и удалять сохранённые кадры.</p>
        <div id="galleryGrid" class="gallery-grid" style="margin-top:16px;"></div>
        <div class="pager">
          <button id="galleryPrevBtn" class="ghost-btn">Назад</button>
          <span id="galleryPageInfo">Страница 1</span>
          <button id="galleryNextBtn" class="ghost-btn">Вперёд</button>
        </div>
      </section>
    </section>

    <section id="panel-people" class="tab-panel">
      <section class="panel">
        <h2 style="margin-top:0;">База лиц</h2>
        <p id="enrollStatus" class="subtitle" style="margin-top:12px;">Можно добавлять, удалять и импортировать фото прямо из интерфейса.</p>
        <div class="controls" style="margin-top:12px;">
          <label class="range-wrap" style="min-width:240px;">
            <span>Поиск по людям</span>
            <input id="peopleSearchInput" type="text" placeholder="Например: Даня">
          </label>
          <button id="deleteSelectedPhotosBtn" class="danger-btn">Удалить выбранные фото</button>
        </div>
        <div id="knownPeople" class="people-list"></div>
        <h2 style="margin-top:20px;">Добавить человека</h2>
        <form id="enrollForm" class="form">
          <label>
            Имя человека
            <input id="personName" type="text" placeholder="Например: Иван" required>
          </label>
          <label>
            Фотографии
            <input id="personPhotos" type="file" accept=".jpg,.jpeg,.png" multiple required>
          </label>
          <button id="enrollBtn" type="submit">Загрузить в базу</button>
        </form>
      </section>
    </section>

    <section id="panel-settings" class="tab-panel">
      <section class="panel">
        <h2 style="margin-top:0;">Настройки</h2>
        <div class="controls">
          <label class="range-wrap" style="min-width:260px;">
            <span>Камера</span>
            <select id="cameraSelect" style="width:100%; border: 1px solid rgba(255,255,255,0.14); background: rgba(255,255,255,0.04); color: var(--text); border-radius: 12px; padding: 10px; font: inherit;"></select>
          </label>
          <button id="refreshCamerasBtn" class="ghost-btn" type="button">Обновить камеры</button>
          <button id="checkCameraBtn" class="ghost-btn" type="button">Проверить камеру</button>
        </div>
        <div class="chip" style="margin-top:12px;">
          <div class="controls" style="justify-content:space-between;">
            <strong id="cameraCardTitle">Текущая камера</strong>
            <span id="cameraStateBadge" class="ghost-btn" style="pointer-events:none;">Не активна</span>
          </div>
          <div id="cameraInfo" class="subtitle" style="margin-top:10px;">Камера пока не выбрана.</div>
          <div id="cameraQualityInfo" class="small" style="margin-top:8px;">Качество: баланс</div>
          <div id="cameraMetricsInfo" class="small" style="margin-top:8px;">FPS: 0.0 · задержка: 0мс</div>
        </div>
        <div class="gallery-actions" id="qualityPresets" style="margin-top:14px;">
          <button type="button" class="ghost-btn quality-btn" data-quality="fast">Быстро</button>
          <button type="button" class="ghost-btn quality-btn" data-quality="balanced">Баланс</button>
          <button type="button" class="ghost-btn quality-btn" data-quality="precise">Точно</button>
        </div>
        <div class="toggles" style="margin-left:0; margin-top:14px;">
          <label class="toggle">
            <input id="themeModeToggle" type="checkbox">
            <span>Светлая тема</span>
          </label>
          <label class="toggle">
            <input id="compactModeToggle" type="checkbox">
            <span>Компактный режим</span>
          </label>
          <label class="toggle">
            <input id="showPointsToggle" type="checkbox" checked>
            <span>Показывать точки</span>
          </label>
          <label class="toggle">
            <input id="mirrorToggle" type="checkbox" checked>
            <span>Зеркалить</span>
          </label>
          <label class="toggle">
            <input id="quietModeToggle" type="checkbox">
            <span>Тихий мониторинг</span>
          </label>
          <label class="range-wrap">
            <span>Чувствительность: <strong id="sensitivityValue">48%</strong></span>
            <input id="sensitivityRange" type="range" min="30" max="70" step="1" value="48">
          </label>
          <label class="range-wrap" style="min-width:180px;">
            <span>Что сохранять</span>
            <select id="saveModeSelect" style="width:100%; border: 1px solid rgba(255,255,255,0.14); background: rgba(255,255,255,0.04); color: var(--text); border-radius: 12px; padding: 10px; font: inherit;">
              <option value="known_only">Только известных</option>
              <option value="all">Сохранять всех</option>
            </select>
          </label>
          <label class="range-wrap" style="min-width:160px;">
            <span>Лимит автосохранений</span>
            <input id="galleryLimitInput" type="number" min="10" max="500" step="10" value="120">
          </label>
        </div>
        <div class="gallery-actions" id="profilePresets" style="margin-top:14px;">
          <button type="button" class="ghost-btn profile-btn" data-profile="home">Дом</button>
          <button type="button" class="ghost-btn profile-btn" data-profile="street">Улица</button>
          <button type="button" class="ghost-btn profile-btn" data-profile="night">Ночь</button>
        </div>
        <div class="controls" style="margin-top:16px;">
          <input id="importPeopleInput" type="file" accept=".zip" style="display:none;">
          <button id="backupPeopleBtn" class="secondary">Создать бэкап</button>
          <button id="exportPeopleBtn" class="secondary">Экспорт базы</button>
          <button id="importPeopleBtn" class="ghost-btn">Выбрать ZIP</button>
          <button id="confirmImportBtn" class="ghost-btn" disabled>Импортировать ZIP</button>
          <button id="clearLogsBtn" class="ghost-btn" type="button">Очистить журнал</button>
          <button id="clearAllBtn" class="danger-btn" type="button">Очистить detections и журнал</button>
          <button id="resetSettingsBtn" class="danger-btn" type="button">Сбросить все настройки</button>
        </div>
        <div id="importPreview" class="list" style="margin-top:12px;"></div>
      </section>
    </section>

    <section id="panel-logs" class="tab-panel">
      <section class="panel">
        <div class="controls">
          <h2 style="margin:0;">Журнал событий</h2>
          <button id="refreshLogBtn" class="secondary">Обновить журнал</button>
        </div>
        <ul id="logEntries" class="list" style="margin-top:16px;">
          <li class="chip">Журнал пока пуст</li>
        </ul>
      </section>
    </section>
  </div>

  <script>
    const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));
    const tabPanels = {
      screen: document.getElementById("panel-screen"),
      faces: document.getElementById("panel-faces"),
      gallery: document.getElementById("panel-gallery"),
      people: document.getElementById("panel-people"),
      settings: document.getElementById("panel-settings"),
      logs: document.getElementById("panel-logs")
    };
    const startBtn = document.getElementById("startBtn");
    const stopBtn = document.getElementById("stopBtn");
    const snapshotBtn = document.getElementById("snapshotBtn");
    const refreshLogBtn = document.getElementById("refreshLogBtn");
    const refreshGalleryBtn = document.getElementById("refreshGalleryBtn");
    const clearGalleryBtn = document.getElementById("clearGalleryBtn");
    const gallerySortEl = document.getElementById("gallerySort");
    const galleryPrevBtn = document.getElementById("galleryPrevBtn");
    const galleryNextBtn = document.getElementById("galleryNextBtn");
    const galleryPageInfoEl = document.getElementById("galleryPageInfo");
    const themeModeToggle = document.getElementById("themeModeToggle");
    const compactModeToggle = document.getElementById("compactModeToggle");
    const showPointsToggle = document.getElementById("showPointsToggle");
    const mirrorToggle = document.getElementById("mirrorToggle");
    const quietModeToggle = document.getElementById("quietModeToggle");
    const sensitivityRange = document.getElementById("sensitivityRange");
    const sensitivityValue = document.getElementById("sensitivityValue");
    const saveModeSelect = document.getElementById("saveModeSelect");
    const galleryLimitInput = document.getElementById("galleryLimitInput");
    const cameraSelect = document.getElementById("cameraSelect");
    const cameraInfoEl = document.getElementById("cameraInfo");
    const refreshCamerasBtn = document.getElementById("refreshCamerasBtn");
    const checkCameraBtn = document.getElementById("checkCameraBtn");
    const cameraCardTitleEl = document.getElementById("cameraCardTitle");
    const cameraStateBadgeEl = document.getElementById("cameraStateBadge");
    const cameraQualityInfoEl = document.getElementById("cameraQualityInfo");
    const cameraMetricsInfoEl = document.getElementById("cameraMetricsInfo");
    const enrollForm = document.getElementById("enrollForm");
    const enrollBtn = document.getElementById("enrollBtn");
    const exportPeopleBtn = document.getElementById("exportPeopleBtn");
    const backupPeopleBtn = document.getElementById("backupPeopleBtn");
    const importPeopleBtn = document.getElementById("importPeopleBtn");
    const importPeopleInput = document.getElementById("importPeopleInput");
    const confirmImportBtn = document.getElementById("confirmImportBtn");
    const clearLogsBtn = document.getElementById("clearLogsBtn");
    const clearAllBtn = document.getElementById("clearAllBtn");
    const resetSettingsBtn = document.getElementById("resetSettingsBtn");
    const deleteSelectedPhotosBtn = document.getElementById("deleteSelectedPhotosBtn");
    const peopleSearchInput = document.getElementById("peopleSearchInput");
    const personNameInput = document.getElementById("personName");
    const personPhotosInput = document.getElementById("personPhotos");
    const importPreviewEl = document.getElementById("importPreview");
    const profileButtons = Array.from(document.querySelectorAll("[data-profile]"));
    const qualityButtons = Array.from(document.querySelectorAll("[data-quality]"));
    const enrollStatusEl = document.getElementById("enrollStatus");
    const knownPeopleEl = document.getElementById("knownPeople");
    const statusEl = document.getElementById("status");
    const facesEl = document.getElementById("faces");
    const saveInfoEl = document.getElementById("saveInfo");
    const logEntriesEl = document.getElementById("logEntries");
    const galleryGridEl = document.getElementById("galleryGrid");
    const galleryStatusEl = document.getElementById("galleryStatus");
    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const drawCtx = overlay.getContext("2d");
    const captureCanvas = document.createElement("canvas");
    const captureCtx = captureCanvas.getContext("2d");

    let stream = null;
    let timer = null;
    let busy = false;
    let renderLoopId = null;
    let trackCounter = 1;
    let trackedFaces = [];
    let showPoints = true;
    let isMirrored = true;
    let recognitionThreshold = 0.48;
    const selectedPersonPhotos = new Set();
    let peopleSearchQuery = "";
    let gallerySortMode = "newest";
    let galleryPage = 1;
    const galleryPageSize = 12;
    let saveMode = "known_only";
    let galleryLimit = 120;
    let quietMode = false;
    let compactMode = false;
    let activeProfile = "home";
    let selectedCameraId = "";
    let selectedCameraLabel = "";
    let qualityMode = "balanced";
    let pendingImportFile = null;
    let themeMode = "dark";
    let previewFps = 0;
    let lastLatencyMs = 0;
    let renderFrameCount = 0;
    let renderFpsStartedAt = 0;
    const PROFILE_PRESETS = {
      home: { threshold: 0.48, quiet_mode: false, mirrored: true, show_points: true, save_mode_policy: "known_only", gallery_limit: 120 },
      street: { threshold: 0.56, quiet_mode: false, mirrored: true, show_points: false, save_mode_policy: "all", gallery_limit: 180 },
      night: { threshold: 0.62, quiet_mode: true, mirrored: true, show_points: false, save_mode_policy: "known_only", gallery_limit: 80 }
    };
    const QUALITY_PRESETS = {
      fast: { width: 640, height: 360, interval: 280, label: "быстро" },
      balanced: { width: 960, height: 540, interval: 450, label: "баланс" },
      precise: { width: 1280, height: 720, interval: 700, label: "точно" }
    };

    function switchTab(tabName) {
      for (const [name, panel] of Object.entries(tabPanels)) {
        panel.classList.toggle("active", name === tabName);
      }
      for (const button of tabButtons) {
        button.classList.toggle("active", button.dataset.tab === tabName);
      }
    }

    function setStatus(text, isError = false) {
      statusEl.textContent = text;
      statusEl.className = isError ? "status danger" : "status";
    }

    function setEnrollStatus(text, isError = false) {
      enrollStatusEl.textContent = text;
      enrollStatusEl.className = isError ? "subtitle danger" : "subtitle";
    }

    function framePayload() {
      captureCanvas.width = video.videoWidth;
      captureCanvas.height = video.videoHeight;
      captureCtx.clearRect(0, 0, captureCanvas.width, captureCanvas.height);
      captureCtx.save();
      if (isMirrored) {
        captureCtx.scale(-1, 1);
        captureCtx.drawImage(video, -captureCanvas.width, 0, captureCanvas.width, captureCanvas.height);
      } else {
        captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      }
      captureCtx.restore();
      return captureCanvas.toDataURL("image/jpeg", 0.78);
    }

    function updateSensitivityLabel() {
      sensitivityValue.textContent = `${Math.round(recognitionThreshold * 100)}%`;
    }

    function applyCompactMode() {
      document.body.classList.toggle("compact", compactMode);
    }

    function applyThemeMode() {
      document.body.classList.toggle("light-theme", themeMode === "light");
    }

    function updateCameraInfo() {
      const quality = QUALITY_PRESETS[qualityMode] || QUALITY_PRESETS.balanced;
      cameraQualityInfoEl.textContent = `Качество: ${quality.label} · ${quality.width}x${quality.height} · интервал ${quality.interval}мс`;
      cameraMetricsInfoEl.textContent = `FPS: ${previewFps.toFixed(1)} · задержка: ${Math.round(lastLatencyMs)}мс`;
      cameraStateBadgeEl.textContent = stream ? "Активна" : "Не активна";
      cameraStateBadgeEl.classList.toggle("active", Boolean(stream));
      cameraCardTitleEl.textContent = selectedCameraLabel || "Текущая камера";
      if (selectedCameraLabel) {
        cameraInfoEl.textContent = `Подключаться к камере: ${selectedCameraLabel}`;
        return;
      }
      if (selectedCameraId) {
        cameraInfoEl.textContent = `Подключаться к камере: ${selectedCameraId}`;
        return;
      }
      cameraInfoEl.textContent = "Камера пока не выбрана.";
    }

    function updatePreviewMetrics(now) {
      if (!renderFpsStartedAt) {
        renderFpsStartedAt = now;
        renderFrameCount = 0;
      }
      renderFrameCount += 1;
      const elapsed = now - renderFpsStartedAt;
      if (elapsed >= 800) {
        previewFps = (renderFrameCount * 1000) / elapsed;
        renderFrameCount = 0;
        renderFpsStartedAt = now;
        updateCameraInfo();
      }
    }

    async function refreshCameraList() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
        cameraInfoEl.textContent = "Браузер не поддерживает список камер.";
        return;
      }

      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const cameras = devices.filter((device) => device.kind === "videoinput");
        cameraSelect.innerHTML = "";

        if (!cameras.length) {
          const option = document.createElement("option");
          option.value = "";
          option.textContent = "Камеры не найдены";
          cameraSelect.appendChild(option);
          updateCameraInfo();
          return;
        }

        const emptyOption = document.createElement("option");
        emptyOption.value = "";
        emptyOption.textContent = "Камера по умолчанию";
        cameraSelect.appendChild(emptyOption);

        cameras.forEach((camera, index) => {
          const option = document.createElement("option");
          option.value = camera.deviceId;
          option.textContent = camera.label || `Камера ${index + 1}`;
          cameraSelect.appendChild(option);
        });

        const availableCamera = cameras.find((camera) => camera.deviceId === selectedCameraId);
        if (availableCamera) {
          selectedCameraLabel = availableCamera.label || selectedCameraLabel;
          cameraSelect.value = selectedCameraId;
        } else {
          cameraSelect.value = "";
          if (!selectedCameraLabel && cameras[0]) {
            selectedCameraLabel = cameras[0].label || "";
          }
        }
        updateCameraInfo();
      } catch (error) {
        cameraInfoEl.textContent = `Не удалось получить список камер: ${error.message}`;
      }
    }

    function syncControlsFromState() {
      showPointsToggle.checked = showPoints;
      mirrorToggle.checked = isMirrored;
      quietModeToggle.checked = quietMode;
      themeModeToggle.checked = themeMode === "light";
      compactModeToggle.checked = compactMode;
      sensitivityRange.value = String(Math.round(recognitionThreshold * 100));
      saveModeSelect.value = saveMode;
      galleryLimitInput.value = String(galleryLimit);
      gallerySortEl.value = gallerySortMode;
      cameraSelect.value = selectedCameraId;
      profileButtons.forEach((button) => {
        button.classList.toggle("active", button.dataset.profile === activeProfile);
      });
      qualityButtons.forEach((button) => {
        button.classList.toggle("active", button.dataset.quality === qualityMode);
      });
      applyThemeMode();
      applyCompactMode();
      updateCameraInfo();
      updateSensitivityLabel();
    }

    function renderImportPreview(preview) {
      if (!preview || !preview.people || !preview.people.length) {
        importPreviewEl.innerHTML = '<div class="chip">Предпросмотр ZIP пока пуст</div>';
        return;
      }

      const cards = preview.people.map((person) => {
        const sample = (person.samples || []).length
          ? `<div class="meta">Примеры: ${person.samples.join(", ")}</div>`
          : "";
        return `
          <div class="chip">
            <strong>${person.name}</strong>
            <div class="small">Файлов: ${person.count}</div>
            ${sample}
          </div>
        `;
      }).join("");

      importPreviewEl.innerHTML = `
        <div class="chip"><strong>ZIP готов к импорту</strong><div class="small">Людей: ${preview.people.length} · файлов: ${preview.total_files}</div></div>
        ${cards}
      `;
    }

    function applyProfile(profileName) {
      const preset = PROFILE_PRESETS[profileName];
      if (!preset) {
        return;
      }
      activeProfile = profileName;
      recognitionThreshold = preset.threshold;
      quietMode = preset.quiet_mode;
      isMirrored = preset.mirrored;
      showPoints = preset.show_points;
      saveMode = preset.save_mode_policy;
      galleryLimit = preset.gallery_limit;
      syncControlsFromState();
      saveSettings();
      setStatus(`Профиль активирован: ${profileName === "home" ? "дом" : profileName === "street" ? "улица" : "ночь"}`);
    }

    function renderKnownPeople(people) {
      knownPeopleEl.innerHTML = "";
      const filteredPeople = (people || []).filter((person) =>
        person.name.toLowerCase().includes(peopleSearchQuery)
      );
      if (!filteredPeople.length) {
        knownPeopleEl.innerHTML = '<div class="chip">База пока пустая</div>';
        return;
      }

      for (const person of filteredPeople) {
        const photos = (person.photos || []).map((photo) => `
          <div class="person-photo-card">
            <label class="person-photo-select">
              <input type="checkbox" data-select-person-photo="${person.name}::${photo.name}" ${selectedPersonPhotos.has(`${person.name}::${photo.name}`) ? "checked" : ""}>
              <span>Выбрать</span>
            </label>
            <img src="${photo.url}" alt="${photo.name}">
            <button class="tiny-btn ghost-btn" data-delete-person-photo="${person.name}::${photo.name}">Удалить фото</button>
          </div>
        `).join("");

        const card = document.createElement("article");
        card.className = "person-card";
        card.innerHTML = `
          <div class="person-head">
            <div>
              <strong>${person.name}</strong>
              <div class="meta">Фотографий: ${person.image_count}</div>
            </div>
            <div class="person-pill">${person.image_count}</div>
          </div>
          <div class="person-photos">
            ${photos || '<div class="chip">Фото пока нет</div>'}
          </div>
          <div class="gallery-actions">
            <a class="ghost-btn" href="/api/people/${encodeURIComponent(person.name)}/archive" target="_blank" rel="noopener noreferrer">Скачать архив</a>
            <button class="danger-btn" data-delete-person="${person.name}">Удалить человека</button>
          </div>
        `;
        knownPeopleEl.appendChild(card);
      }
    }

    function renderGallery(items) {
      const sortedItems = [...(items || [])];
      sortedItems.sort((a, b) => {
        if (gallerySortMode === "oldest") {
          return a.timestamp - b.timestamp;
        }
        if (gallerySortMode === "name_asc") {
          return a.name.localeCompare(b.name, "ru");
        }
        if (gallerySortMode === "name_desc") {
          return b.name.localeCompare(a.name, "ru");
        }
        return b.timestamp - a.timestamp;
      });

      const totalPages = Math.max(1, Math.ceil(sortedItems.length / galleryPageSize));
      if (galleryPage > totalPages) {
        galleryPage = totalPages;
      }
      const startIndex = (galleryPage - 1) * galleryPageSize;
      const pageItems = sortedItems.slice(startIndex, startIndex + galleryPageSize);

      galleryGridEl.innerHTML = "";
      if (!sortedItems.length) {
        galleryGridEl.innerHTML = '<div class="chip">Галерея пока пустая</div>';
        galleryPageInfoEl.textContent = "Страница 1 из 1";
        galleryPrevBtn.disabled = true;
        galleryNextBtn.disabled = true;
        return;
      }

      for (const item of pageItems) {
        const card = document.createElement("article");
        card.className = "gallery-card";
        card.innerHTML = `
          <img src="${item.url}" alt="${item.name}">
          <div>
            <strong>${item.name}</strong>
            <div class="meta">${item.created_at} · ${item.size_kb} KB</div>
          </div>
          <div class="gallery-actions">
            <a class="ghost-btn" href="${item.url}" target="_blank" rel="noopener noreferrer">Открыть</a>
            <button class="danger-btn" data-delete-gallery="${item.name}">Удалить</button>
          </div>
        `;
        galleryGridEl.appendChild(card);
      }

      galleryPageInfoEl.textContent = `Страница ${galleryPage} из ${totalPages}`;
      galleryPrevBtn.disabled = galleryPage <= 1;
      galleryNextBtn.disabled = galleryPage >= totalPages;
    }

    async function fetchGallery() {
      try {
        const response = await fetch("/api/gallery");
        const result = await response.json();
        renderGallery(result.items || []);
        galleryStatusEl.textContent = result.items && result.items.length
          ? `Кадров в галерее: ${result.items.length} · лимит ${galleryLimit}`
          : "Галерея пока пустая.";
        galleryStatusEl.className = "subtitle";
      } catch (error) {
        galleryStatusEl.textContent = `Ошибка чтения галереи: ${error.message}`;
        galleryStatusEl.className = "subtitle danger";
      }
    }

    async function deleteGalleryItem(name) {
      if (!window.confirm(`Удалить файл ${name}?`)) {
        return;
      }
      try {
        const response = await fetch(`/api/gallery/${encodeURIComponent(name)}`, {
          method: "DELETE"
        });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось удалить файл.");
        }
        galleryStatusEl.className = "subtitle";
        galleryStatusEl.textContent = `Удалён файл: ${name}`;
        await fetchGallery();
      } catch (error) {
        galleryStatusEl.className = "subtitle danger";
        galleryStatusEl.textContent = error.message;
      }
    }

    async function clearGallery() {
      if (!window.confirm("Очистить всю галерею detections?")) {
        return;
      }
      try {
        const response = await fetch("/api/gallery", { method: "DELETE" });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось очистить галерею.");
        }
        galleryStatusEl.className = "subtitle";
        galleryStatusEl.textContent = `Удалено файлов: ${result.deleted_count}`;
        await fetchGallery();
      } catch (error) {
        galleryStatusEl.className = "subtitle danger";
        galleryStatusEl.textContent = error.message;
      }
    }

    async function fetchKnownPeople() {
      try {
        const response = await fetch("/api/people");
        const result = await response.json();
        renderKnownPeople(result.people || []);
        enrollStatusEl.className = "subtitle";
      } catch (error) {
        setEnrollStatus(`Ошибка чтения базы: ${error.message}`, true);
      }
    }

    async function createPeopleBackup() {
      try {
        const response = await fetch("/api/people/backup", { method: "POST" });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось создать бэкап.");
        }
        setEnrollStatus(`Бэкап сохранён: ${result.backup_path}`);
      } catch (error) {
        setEnrollStatus(error.message, true);
      }
    }

    async function previewPeopleArchive(file) {
      const formData = new FormData();
      formData.append("archive", file);
      setEnrollStatus("Проверяю ZIP-архив...");
      confirmImportBtn.disabled = true;

      try {
        const response = await fetch("/api/people/import/preview", {
          method: "POST",
          body: formData
        });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось прочитать архив.");
        }
        pendingImportFile = file;
        renderImportPreview(result);
        confirmImportBtn.disabled = false;
        setEnrollStatus(`ZIP проверен: ${result.total_files} фото, ${result.people.length} человек.`);
      } catch (error) {
        pendingImportFile = null;
        importPreviewEl.innerHTML = "";
        setEnrollStatus(error.message, true);
      }
    }

    async function importPeopleArchive() {
      if (!pendingImportFile) {
        setEnrollStatus("Сначала выбери ZIP и дождись предпросмотра.", true);
        return;
      }

      const formData = new FormData();
      formData.append("archive", pendingImportFile);
      setEnrollStatus("Импортирую архив базы...");
      confirmImportBtn.disabled = true;

      try {
        const response = await fetch("/api/people/import", {
          method: "POST",
          body: formData
        });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось импортировать архив.");
        }
        setEnrollStatus(`Импорт завершён. Добавлено файлов: ${result.imported_count}.`);
        importPreviewEl.innerHTML = '<div class="chip">Импорт завершён</div>';
        pendingImportFile = null;
        importPeopleInput.value = "";
        await fetchKnownPeople();
      } catch (error) {
        setEnrollStatus(error.message, true);
      } finally {
        confirmImportBtn.disabled = false;
      }
    }

    async function deletePerson(name) {
      if (!window.confirm(`Удалить человека ${name} целиком?`)) {
        return;
      }
      try {
        const response = await fetch(`/api/people/${encodeURIComponent(name)}`, {
          method: "DELETE"
        });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось удалить человека.");
        }
        setEnrollStatus(`Удалён человек: ${name}`);
        await fetchKnownPeople();
      } catch (error) {
        setEnrollStatus(error.message, true);
      }
    }

    async function deletePersonPhoto(personName, photoName) {
      if (!window.confirm(`Удалить фото ${photoName}?`)) {
        return;
      }
      try {
        const response = await fetch(
          `/api/people/${encodeURIComponent(personName)}/photos/${encodeURIComponent(photoName)}`,
          { method: "DELETE" }
        );
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось удалить фотографию.");
        }
        selectedPersonPhotos.delete(`${personName}::${photoName}`);
        setEnrollStatus(`Удалено фото: ${photoName}`);
        await fetchKnownPeople();
      } catch (error) {
        setEnrollStatus(error.message, true);
      }
    }

    async function deleteSelectedPersonPhotos() {
      const items = Array.from(selectedPersonPhotos);
      if (!items.length) {
        setEnrollStatus("Сначала выбери фото для удаления.", true);
        return;
      }

      if (!window.confirm(`Удалить выбранные фото: ${items.length} шт.?`)) {
        return;
      }

      let deletedCount = 0;
      const errors = [];

      for (const item of items) {
        const [personName, photoName] = item.split("::");
        try {
          const response = await fetch(
            `/api/people/${encodeURIComponent(personName)}/photos/${encodeURIComponent(photoName)}`,
            { method: "DELETE" }
          );
          const result = await response.json();
          if (!response.ok) {
            throw new Error(result.error || `Не удалось удалить ${photoName}`);
          }
          deletedCount += 1;
          selectedPersonPhotos.delete(item);
        } catch (error) {
          errors.push(error.message);
        }
      }

      await fetchKnownPeople();
      if (errors.length) {
        setEnrollStatus(`Удалено фото: ${deletedCount}. Ошибки: ${errors.join("; ")}`, true);
      } else {
        setEnrollStatus(`Удалено фото: ${deletedCount}.`);
      }
    }

    function renderFaces(result) {
      const faces = result.faces || [];
      facesEl.innerHTML = "";
      if (!faces.length) {
        facesEl.innerHTML = '<li class="chip">Лица не обнаружены</li>';
      } else {
        for (const face of faces) {
          const item = document.createElement("li");
          item.className = "chip";
          const confidence = Math.round((face.confidence || 0) * 100);
          item.innerHTML = `<strong>${face.name}</strong><div class="small">Уверенность: ${confidence}%</div>`;
          facesEl.appendChild(item);
        }
      }

      saveInfoEl.textContent = result.saved_frame
        ? `Последний сохранённый кадр: ${result.saved_frame}`
        : "Сохранённых кадров пока нет";
    }

    function getViewportTransform(sourceWidth, sourceHeight, viewportWidth, viewportHeight) {
      const scale = Math.min(viewportWidth / sourceWidth, viewportHeight / sourceHeight);
      const renderedWidth = sourceWidth * scale;
      const renderedHeight = sourceHeight * scale;
      const offsetX = (viewportWidth - renderedWidth) / 2;
      const offsetY = (viewportHeight - renderedHeight) / 2;

      return { scale, renderedWidth, renderedHeight, offsetX, offsetY };
    }

    function resizeOverlay() {
      const viewportWidth = overlay.clientWidth;
      const viewportHeight = overlay.clientHeight;
      const dpr = window.devicePixelRatio || 1;
      const nextWidth = Math.round(viewportWidth * dpr);
      const nextHeight = Math.round(viewportHeight * dpr);

      if (overlay.width !== nextWidth || overlay.height !== nextHeight) {
        overlay.width = nextWidth;
        overlay.height = nextHeight;
      }

      drawCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { viewportWidth, viewportHeight };
    }

    function drawPreviewFrame() {
      const sourceWidth = video.videoWidth;
      const sourceHeight = video.videoHeight;
      const { viewportWidth, viewportHeight } = resizeOverlay();

      if (!sourceWidth || !sourceHeight || !viewportWidth || !viewportHeight) {
        return;
      }

      const { scale, renderedWidth, renderedHeight, offsetX, offsetY } =
        getViewportTransform(sourceWidth, sourceHeight, viewportWidth, viewportHeight);

      drawCtx.clearRect(0, 0, viewportWidth, viewportHeight);
      drawCtx.fillStyle = "#09100c";
      drawCtx.fillRect(0, 0, viewportWidth, viewportHeight);

      drawCtx.save();
      if (isMirrored) {
        drawCtx.translate(offsetX + renderedWidth, offsetY);
        drawCtx.scale(-scale, scale);
        drawCtx.drawImage(video, 0, 0, sourceWidth, sourceHeight);
      } else {
        drawCtx.translate(offsetX, offsetY);
        drawCtx.scale(scale, scale);
        drawCtx.drawImage(video, 0, 0, sourceWidth, sourceHeight);
      }
      drawCtx.restore();

      if (quietMode) {
        return;
      }

      drawCtx.lineWidth = 1.25;
      drawCtx.font = "17px monospace";

      for (const face of trackedFaces) {
        const confidence = Math.max(0, Math.min(1, face.confidence || 0));
        const opacity = Math.max(0.18, 1 - ((face.misses || 0) * 0.34));
        const hue = Math.round(confidence * 120);
        const strokeColor = `hsla(${hue}, 85%, 62%, ${opacity})`;
        const plateColor = `hsla(${hue}, 65%, 16%, ${Math.max(0.22, opacity * 0.88)})`;
        const pointColor = `hsla(${hue}, 90%, 78%, ${opacity})`;
        const box = face.box;
        const sourceLeft = box.left;
        const sourceTop = box.top;
        const sourceBoxWidth = box.right - box.left;
        const sourceBoxHeight = box.bottom - box.top;

        const left = offsetX + sourceLeft * scale;
        const top = offsetY + sourceTop * scale;
        const width = sourceBoxWidth * scale;
        const height = sourceBoxHeight * scale;
        const labelText = `${face.name} ${Math.round(confidence * 100)}%`;
        const labelWidth = Math.max(110, drawCtx.measureText(labelText).width + 18);
        const labelHeight = 24;
        const labelTop = top + height - labelHeight;

        drawCtx.strokeStyle = strokeColor;
        drawCtx.strokeRect(left, top, width, height);
        drawCtx.fillStyle = plateColor;
        drawCtx.fillRect(left, labelTop, Math.min(width, labelWidth), labelHeight);
        drawCtx.fillStyle = `rgba(238, 247, 240, ${opacity})`;
        drawCtx.fillText(labelText, left + 8, labelTop + 17);

        if (!showPoints) {
          continue;
        }

        for (const point of face.points || []) {
          const px = offsetX + point.x * scale;
          const py = offsetY + point.y * scale;
          drawCtx.beginPath();
          drawCtx.arc(px, py, 2.5, 0, Math.PI * 2);
          drawCtx.fillStyle = pointColor;
          drawCtx.fill();
        }
      }
    }

    function renderPreview(now) {
      if (stream && video.readyState >= 2) {
        drawPreviewFrame();
        updatePreviewMetrics(now || performance.now());
      }
      renderLoopId = window.requestAnimationFrame(renderPreview);
    }

    function faceCenter(face) {
      return {
        x: (face.box.left + face.box.right) / 2,
        y: (face.box.top + face.box.bottom) / 2
      };
    }

    function pointDistance(a, b) {
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      return Math.hypot(dx, dy);
    }

    function mixValue(previousValue, nextValue, alpha) {
      return previousValue + (nextValue - previousValue) * alpha;
    }

    function smoothFace(previousFace, nextFace, alpha) {
      const previousPoints = previousFace.points || [];
      const nextPoints = nextFace.points || [];
      const points = nextPoints.map((point, index) => {
        const previousPoint = previousPoints[index] || point;
        return {
          x: mixValue(previousPoint.x, point.x, alpha),
          y: mixValue(previousPoint.y, point.y, alpha)
        };
      });

      return {
        ...nextFace,
        box: {
          top: mixValue(previousFace.box.top, nextFace.box.top, alpha),
          right: mixValue(previousFace.box.right, nextFace.box.right, alpha),
          bottom: mixValue(previousFace.box.bottom, nextFace.box.bottom, alpha),
          left: mixValue(previousFace.box.left, nextFace.box.left, alpha)
        },
        points
      };
    }

    function updateTracks(faces) {
      if (!faces.length) {
        trackedFaces = trackedFaces
          .map((track) => ({ ...track, misses: (track.misses || 0) + 1 }))
          .filter((track) => track.misses < 3);
        return trackedFaces;
      }

      const usedTracks = new Set();
      const alpha = 0.32;
      const maxDistance = 170;
      const nextTracks = [];

      for (const face of faces) {
        const center = faceCenter(face);
        let bestTrackIndex = -1;
        let bestDistance = Number.POSITIVE_INFINITY;

        trackedFaces.forEach((track, index) => {
          if (usedTracks.has(index)) {
            return;
          }
          const distance = pointDistance(center, faceCenter(track));
          if (distance < bestDistance) {
            bestDistance = distance;
            bestTrackIndex = index;
          }
        });

        if (bestTrackIndex !== -1 && bestDistance <= maxDistance) {
          usedTracks.add(bestTrackIndex);
          nextTracks.push({
            ...smoothFace(trackedFaces[bestTrackIndex], face, alpha),
            id: trackedFaces[bestTrackIndex].id,
            misses: 0
          });
        } else {
          nextTracks.push({
            ...face,
            id: trackCounter++,
            misses: 0
          });
        }
      }

      trackedFaces.forEach((track, index) => {
        if (!usedTracks.has(index)) {
          const misses = (track.misses || 0) + 1;
          if (misses < 3) {
            nextTracks.push({ ...track, misses });
          }
        }
      });

      trackedFaces = nextTracks;
      return trackedFaces;
    }

    function renderLog(entries) {
      logEntriesEl.innerHTML = "";
      if (!entries.length) {
        logEntriesEl.innerHTML = '<li class="chip">Журнал пока пуст</li>';
        return;
      }

      for (const entry of entries) {
        const item = document.createElement("li");
        item.className = "chip";
        const names = entry.faces.map((face) => face.name).join(", ") || "лица";
        const details = entry.saved_frame ? `<div class="small">Файл: ${entry.saved_frame}</div>` : "";
        item.innerHTML = `<strong>${entry.timestamp}</strong><div>${entry.event_type}: ${names}</div>${details}`;
        logEntriesEl.appendChild(item);
      }
    }

    async function fetchLog() {
      try {
        const response = await fetch("/api/logs");
        const result = await response.json();
        renderLog(result.entries || []);
      } catch (error) {
        setStatus(`Ошибка чтения журнала: ${error.message}`, true);
      }
    }

    async function saveSettings() {
      try {
        await fetch("/api/settings", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            show_points: showPoints,
            mirrored: isMirrored,
            threshold: recognitionThreshold,
            save_mode_policy: saveMode,
            gallery_limit: galleryLimit,
            gallery_sort: gallerySortMode,
            quiet_mode: quietMode,
            compact_mode: compactMode,
            theme_mode: themeMode,
            profile: activeProfile,
            camera_id: selectedCameraId,
            quality_mode: qualityMode
          })
        });
      } catch (error) {
        console.error("Не удалось сохранить настройки", error);
      }
    }

    async function loadSettings() {
      try {
        const response = await fetch("/api/settings");
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось загрузить настройки.");
        }

        showPoints = Boolean(result.show_points);
        isMirrored = Boolean(result.mirrored);
        quietMode = Boolean(result.quiet_mode);
        compactMode = Boolean(result.compact_mode);
        themeMode = result.theme_mode || "dark";
        recognitionThreshold = Number(result.threshold || 0.48);
        saveMode = result.save_mode_policy || "known_only";
        galleryLimit = Number(result.gallery_limit || 120);
        gallerySortMode = result.gallery_sort || "newest";
        activeProfile = result.profile || "home";
        selectedCameraId = result.camera_id || "";
        qualityMode = result.quality_mode || "balanced";
      } catch (error) {
        console.error(error);
      }
      syncControlsFromState();
      refreshCameraList();
    }

    async function resetAllSettings() {
      if (!window.confirm("Сбросить все настройки приложения?")) {
        return;
      }

      try {
        const response = await fetch("/api/settings/reset", { method: "POST" });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось сбросить настройки.");
        }

        showPoints = Boolean(result.show_points);
        isMirrored = Boolean(result.mirrored);
        quietMode = Boolean(result.quiet_mode);
        compactMode = Boolean(result.compact_mode);
        themeMode = result.theme_mode || "dark";
        recognitionThreshold = Number(result.threshold || 0.48);
        saveMode = result.save_mode_policy || "known_only";
        galleryLimit = Number(result.gallery_limit || 120);
        gallerySortMode = result.gallery_sort || "newest";
        activeProfile = result.profile || "home";
        selectedCameraId = result.camera_id || "";
        selectedCameraLabel = "";
        qualityMode = result.quality_mode || "balanced";
        pendingImportFile = null;
        importPeopleInput.value = "";
        importPreviewEl.innerHTML = "";

        if (stream) {
          stopCamera();
        }

        syncControlsFromState();
        await refreshCameraList();
        setStatus("Настройки сброшены");
      } catch (error) {
        setStatus(error.message, true);
      }
    }

    async function clearLogs() {
      if (!window.confirm("Очистить журнал событий?")) {
        return;
      }
      try {
        const response = await fetch("/api/logs", { method: "DELETE" });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось очистить журнал.");
        }
        renderLog([]);
        setStatus(`Журнал очищен: ${result.deleted_count}`);
      } catch (error) {
        setStatus(error.message, true);
      }
    }

    async function clearDetectionsAndLogs() {
      if (!window.confirm("Очистить detections и журнал вместе?")) {
        return;
      }
      try {
        const response = await fetch("/api/maintenance/clear-all", { method: "POST" });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось очистить данные.");
        }
        renderLog([]);
        renderGallery([]);
        saveInfoEl.textContent = "Сохранённых кадров пока нет";
        galleryStatusEl.className = "subtitle";
        galleryStatusEl.textContent = `Очищено кадров: ${result.deleted_detections} · очищено записей журнала: ${result.deleted_logs}`;
        setStatus("detections и журнал очищены");
      } catch (error) {
        setStatus(error.message, true);
      }
    }

    async function sendFrame(url) {
      const startedAt = performance.now();
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image: framePayload(),
          threshold: recognitionThreshold,
          save_mode_policy: saveMode,
          gallery_limit: galleryLimit
        })
      });

      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.error || "Ошибка обработки кадра");
      }
      lastLatencyMs = performance.now() - startedAt;
      updateCameraInfo();
      return result;
    }

    async function restartCameraIfActive() {
      if (!stream) {
        return;
      }
      await startCamera(true);
    }

    async function checkCamera() {
      try {
        const quality = QUALITY_PRESETS[qualityMode] || QUALITY_PRESETS.balanced;
        const videoConstraints = selectedCameraId
          ? { deviceId: { exact: selectedCameraId }, width: { ideal: quality.width }, height: { ideal: quality.height } }
          : { facingMode: "user", width: { ideal: quality.width }, height: { ideal: quality.height } };
        const probeStream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false
        });
        const [track] = probeStream.getVideoTracks();
        if (track) {
          selectedCameraLabel = track.label || selectedCameraLabel;
          const settings = track.getSettings ? track.getSettings() : {};
          if (settings.deviceId) {
            selectedCameraId = settings.deviceId;
          }
        }
        probeStream.getTracks().forEach((track) => track.stop());
        await refreshCameraList();
        await saveSettings();
        setStatus(selectedCameraLabel ? `Проверка успешна: ${selectedCameraLabel}` : "Проверка камеры успешна");
      } catch (error) {
        setStatus(`Проверка камеры не удалась: ${error.message}`, true);
      }
    }

    async function processFrame() {
      if (!stream || busy || video.readyState < 2) {
        return;
      }

      busy = true;
      try {
        const result = await sendFrame("/api/recognize");
        updateTracks(result.faces || []);
        setStatus(`Лиц в кадре: ${result.face_count}`);
        renderFaces(result);
        if (result.logged_event) {
          fetchLog();
        }
      } catch (error) {
        setStatus(error.message, true);
      } finally {
        busy = false;
      }
    }

    async function makeSnapshot() {
      if (!stream || busy || video.readyState < 2) {
        return;
      }

      busy = true;
      try {
        const result = await sendFrame("/api/snapshot");
        updateTracks(result.faces || []);
        setStatus("Снимок сохранён");
        renderFaces(result);
        fetchLog();
      } catch (error) {
        setStatus(error.message, true);
      } finally {
        busy = false;
      }
    }

    async function startCamera(restart = false) {
      try {
        if (timer) {
          clearInterval(timer);
          timer = null;
        }
        if (stream) {
          for (const track of stream.getTracks()) {
            track.stop();
          }
          stream = null;
        }

        const quality = QUALITY_PRESETS[qualityMode] || QUALITY_PRESETS.balanced;
        const videoConstraints = selectedCameraId
          ? { deviceId: { exact: selectedCameraId }, width: { ideal: quality.width }, height: { ideal: quality.height } }
          : { facingMode: "user", width: { ideal: quality.width }, height: { ideal: quality.height } };

        stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false
        });
        video.srcObject = stream;
        await video.play();
        const [track] = stream.getVideoTracks();
        if (track) {
          const settings = track.getSettings ? track.getSettings() : {};
          const currentDeviceId = settings.deviceId || "";
          if (currentDeviceId) {
            selectedCameraId = currentDeviceId;
          }
          selectedCameraLabel = track.label || selectedCameraLabel;
          saveSettings();
        }
        refreshCameraList();
        if (video.videoWidth && video.videoHeight) {
          const ratio = `${video.videoWidth} / ${video.videoHeight}`;
          video.parentElement.style.aspectRatio = ratio;
        }
        if (!renderLoopId) {
          renderLoopId = window.requestAnimationFrame(renderPreview);
        }
        previewFps = 0;
        lastLatencyMs = 0;
        renderFrameCount = 0;
        renderFpsStartedAt = 0;
        timer = setInterval(processFrame, quality.interval);
        startBtn.disabled = true;
        stopBtn.disabled = false;
        snapshotBtn.disabled = false;
        updateCameraInfo();
        setStatus(
          selectedCameraLabel
            ? `${restart ? "Камера переключена" : "Камера запущена"}: ${selectedCameraLabel}`
            : (restart ? "Камера переключена" : "Камера запущена")
        );
      } catch (error) {
        setStatus(`Ошибка камеры: ${error.message}`, true);
      }
    }

    function stopCamera() {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (stream) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        stream = null;
      }
      if (renderLoopId) {
        window.cancelAnimationFrame(renderLoopId);
        renderLoopId = null;
      }
      trackedFaces = [];
      previewFps = 0;
      lastLatencyMs = 0;
      renderFrameCount = 0;
      renderFpsStartedAt = 0;
      drawCtx.clearRect(0, 0, overlay.width, overlay.height);
      startBtn.disabled = false;
      stopBtn.disabled = true;
      snapshotBtn.disabled = true;
      updateCameraInfo();
      setStatus("Камера остановлена");
    }

    async function enrollPerson(event) {
      event.preventDefault();
      const name = personNameInput.value.trim();
      const files = personPhotosInput.files;

      if (!name || !files.length) {
        setEnrollStatus("Введите имя и выберите хотя бы одно фото.", true);
        return;
      }

      const formData = new FormData();
      formData.append("name", name);
      for (const file of files) {
        formData.append("photos", file);
      }

      enrollBtn.disabled = true;
      setEnrollStatus("Загружаю фотографии и обновляю базу...");

      try {
        const response = await fetch("/api/enroll", {
          method: "POST",
          body: formData
        });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Не удалось добавить человека.");
        }

        const skipped = result.skipped && result.skipped.length
          ? ` Пропущено: ${result.skipped.join("; ")}`
          : "";
        setEnrollStatus(`Добавлено фото: ${result.saved_count}.${skipped}`);
        personPhotosInput.value = "";
        await fetchKnownPeople();
      } catch (error) {
        setEnrollStatus(error.message, true);
      } finally {
        enrollBtn.disabled = false;
      }
    }

    tabButtons.forEach((button) => {
      button.addEventListener("click", () => {
        switchTab(button.dataset.tab);
      });
    });
    showPointsToggle.addEventListener("change", () => {
      showPoints = showPointsToggle.checked;
      saveSettings();
    });
    mirrorToggle.addEventListener("change", () => {
      isMirrored = mirrorToggle.checked;
      saveSettings();
    });
    quietModeToggle.addEventListener("change", () => {
      quietMode = quietModeToggle.checked;
      saveSettings();
    });
    themeModeToggle.addEventListener("change", () => {
      themeMode = themeModeToggle.checked ? "light" : "dark";
      applyThemeMode();
      saveSettings();
    });
    compactModeToggle.addEventListener("change", () => {
      compactMode = compactModeToggle.checked;
      applyCompactMode();
      saveSettings();
    });
    cameraSelect.addEventListener("change", () => {
      selectedCameraId = cameraSelect.value;
      const selectedOption = cameraSelect.options[cameraSelect.selectedIndex];
      selectedCameraLabel = selectedCameraId && selectedOption ? selectedOption.textContent : "";
      updateCameraInfo();
      saveSettings();
      restartCameraIfActive();
    });
    sensitivityRange.addEventListener("input", () => {
      recognitionThreshold = Number(sensitivityRange.value) / 100;
      updateSensitivityLabel();
      saveSettings();
    });
    startBtn.addEventListener("click", startCamera);
    stopBtn.addEventListener("click", stopCamera);
    snapshotBtn.addEventListener("click", makeSnapshot);
    refreshLogBtn.addEventListener("click", fetchLog);
    refreshGalleryBtn.addEventListener("click", fetchGallery);
    clearGalleryBtn.addEventListener("click", clearGallery);
    gallerySortEl.addEventListener("change", () => {
      gallerySortMode = gallerySortEl.value;
      saveSettings();
      fetchGallery();
    });
    galleryPrevBtn.addEventListener("click", () => {
      if (galleryPage > 1) {
        galleryPage -= 1;
        fetchGallery();
      }
    });
    galleryNextBtn.addEventListener("click", () => {
      galleryPage += 1;
      fetchGallery();
    });
    saveModeSelect.addEventListener("change", () => {
      saveMode = saveModeSelect.value;
      saveSettings();
    });
    galleryLimitInput.addEventListener("change", () => {
      const nextValue = Number(galleryLimitInput.value);
      if (Number.isFinite(nextValue)) {
        galleryLimit = Math.max(10, Math.min(500, nextValue));
        galleryLimitInput.value = String(galleryLimit);
        saveSettings();
        fetchGallery();
      }
    });
    enrollForm.addEventListener("submit", enrollPerson);
    backupPeopleBtn.addEventListener("click", createPeopleBackup);
    refreshCamerasBtn.addEventListener("click", refreshCameraList);
    checkCameraBtn.addEventListener("click", checkCamera);
    exportPeopleBtn.addEventListener("click", () => {
      window.open("/api/people/export", "_blank", "noopener,noreferrer");
    });
    importPeopleBtn.addEventListener("click", () => {
      importPeopleInput.click();
    });
    importPeopleInput.addEventListener("change", async () => {
      const file = importPeopleInput.files && importPeopleInput.files[0];
      if (!file) {
        return;
      }
      previewPeopleArchive(file);
    });
    confirmImportBtn.addEventListener("click", importPeopleArchive);
    clearLogsBtn.addEventListener("click", clearLogs);
    clearAllBtn.addEventListener("click", clearDetectionsAndLogs);
    resetSettingsBtn.addEventListener("click", resetAllSettings);
    deleteSelectedPhotosBtn.addEventListener("click", deleteSelectedPersonPhotos);
    profileButtons.forEach((button) => {
      button.addEventListener("click", () => {
        applyProfile(button.dataset.profile);
      });
    });
    qualityButtons.forEach((button) => {
      button.addEventListener("click", () => {
        qualityMode = button.dataset.quality;
        syncControlsFromState();
        saveSettings();
        restartCameraIfActive();
      });
    });
    peopleSearchInput.addEventListener("input", () => {
      peopleSearchQuery = peopleSearchInput.value.trim().toLowerCase();
      fetchKnownPeople();
    });
    galleryGridEl.addEventListener("click", (event) => {
      const button = event.target.closest("[data-delete-gallery]");
      if (!button) {
        return;
      }
      deleteGalleryItem(button.dataset.deleteGallery);
    });
    knownPeopleEl.addEventListener("click", (event) => {
      const deletePersonButton = event.target.closest("[data-delete-person]");
      if (deletePersonButton) {
        deletePerson(deletePersonButton.dataset.deletePerson);
        return;
      }

      const deletePhotoButton = event.target.closest("[data-delete-person-photo]");
      if (deletePhotoButton) {
        const [personName, photoName] = deletePhotoButton.dataset.deletePersonPhoto.split("::");
        if (personName && photoName) {
          deletePersonPhoto(personName, photoName);
        }
        return;
      }

      const checkbox = event.target.closest("[data-select-person-photo]");
      if (!checkbox) {
        return;
      }

      const key = checkbox.dataset.selectPersonPhoto;
      if (checkbox.checked) {
        selectedPersonPhotos.add(key);
      } else {
        selectedPersonPhotos.delete(key);
      }
    });
    loadSettings().finally(async () => {
      fetchLog();
      fetchKnownPeople();
      fetchGallery();
      if (selectedCameraId) {
        await startCamera();
      }
    });
  </script>
</body>
</html>
"""


def image_files_in_folder(folder: Path):
    for path in folder.iterdir():
        if path.suffix.lower() in ALLOWED_EXTENSIONS and path.is_file():
            yield path


def now_text():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_runtime_dirs():
    DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    KNOWN_PEOPLE_DIR.mkdir(parents=True, exist_ok=True)


def read_settings():
    ensure_runtime_dirs()
    if not SETTINGS_PATH.exists():
        return DEFAULT_SETTINGS.copy()

    try:
        with SETTINGS_PATH.open("r", encoding="utf-8") as settings_file:
            loaded = json.load(settings_file)
    except (OSError, json.JSONDecodeError):
        return DEFAULT_SETTINGS.copy()

    settings = DEFAULT_SETTINGS.copy()
    if isinstance(loaded, dict):
        settings.update(loaded)

    settings["show_points"] = bool(settings.get("show_points", True))
    settings["mirrored"] = bool(settings.get("mirrored", True))
    settings["quiet_mode"] = bool(settings.get("quiet_mode", False))
    settings["compact_mode"] = bool(settings.get("compact_mode", False))
    settings["threshold"] = clamp_threshold(settings.get("threshold"))
    save_mode_policy = settings.get("save_mode_policy")
    settings["save_mode_policy"] = save_mode_policy if save_mode_policy in {"known_only", "all"} else "known_only"
    settings["gallery_limit"] = clamp_gallery_limit(settings.get("gallery_limit"))
    gallery_sort = settings.get("gallery_sort")
    settings["gallery_sort"] = gallery_sort if gallery_sort in {"newest", "oldest", "name_asc", "name_desc"} else "newest"
    profile = settings.get("profile")
    settings["profile"] = profile if profile in {"home", "street", "night"} else "home"
    settings["camera_id"] = str(settings.get("camera_id", "") or "")
    quality_mode = settings.get("quality_mode")
    settings["quality_mode"] = quality_mode if quality_mode in {"fast", "balanced", "precise"} else "balanced"
    theme_mode = settings.get("theme_mode")
    settings["theme_mode"] = theme_mode if theme_mode in {"dark", "light"} else "dark"
    return settings


def write_settings(overrides=None):
    settings = read_settings()
    if isinstance(overrides, dict):
        settings.update(overrides)

    settings["threshold"] = clamp_threshold(settings.get("threshold"))
    settings["gallery_limit"] = clamp_gallery_limit(settings.get("gallery_limit"))
    settings["show_points"] = bool(settings.get("show_points", True))
    settings["mirrored"] = bool(settings.get("mirrored", True))
    settings["quiet_mode"] = bool(settings.get("quiet_mode", False))
    settings["compact_mode"] = bool(settings.get("compact_mode", False))

    save_mode_policy = settings.get("save_mode_policy")
    settings["save_mode_policy"] = save_mode_policy if save_mode_policy in {"known_only", "all"} else "known_only"

    gallery_sort = settings.get("gallery_sort")
    settings["gallery_sort"] = gallery_sort if gallery_sort in {"newest", "oldest", "name_asc", "name_desc"} else "newest"
    profile = settings.get("profile")
    settings["profile"] = profile if profile in {"home", "street", "night"} else "home"
    settings["camera_id"] = str(settings.get("camera_id", "") or "")
    quality_mode = settings.get("quality_mode")
    settings["quality_mode"] = quality_mode if quality_mode in {"fast", "balanced", "precise"} else "balanced"
    theme_mode = settings.get("theme_mode")
    settings["theme_mode"] = theme_mode if theme_mode in {"dark", "light"} else "dark"

    with SETTINGS_PATH.open("w", encoding="utf-8") as settings_file:
        json.dump(settings, settings_file, ensure_ascii=False, indent=2)
    return settings


def safe_person_name(name: str):
    cleaned = re.sub(r"[^0-9A-Za-zА-Яа-яЁё _-]+", "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def normalize_zip_text(value: str):
    try:
        repaired = value.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        repaired = value
    return repaired


def load_known_faces(known_people_dir: Path):
    encodings = []
    labels = []

    if not known_people_dir.exists():
        return None

    for person_dir in sorted(known_people_dir.iterdir()):
        if not person_dir.is_dir():
            continue

        for image_path in image_files_in_folder(person_dir):
            image = face_recognition.load_image_file(str(image_path))
            face_locations = face_recognition.face_locations(image)

            if len(face_locations) != 1:
                continue

            encoding = face_recognition.face_encodings(
                image, known_face_locations=face_locations
            )[0]
            encodings.append(encoding)
            labels.append(person_dir.name)

    if not encodings:
        return None

    n_neighbors = max(1, int(round(math.sqrt(len(encodings)))))
    classifier = neighbors.KNeighborsClassifier(
        n_neighbors=n_neighbors,
        algorithm="ball_tree",
        weights="distance",
    )
    classifier.fit(encodings, labels)
    return classifier


def reload_recognizer():
    global _recognizer
    _recognizer = load_known_faces(KNOWN_PEOPLE_DIR)
    return _recognizer is not None


def list_known_people():
    ensure_runtime_dirs()
    people = []
    for person_dir in sorted(KNOWN_PEOPLE_DIR.iterdir()):
        if not person_dir.is_dir():
            continue
        photos = []
        for image_path in sorted(
            image_files_in_folder(person_dir),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        ):
            photos.append(
                {
                    "name": image_path.name,
                    "url": f"/api/people/{person_dir.name}/photos/{image_path.name}",
                }
            )
        people.append(
            {
                "name": person_dir.name,
                "image_count": len(photos),
                "photos": photos,
            }
        )
    return people


def list_gallery_items():
    ensure_runtime_dirs()
    items = []
    for image_path in sorted(DETECTIONS_DIR.glob("*.jpg"), key=lambda path: path.stat().st_mtime, reverse=True):
        stat = image_path.stat()
        items.append(
            {
                "name": image_path.name,
                "url": f"/api/gallery/file/{image_path.name}",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                "size_kb": int(round(stat.st_size / 1024)),
                "timestamp": stat.st_mtime,
            }
        )
    return items


def clamp_gallery_limit(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 120
    return max(10, min(500, parsed))


def decode_data_url(data_url: str):
    if "," not in data_url:
        raise ValueError("Некорректный формат изображения.")

    _, encoded = data_url.split(",", 1)
    image_bytes = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.array(image)


def clamp_threshold(threshold):
    try:
        value = float(threshold)
    except (TypeError, ValueError):
        return DISTANCE_THRESHOLD
    return max(0.30, min(0.70, value))


def confidence_from_distance(distance: float, threshold: float):
    confidence = max(0.0, min(1.0, 1.0 - (distance / threshold)))
    return confidence


def center_of_points(points):
    if not points:
        return None
    x = sum(point[0] for point in points) / len(points)
    y = sum(point[1] for point in points) / len(points)
    return {"x": round(float(x), 1), "y": round(float(y), 1)}


def recognize_faces(image, threshold: float):
    global _recognizer

    face_locations = face_recognition.face_locations(image)
    if not face_locations:
        return []

    face_encodings = face_recognition.face_encodings(image, face_locations)
    landmark_sets = face_recognition.face_landmarks(image, face_locations)
    faces = []

    for face_encoding, (top, right, bottom, left), landmarks in zip(
        face_encodings, face_locations, landmark_sets
    ):
        name = "unknown"
        confidence = 0.0
        points = []

        if _recognizer is not None:
            distances, _ = _recognizer.kneighbors([face_encoding], n_neighbors=1)
            distance = float(distances[0][0])
            if distance <= threshold:
                name = _recognizer.predict([face_encoding])[0]
                confidence = confidence_from_distance(distance, threshold)

        for feature_name in ("left_eye", "right_eye", "nose_tip"):
            center = center_of_points(landmarks.get(feature_name, []))
            if center is not None:
                center["feature"] = feature_name
                points.append(center)

        faces.append(
            {
                "name": name,
                "confidence": confidence,
                "box": {
                    "top": int(top),
                    "right": int(right),
                    "bottom": int(bottom),
                    "left": int(left),
                },
                "points": points,
            }
        )

    return faces


def save_frame(image, prefix: str):
    ensure_runtime_dirs()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = DETECTIONS_DIR / f"{prefix}_{timestamp}.jpg"
    Image.fromarray(image).save(filename, format="JPEG", quality=90)
    return str(filename.relative_to(BASE_DIR))


def trim_gallery(limit: int):
    image_paths = sorted(
        [path for path in DETECTIONS_DIR.iterdir() if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for extra_path in image_paths[limit:]:
        extra_path.unlink()


def save_detection_frame(image, gallery_limit: int):
    global _last_saved_at

    now = time.time()
    if now - _last_saved_at < SAVE_COOLDOWN_SECONDS:
        return None

    saved_path = save_frame(image, "detection")
    _last_saved_at = now
    trim_gallery(gallery_limit)
    return saved_path


def append_log(event_type: str, faces, saved_frame=None):
    ensure_runtime_dirs()
    event = {
        "timestamp": now_text(),
        "event_type": event_type,
        "faces": [
            {
                "name": face["name"],
                "confidence": round(float(face.get("confidence", 0.0)), 3),
            }
            for face in faces
        ],
        "saved_frame": saved_frame,
    }
    with EVENT_LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


def read_logs(limit=MAX_LOG_ENTRIES):
    if not EVENT_LOG_PATH.exists():
        return []

    with EVENT_LOG_PATH.open("r", encoding="utf-8") as log_file:
        lines = [line.strip() for line in log_file if line.strip()]

    entries = [json.loads(line) for line in lines[-limit:]]
    entries.reverse()
    return entries


def clear_logs_file():
    if not EVENT_LOG_PATH.exists():
        return 0

    with EVENT_LOG_PATH.open("r", encoding="utf-8") as log_file:
        deleted_count = sum(1 for line in log_file if line.strip())

    EVENT_LOG_PATH.write_text("", encoding="utf-8")
    return deleted_count


def process_image_payload(image_data: str, save_mode: str, threshold=None, save_mode_policy="known_only", gallery_limit=120):
    image = decode_data_url(image_data)
    faces = recognize_faces(image, clamp_threshold(threshold))
    saved_frame = None
    logged_event = False
    normalized_save_policy = save_mode_policy if save_mode_policy in {"known_only", "all"} else "known_only"
    normalized_gallery_limit = clamp_gallery_limit(gallery_limit)

    if save_mode == "manual":
        saved_frame = save_frame(image, "snapshot")
        append_log("manual_snapshot", faces, saved_frame=saved_frame)
        logged_event = True
    elif faces:
        should_save = normalized_save_policy == "all" or any(face["name"] != "unknown" for face in faces)
        if should_save:
            saved_frame = save_detection_frame(image, normalized_gallery_limit)
        if saved_frame is not None:
            append_log("face_detected", faces, saved_frame=saved_frame)
            logged_event = True

    return {
        "face_count": len(faces),
        "faces": faces,
        "saved_frame": saved_frame,
        "logged_event": logged_event,
        "save_mode_policy": normalized_save_policy,
        "gallery_limit": normalized_gallery_limit,
    }


@app.get("/")
def index():
    return HTML_PAGE


@app.get("/api/health")
def health():
    settings = read_settings()
    return jsonify(
        {
            "status": "ok",
            "known_people_dir": str(KNOWN_PEOPLE_DIR),
            "detections_dir": str(DETECTIONS_DIR),
            "event_log": str(EVENT_LOG_PATH),
            "known_people": list_known_people(),
            "recognition_enabled": _recognizer is not None,
            "save_mode_policy": settings["save_mode_policy"],
            "gallery_limit": settings["gallery_limit"],
            "show_points": settings["show_points"],
            "mirrored": settings["mirrored"],
            "threshold": settings["threshold"],
            "gallery_sort": settings["gallery_sort"],
            "quiet_mode": settings["quiet_mode"],
            "compact_mode": settings["compact_mode"],
            "profile": settings["profile"],
            "camera_id": settings["camera_id"],
            "quality_mode": settings["quality_mode"],
            "theme_mode": settings["theme_mode"],
        }
    )


@app.get("/api/settings")
def api_settings_get():
    return jsonify(read_settings())


@app.put("/api/settings")
def api_settings_put():
    payload = request.get_json(silent=True) or {}
    settings = write_settings(payload)
    return jsonify(settings)


@app.post("/api/settings/reset")
def api_settings_reset():
    settings = write_settings(DEFAULT_SETTINGS.copy())
    return jsonify(settings)


@app.get("/api/people")
def people():
    return jsonify({"people": list_known_people()})


@app.get("/api/people/<path:person_name>/photos/<path:filename>")
def person_photo(person_name, filename):
    person_dir = KNOWN_PEOPLE_DIR / Path(person_name).name
    return send_from_directory(person_dir, Path(filename).name)


@app.get("/api/people/<path:person_name>/archive")
def person_archive(person_name):
    person_dir = KNOWN_PEOPLE_DIR / Path(person_name).name
    if not person_dir.exists() or not person_dir.is_dir():
        return jsonify({"error": "Человек не найден."}), 404

    photo_paths = list(image_files_in_folder(person_dir))
    if not photo_paths:
        return jsonify({"error": "У человека нет фотографий."}), 404

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
    tmp_file.close()

    with zipfile.ZipFile(tmp_file.name, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for photo_path in photo_paths:
            zip_file.write(photo_path, arcname=photo_path.name)

    return send_file(
        tmp_file.name,
        as_attachment=True,
        download_name=f"{person_dir.name}.zip",
        mimetype="application/zip",
    )


def inspect_people_archive_bytes(archive_bytes: bytes):
    people = {}

    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zip_file:
            for member in zip_file.infolist():
                if member.is_dir():
                    continue

                member_path = Path(member.filename)
                if len(member_path.parts) < 2:
                    continue

                parts = list(member_path.parts)
                if parts and parts[0].lower() == "known_people":
                    parts = parts[1:]
                if len(parts) < 2:
                    continue

                person_name = safe_person_name(normalize_zip_text(parts[0]))
                filename = normalize_zip_text(Path(member_path.name).name)
                extension = Path(filename).suffix.lower()
                if not person_name or extension not in ALLOWED_EXTENSIONS:
                    continue

                bucket = people.setdefault(person_name, {"name": person_name, "count": 0, "samples": []})
                bucket["count"] += 1
                if len(bucket["samples"]) < 3:
                    bucket["samples"].append(filename)
    except zipfile.BadZipFile as error:
        raise ValueError("Архив повреждён или имеет неверный формат.") from error

    people_list = sorted(people.values(), key=lambda item: item["name"].lower())
    total_files = sum(item["count"] for item in people_list)
    return {"people": people_list, "total_files": total_files}


@app.get("/api/people/export")
def people_export():
    people = list_known_people()
    if not people:
        return jsonify({"error": "База лиц пока пустая."}), 404

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
    tmp_file.close()

    with zipfile.ZipFile(tmp_file.name, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for person in people:
            person_dir = KNOWN_PEOPLE_DIR / person["name"]
            for photo_path in image_files_in_folder(person_dir):
                zip_file.write(photo_path, arcname=f"{person_dir.name}/{photo_path.name}")

    return send_file(
        tmp_file.name,
        as_attachment=True,
        download_name="known_people_export.zip",
        mimetype="application/zip",
    )


@app.post("/api/people/backup")
def people_backup():
    people = list_known_people()
    if not people:
        return jsonify({"error": "База лиц пока пустая."}), 404

    ensure_runtime_dirs()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUPS_DIR / f"known_people_backup_{timestamp}.zip"

    with zipfile.ZipFile(backup_path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for person in people:
            person_dir = KNOWN_PEOPLE_DIR / person["name"]
            for photo_path in image_files_in_folder(person_dir):
                zip_file.write(photo_path, arcname=f"{person_dir.name}/{photo_path.name}")

    return jsonify({"backup_path": str(backup_path.relative_to(BASE_DIR))})


@app.post("/api/people/import/preview")
def people_import_preview():
    archive = request.files.get("archive")
    if archive is None:
        return jsonify({"error": "Не передан архив базы."}), 400

    archive_bytes = archive.read()
    preview = inspect_people_archive_bytes(archive_bytes)
    if preview["total_files"] == 0:
        return jsonify({"error": "В архиве не найдено подходящих фотографий."}), 400
    return jsonify(preview)


@app.post("/api/people/import")
def people_import():
    ensure_runtime_dirs()
    archive = request.files.get("archive")
    if archive is None:
        return jsonify({"error": "Не передан архив базы."}), 400

    archive_name = Path(archive.filename or "").name
    if Path(archive_name).suffix.lower() != ".zip":
        return jsonify({"error": "Нужен ZIP-архив."}), 400

    try:
        archive_bytes = archive.read()
        preview = inspect_people_archive_bytes(archive_bytes)
        if preview["total_files"] == 0:
            return jsonify({"error": "В архиве не найдено подходящих фотографий."}), 400
        imported_count = 0

        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zip_file:
            for member in zip_file.infolist():
                if member.is_dir():
                    continue

                member_path = Path(member.filename)
                if len(member_path.parts) < 2:
                    continue

                parts = list(member_path.parts)
                if parts and parts[0].lower() == "known_people":
                    parts = parts[1:]
                if len(parts) < 2:
                    continue

                person_name = safe_person_name(normalize_zip_text(parts[0]))
                filename = normalize_zip_text(Path(member_path.name).name)
                extension = Path(filename).suffix.lower()
                if not person_name or extension not in ALLOWED_EXTENSIONS:
                    continue

                person_dir = KNOWN_PEOPLE_DIR / person_name
                person_dir.mkdir(parents=True, exist_ok=True)

                target_path = person_dir / filename
                if target_path.exists():
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    target_path = person_dir / f"{target_path.stem}_{timestamp}{target_path.suffix}"
                with zip_file.open(member) as source_file, target_path.open("wb") as target_file:
                    target_file.write(source_file.read())
                imported_count += 1
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    reload_recognizer()
    return jsonify({"imported_count": imported_count, "people": list_known_people()})


@app.get("/api/logs")
def logs():
    return jsonify({"entries": read_logs()})


@app.delete("/api/logs")
def clear_logs():
    deleted_count = clear_logs_file()
    return jsonify({"deleted_count": deleted_count})


@app.get("/api/gallery")
def gallery():
    return jsonify({"items": list_gallery_items()})


@app.delete("/api/gallery")
def clear_gallery():
    deleted_count = 0
    for image_path in DETECTIONS_DIR.glob("*.jpg"):
        if image_path.is_file():
            image_path.unlink()
            deleted_count += 1
    for image_path in DETECTIONS_DIR.glob("*.jpeg"):
        if image_path.is_file():
            image_path.unlink()
            deleted_count += 1
    for image_path in DETECTIONS_DIR.glob("*.png"):
        if image_path.is_file():
            image_path.unlink()
            deleted_count += 1
    return jsonify({"deleted_count": deleted_count})


@app.post("/api/maintenance/clear-all")
def clear_all_data():
    deleted_detections = 0
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        for image_path in DETECTIONS_DIR.glob(pattern):
            if image_path.is_file():
                image_path.unlink()
                deleted_detections += 1

    deleted_logs = clear_logs_file()
    return jsonify({"deleted_detections": deleted_detections, "deleted_logs": deleted_logs})


@app.get("/api/gallery/file/<path:filename>")
def gallery_file(filename):
    return send_from_directory(DETECTIONS_DIR, filename)


@app.delete("/api/gallery/<path:filename>")
def delete_gallery_item(filename):
    target = DETECTIONS_DIR / Path(filename).name
    if not target.exists() or not target.is_file():
        return jsonify({"error": "Файл не найден."}), 404

    target.unlink()
    return jsonify({"deleted": target.name})


@app.delete("/api/people/<path:person_name>")
def delete_person(person_name):
    person_dir = KNOWN_PEOPLE_DIR / Path(person_name).name
    if not person_dir.exists() or not person_dir.is_dir():
        return jsonify({"error": "Человек не найден."}), 404

    for image_path in list(person_dir.iterdir()):
        if image_path.is_file():
            image_path.unlink()
    person_dir.rmdir()
    reload_recognizer()
    return jsonify({"deleted": person_dir.name})


@app.delete("/api/people/<path:person_name>/photos/<path:filename>")
def delete_person_photo(person_name, filename):
    person_dir = KNOWN_PEOPLE_DIR / Path(person_name).name
    photo_path = person_dir / Path(filename).name

    if not photo_path.exists() or not photo_path.is_file():
        return jsonify({"error": "Фотография не найдена."}), 404

    photo_path.unlink()

    remaining_files = list(image_files_in_folder(person_dir)) if person_dir.exists() else []
    if not remaining_files and person_dir.exists():
        person_dir.rmdir()

    reload_recognizer()
    return jsonify({"deleted": photo_path.name})


@app.post("/api/recognize")
def api_recognize():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    if not image_data:
        return jsonify({"error": "Не передано изображение."}), 400

    return jsonify(
        process_image_payload(
            image_data,
            save_mode="auto",
            threshold=payload.get("threshold"),
            save_mode_policy=payload.get("save_mode_policy"),
            gallery_limit=payload.get("gallery_limit"),
        )
    )


@app.post("/api/snapshot")
def api_snapshot():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    if not image_data:
        return jsonify({"error": "Не передано изображение."}), 400

    return jsonify(
        process_image_payload(
            image_data,
            save_mode="manual",
            threshold=payload.get("threshold"),
            save_mode_policy=payload.get("save_mode_policy"),
            gallery_limit=payload.get("gallery_limit"),
        )
    )


@app.post("/api/enroll")
def api_enroll():
    ensure_runtime_dirs()

    raw_name = request.form.get("name", "")
    person_name = safe_person_name(raw_name)
    if not person_name:
        return jsonify({"error": "Введите корректное имя человека."}), 400

    files = request.files.getlist("photos")
    if not files:
        return jsonify({"error": "Выберите хотя бы одно фото."}), 400

    person_dir = KNOWN_PEOPLE_DIR / person_name
    person_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    skipped = []

    for index, file in enumerate(files, start=1):
        extension = Path(file.filename or "").suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            skipped.append(f"{file.filename or f'file_{index}'}: неподдерживаемый формат")
            continue

        try:
            image_bytes = file.read()
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            np_image = np.array(pil_image)
            face_locations = face_recognition.face_locations(np_image)
        except Exception:
            skipped.append(f"{file.filename or f'file_{index}'}: не удалось прочитать файл")
            continue

        if len(face_locations) != 1:
            skipped.append(
                f"{file.filename or f'file_{index}'}: нужно фото с одним лицом"
            )
            continue

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = person_dir / f"{timestamp}_{index}{extension}"
        pil_image.save(filename)
        saved_count += 1

    if saved_count == 0:
        return jsonify({"error": "Не удалось добавить ни одного подходящего фото.", "skipped": skipped}), 400

    reload_recognizer()
    return jsonify(
        {
            "saved_count": saved_count,
            "skipped": skipped,
            "people": list_known_people(),
        }
    )


if __name__ == "__main__":
    ensure_runtime_dirs()
    reload_recognizer()
    print(f"Папка известных людей: {KNOWN_PEOPLE_DIR}")
    print(f"Папка кадров: {DETECTIONS_DIR}")
    print(f"Журнал событий: {EVENT_LOG_PATH}")
    if _recognizer is None:
        print("Распознавание выключено, пока вы не добавите фото в known_people/<имя>/")
    else:
        print("Модель распознавания готова.")

    app.run(host="0.0.0.0", port=5002, debug=False)
