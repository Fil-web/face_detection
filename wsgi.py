from examples.browser_face_recognition_app import (
    EVENT_LOG_PATH,
    KNOWN_PEOPLE_DIR,
    app,
    ensure_runtime_dirs,
    reload_recognizer,
)


ensure_runtime_dirs()
reload_recognizer()

print(f"WSGI known people dir: {KNOWN_PEOPLE_DIR}")
print(f"WSGI event log: {EVENT_LOG_PATH}")

application = app
