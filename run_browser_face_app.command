#!/bin/zsh
set -e

cd /Users/fil/Desktop/face_recognition

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip wheel "setuptools<81"
pip install -r requirements.txt
pip install -r requirements_local.txt
pip install -e .
python examples/browser_face_recognition_app.py
