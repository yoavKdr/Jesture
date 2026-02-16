@echo off

rem must use python 3.10

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
