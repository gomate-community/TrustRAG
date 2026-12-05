# Usage:
#   make init       install all runtime + dev dependencies (heavy: torch, parsers, vector DBs)
#   make init-test  install only what the offline unit tests need
#   make test       offline unit tests + lint for errors
#   make slow       tests that need real models (see tests/test_models_slow.py)
#   make flake      full style check
#   make app        start the Gradio demo (configs/online.json)

PYTHON ?= python3
PKG = trustrag
TEST_ARGS = -v --cov=$(PKG) --cov-report=term-missing -W ignore::DeprecationWarning
LINT_TARGETS = $(PKG) app.py app_local_model.py app_paper.py tests

init:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

init-test:
	$(PYTHON) -m pip install -r requirements-dev.txt

test: lint
	$(PYTHON) -m pytest -m 'not slow and not cron' $(TEST_ARGS) ${ARGS}

quick:
	$(PYTHON) -m pytest -m 'not slow and not cron' -q ${ARGS}

slow:
	$(PYTHON) -m pytest -m 'slow' -v ${ARGS}

cron:
	$(PYTHON) -m pytest -m 'cron' -v ${ARGS}

# Errors only (syntax errors, undefined names); `make flake` for full style.
lint:
	$(PYTHON) -m flake8 --select=E9,F63,F7,F82 $(LINT_TARGETS)

flake:
	$(PYTHON) -m flake8 $(LINT_TARGETS) ${ARGS}

app:
	$(PYTHON) app.py

.PHONY: init init-test test quick slow cron lint flake app
