PY ?= python

install:
	$(PY) -m pip install -r requirements.txt

pipeline:
	$(PY) scripts/run_end_to_end.py

api:
	$(PY) -m api.app

ui:
	streamlit run ui/streamlit_app.py

train:
	$(PY) -m src.trainer

verify:
	$(PY) scripts/verify_e2e.py

test:
	$(PY) -m pytest -q tests

clean:
	$(PY) -c "import shutil;shutil.rmtree('outputs',ignore_errors=True)"

.PHONY: install pipeline api ui train verify test clean
