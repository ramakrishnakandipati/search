PY ?= python
.PHONY: install data train small api ui test verify all clean
install:
	$(PY) -m pip install -r requirements.txt
data:
	$(PY) scripts/run_e2e_pipeline.py --data-only
train:
	$(PY) scripts/run_e2e_pipeline.py
small:
	$(PY) scripts/run_e2e_pipeline.py --small
api:
	$(PY) -m src.api.app
ui:
	streamlit run src/ui/streamlit_app.py
test:
	$(PY) -m pytest tests/ -q
verify:
	$(PY) scripts/verify_e2e.py
all: install train test verify
clean:
	rm -rf outputs/data outputs/models outputs/metrics outputs/plots outputs/logs
