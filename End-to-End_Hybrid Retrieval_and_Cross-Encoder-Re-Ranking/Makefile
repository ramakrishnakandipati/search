e2e:
	python scripts/run_end_to_end.py --num-docs 1000 --num-queries 100
test:
	python -m pytest -v
api:
	python -m api.app
ui:
	streamlit run ui/streamlit_app.py --server.port 8560
