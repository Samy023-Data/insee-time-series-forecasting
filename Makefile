.PHONY: demo-local sarima test
demo-local:
	python3 src/forecasting_local.py
sarima:
	python3 -m src.train_sarima
test:
	python3 -m unittest discover -s tests -v
