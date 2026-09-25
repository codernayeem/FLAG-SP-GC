# Every target is mirrored by `python -m flag.tasks <target>` for machines without make.
PY ?= python

.PHONY: test index report provided baseline lint validate kaggle-smoke eval-submit
test:
	$(PY) -m flag.tasks test
index:
	$(PY) -m flag.tasks index
report:
	$(PY) -m flag.tasks report
provided:
	$(PY) -m flag.tasks provided
baseline:
	$(PY) -m flag.tasks baseline
lint:
	$(PY) -m flag.tasks lint
validate:
	$(PY) -m flag.tasks validate
kaggle-smoke:
	$(PY) -m flag.tasks kaggle-smoke
# Eval lists and manifest come from FLAG_EVAL_DIR and FLAG_PIPELINE (default frozen_manifest.json).
eval-submit:
	$(PY) -m flag.tasks eval-submit
