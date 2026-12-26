# Road Surface Condition Recognition (DA360, M3)
    pip install -r requirements-dev.txt
    pre-commit install                             # lint on every commit
    python -m road.train --data path/to/Raod_Crack_256
    pytest -v --junitxml=artifacts/tests.xml --cov=road --cov-report=json:artifacts/coverage.json
    bandit -r road streamlit_app.py -f json -o artifacts/security.json
    ruff check . > artifacts/lint.txt
    python -m road.app                              # web interface
Git flow: `main` is stable; work on `feature/<name>` branches and merge by pull request.

## Deployment (CD)
Streamlit Community Cloud deploys `streamlit_app.py` from the `main` branch and redeploys on
every push. Changes reach `main` only through pull requests with a passing CI run.
