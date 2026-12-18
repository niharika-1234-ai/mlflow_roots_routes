# Phase 6: Continuous integration with GitHub Actions

## What CI/CD means

CI means **continuous integration**: automatically checking changes when code
is pushed or a pull request is opened or updated. CD commonly means
**continuous delivery/deployment**. This phase implements CI only; it does not
deploy the API.

## Workflow overview

The workflow is defined in `.github/workflows/ci.yml`. It runs on
`ubuntu-latest` for every push and pull request. It checks out the project,
sets up Python 3.13, installs the dependencies from `requirements.txt`, makes
sure the saved recommender required by the API tests is available, and runs
all tests with pytest.

Python 3.13 is used because it is compatible with the project's dependencies
and matches the Python major/minor version recorded in the existing model
configuration.

## Why CI prepares the model

The API tests import the Flask application, which loads the saved model when
the application starts. The project includes the Joblib model and JSON
configuration under `models/`. The workflow uses those files when present and
runs `python -m src.train` only if either file is missing before pytest
collection.

When needed, the training command uses the existing dataset, training code,
and MLflow tracking integration. It requires no MLflow UI, private
credentials, or GitHub secrets. Any generated model and local tracking files
exist only in the runner's workspace for that CI job; the workflow does not
commit or publish them.

The MLflow integration tests use temporary SQLite tracking stores. They do
not connect to the local dashboard or require a tracking server.

## Test output and troubleshooting

The final workflow step runs:

```text
python -m pytest -ra tests
```

Pytest prints its test progress and final passed/failed summary directly in
the GitHub Actions log. The job succeeds only if model preparation and all
tests exit successfully.

To inspect a run, open the repository on GitHub, select **Actions**, choose
the **MLOps CI** workflow, and open the run associated with the push or pull
request. Expand **Run complete test suite** to see pytest output. A failed
workflow is marked red; open the failed step and read the first test failure
and its traceback. Reproduce the command locally, fix the source or test, run
the suite again, then push the correction or update the pull request.

## Repository placement

GitHub only discovers workflow files located at
`.github/workflows/` at the root of a Git repository. This project folder is
currently nested inside another local Git repository. To run this workflow
as a separate MLOps project, publish `RootsRoutes_MLOps` as its own GitHub
repository so this folder (including `.github/workflows/ci.yml`) becomes that
repository's root. Do not place this workflow in the parent repository unless
you intend to run CI for that repository instead.

No status badge is included yet because the separate MLOps repository URL
has not been created or configured. Add a badge using the new repository's
actual owner and name after publishing it; do not reuse the parent
repository's URL.
