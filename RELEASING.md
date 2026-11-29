# Releasing ectbn

Releases are published to PyPI by `.github/workflows/release.yml` when a tag
`vX.Y.Z` is pushed. It uses PyPI Trusted Publishing, so no API token is stored
in the repository or in GitHub secrets.

## One-time setup

1. **PyPI pending publisher.** Log in at <https://pypi.org>, open
   *Your account → Publishing → Add a new pending publisher → GitHub*, and enter:

   | Field | Value |
   |---|---|
   | PyPI project name | `ectbn` |
   | Owner | `Shadowknight9284` |
   | Repository name | `ectbn` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

   The project is created on PyPI by the first successful upload.
2. **GitHub environment.** In the repository, *Settings → Environments → New
   environment*, name it `pypi`. Optionally add yourself as a required
   reviewer, so every publish waits for a manual approval.

## Each release

1. Set the version in `src/ectbn/__init__.py` (e.g. `__version__ = "0.1.0"`),
   update `CITATION.cff` (`version`, `date-released`) and the README status
   line, and merge to `main` through a pull request with green CI.
2. Tag the merge commit and push the tag:

   ```bash
   git switch main && git pull
   git tag -a v0.1.0 -m "ectbn 0.1.0"
   git push origin v0.1.0
   ```

3. The workflow checks that the tag matches `__version__` (it stops if not),
   builds the sdist and wheel, runs the tests on Python 3.10–3.13, and then
   publishes. With a required reviewer, approve the `pypi` deployment in the
   Actions tab.
4. After it finishes, check <https://pypi.org/p/ectbn> and
   `pip install ectbn==0.1.0` in a fresh environment.

A tag cannot be re-used on PyPI: if a release is wrong, fix it and release a
new version (e.g. `0.1.1`).
