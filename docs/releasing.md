# Releasing

A release publishes the package `kerteriz` to PyPI. The workflow
[Release](../.github/workflows/release.yml) does it through trusted publishing: PyPI trusts this
repository's workflow, so no token or password is stored anywhere. The workflow runs only when
a GitHub release is published; a push or a tag alone publishes nothing.

## Once: register the trusted publisher on PyPI

The name `kerteriz` does not exist on PyPI yet, so the publisher is added as a pending
publisher, which creates the project on its first use.

1. Sign in to <https://pypi.org> with the account that will own the project. Two factor
   authentication must be enabled on it; the form is not shown otherwise.
2. Open the account menu, **Your account**, then **Publishing** in the sidebar
   (<https://pypi.org/manage/account/publishing/>).
3. Under **Add a new pending publisher**, choose **GitHub** and enter:

   | Field | Value |
   |---|---|
   | PyPI Project Name | `kerteriz` |
   | Owner | `ogunc` |
   | Repository name | `kerteriz` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

4. Click **Add**.

A pending publisher does not reserve the name: if someone else registers `kerteriz` first, it
becomes invalid. Publish the first release soon after adding it.

Then, in the repository on GitHub, open **Settings**, **Environments**, **New environment**,
name it `pypi` and save. Under its protection rules, **Required reviewers** with yourself makes
every upload wait for your approval, and **Deployment branches and tags** limited to tags `v*`
keeps it to release tags.

## Each release

1. Set the version in `pyproject.toml` (`version`) and in `src/kerteriz/__init__.py`
   (`__version__`), and in `tests/test_version.py`, `web/package.json` and the `kerteriz` entry of
   `uv.lock`. Run `uv lock --check`.
2. Add the version's entry at the top of [CHANGELOG.md](../CHANGELOG.md).
3. Check locally. The wheel carries the built web app for `kerteriz ui`, so build it first
   (`npm run build` needs no engine files; see [ui.md](ui.md#where-the-web-app-comes-from)):

   ```sh
   uv run pytest
   uv run ruff check .
   uv run ruff format --check .
   (cd web && npm ci && npm run build)
   KERTERIZ_WHEEL_SITE=require uv build     # fails if web/dist holds no build
   uvx twine check --strict dist/*
   ```

   In PowerShell, set the variable with `$env:KERTERIZ_WHEEL_SITE = "require"` before
   `uv build`.

4. Commit, push to `main` and wait until CI is green.
5. On GitHub, open **Releases**, **Draft a new release**, create the tag `v` followed by the
   version (`v0.1.0`) on `main`, use the changelog entry as the notes and click **Publish
   release**.
6. The **Release** workflow fails if the tag is not `v` and the version in `pyproject.toml`,
   builds the web app (`npm ci`, `npm run build` in `web`, with the Node version pinned in
   `ci.yml`), builds the wheel with `KERTERIZ_WHEEL_SITE=require` and the source distribution,
   checks that the wheel holds the web app and not the browser engine's files, checks the
   metadata and, after the `pypi` environment's approval if one is required, uploads both to
   PyPI.
7. Check <https://pypi.org/p/kerteriz>, and install it in a fresh environment:
   `pip install kerteriz==0.1.0`, `kerteriz --version`, and `kerteriz ui --no-browser` in an
   empty folder: it prints an address, which opens the web app with the local engine. CI runs
   the same check on every push (the step **Installed wheel serves kerteriz ui** of the `web`
   job, with [scripts/check_installed_ui.py](../scripts/check_installed_ui.py)).

A version can be uploaded to PyPI only once. If the upload fails after PyPI accepted a file,
fix the cause and release the next version.
