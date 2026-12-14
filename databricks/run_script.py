# Databricks notebook source
# MAGIC %md
# MAGIC # Run a study script from this repository
# MAGIC
# MAGIC Open this notebook from the repository's Git folder in Databricks and run it from the top. It first
# MAGIC installs the NumPy release the study was run with (2.5.1), and what the chosen script and the tests
# MAGIC need, then restarts Python: Databricks runtimes ship other NumPy releases, which draw some random
# MAGIC numbers differently, and a package that Python has already loaded keeps its old version until Python
# MAGIC restarts. It then adds `src/` to the Python path, optionally runs the tests, runs one script from
# MAGIC `scripts/` and writes its JSON output to `output_dir`.
# MAGIC
# MAGIC Widgets:
# MAGIC - `script`: file name in `scripts/`, e.g. `cadence_regimes.py`
# MAGIC - `args`: extra arguments, e.g. `base import_surge`
# MAGIC - `output_dir`: where to write results. A Unity Catalog volume path such as
# MAGIC   `/Volumes/<catalog>/<schema>/<volume>/adaptive_screening` is recommended; leaving it at
# MAGIC   `outputs` writes into this Git folder, from where results can be committed.
# MAGIC - `run_tests`: `yes` to run the test suite first.
# MAGIC
# MAGIC The script name and output folder are checked before anything long runs. Each script is
# MAGIC single-threaded; run several jobs (one per script or regime) to use more cores. If pip reports
# MAGIC dependency conflicts with other preinstalled packages, the install has still succeeded; this code
# MAGIC uses only NumPy, apart from the learned policies' scripts `rl_map.py`, `fresh_bank_scores.py`
# MAGIC (which plays the Stage 2 policies on the fresh banks) and `part4_learned.py` (Part 4), for which
# MAGIC the notebook also installs the CPU build of PyTorch (2.15.0) before Python restarts. PyTorch needs a
# MAGIC newer `typing_extensions` than some runtimes load at start-up; installed after that restart, it
# MAGIC fails to import.

# COMMAND ----------

dbutils.widgets.text("script", "cadence_regimes.py")
dbutils.widgets.text("args", "base")
dbutils.widgets.text("output_dir", "outputs")
dbutils.widgets.dropdown("run_tests", "yes", ["yes", "no"])

# COMMAND ----------

# MAGIC %pip install --quiet numpy==2.5.1

# COMMAND ----------

# Install everything else the run needs now, before Python restarts: a package already loaded keeps
# its old version until then (PyTorch's import fails on the runtime's older typing_extensions).
import importlib.util
import os
import subprocess
import sys

# The scripts that run the learned policies, and so need PyTorch: training them (and the controls of
# Part 3), playing them on the fresh banks (Part 3), and Part 4's training and replay.
TORCH_SCRIPTS = ("rl_map.py", "fresh_bank_scores.py", "part4_learned.py")
_script = os.path.basename(dbutils.widgets.get("script").strip())
if _script in TORCH_SCRIPTS:  # Stage 2's learned policies: PyTorch, whose CPU build is enough
    sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
    from voa.rl import TORCH_VERSION  # a constant: importing voa.rl loads neither NumPy nor PyTorch

    _pip = [sys.executable, "-m", "pip", "install", "--quiet", f"torch=={TORCH_VERSION}"]
    try:
        subprocess.check_call(_pip + ["--index-url", "https://download.pytorch.org/whl/cpu"])
    except subprocess.CalledProcessError:  # no access to PyTorch's index: the PyPI build also runs on CPUs
        subprocess.check_call(_pip)
if dbutils.widgets.get("run_tests") == "yes" and importlib.util.find_spec("pytest") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "pytest"])

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import datetime
import hashlib
import os
import platform
import re
import runpy
import subprocess
import sys

# Workspace files, including Git folders under /Workspace, cannot hold __pycache__ folders:
# creating one fails with "[Errno 95] Operation not supported", which breaks pytest's
# assertion rewriting. Do not write bytecode anywhere in this session.
sys.dont_write_bytecode = True

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.isdir(os.path.join(repo_root, "src", "voa")):
    raise RuntimeError(f"cannot find src/voa under {repo_root}; run this notebook from the repository's databricks/ folder")
sys.path.insert(0, os.path.join(repo_root, "src"))

import numpy as np  # noqa: E402
import voa  # noqa: E402

if np.__version__ != voa.NUMPY_VERSION:
    raise RuntimeError(
        f"numpy {np.__version__} is loaded, but exact reproduction needs numpy=={voa.NUMPY_VERSION}. "
        "Run the notebook from the top: its first cells install that version and restart Python."
    )

print("repo:", repo_root)
print("python", sys.version.split()[0], "| numpy", np.__version__, "|", platform.machine())
try:
    commit = subprocess.check_output(["git", "-C", repo_root, "rev-parse", "HEAD"], text=True,
                                     stderr=subprocess.DEVNULL).strip()
except Exception:  # Git folders do not expose .git to the cluster
    commit = "unknown"
print("commit:", commit)

# Check the script name and the output folder now, so a typo fails at once rather than
# after the tests or a long run.
script = dbutils.widgets.get("script").strip()
script_path = os.path.join(repo_root, "scripts", os.path.basename(script))
if not os.path.isfile(script_path):
    available = sorted(f for f in os.listdir(os.path.join(repo_root, "scripts")) if f.endswith(".py"))
    raise RuntimeError(f"script {script!r} not found in scripts/; available: {available}")
extra = dbutils.widgets.get("args").split()

out_dir = dbutils.widgets.get("output_dir").strip() or "outputs"
if not os.path.isabs(out_dir):
    out_dir = os.path.join(repo_root, out_dir)
probe = os.path.join(out_dir, f".write_check_{os.getpid()}")
try:
    os.makedirs(out_dir, exist_ok=True)
    with open(probe, "w") as fh:
        fh.write("ok")
    os.remove(probe)
except OSError as exc:
    raise RuntimeError(
        f"cannot write to output_dir {out_dir!r}: {exc}. Use a folder you can write to, for example "
        "a Unity Catalog volume /Volumes/<catalog>/<schema>/<volume>/adaptive_screening"
    ) from exc
print("output_dir:", out_dir)

# Stage 2's learned policies: PyTorch was installed before the restart. It does not depend on NumPy,
# so NumPy 2.5.1 stays in place.
if os.path.basename(script) in ("rl_map.py", "fresh_bank_scores.py", "part4_learned.py"):
    from voa.rl import TORCH_VERSION

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            f"PyTorch does not import ({exc}). Run the notebook from the top: the cell before the "
            f"Python restart installs PyTorch {TORCH_VERSION} and what it needs."
        ) from exc
    if torch.__version__.split("+")[0] != TORCH_VERSION:
        print(f"note: torch {torch.__version__} is loaded; the Stage 2 runs used {TORCH_VERSION}")
    from importlib.metadata import version as _installed

    if _installed("numpy") != voa.NUMPY_VERSION:
        raise RuntimeError(f"installing torch replaced numpy {voa.NUMPY_VERSION} with {_installed('numpy')}")
    print("torch", torch.__version__)

# COMMAND ----------

if dbutils.widgets.get("run_tests") == "yes":
    try:
        import pytest
    except ImportError:  # installed before the restart; if that failed, try once more here
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "pytest"])
        import pytest

    code = pytest.main(["-q", "-p", "no:cacheprovider", os.path.join(repo_root, "tests")])
    if code != 0:
        raise RuntimeError(f"tests failed (exit code {code})")

# COMMAND ----------

stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
tag = re.sub(r"[^A-Za-z0-9._-]+", "-", "_".join(extra)) or "all"
if len(tag) > 80:  # long arguments (input paths, price lists): keep the start and a hash, within the name limit
    tag = f"{tag[:60]}-{hashlib.sha256(tag.encode()).hexdigest()[:10]}"
out_file = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(script))[0]}_{tag}_{stamp}.json")

sys.argv = [script_path, out_file, *extra]
runpy.run_path(script_path, run_name="__main__")
print("wrote", out_file)
