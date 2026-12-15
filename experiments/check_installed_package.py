# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Check that a regular (non-editable) install of boxcrete ships its data files.

An editable install reads the training data, the mix-name table and the
pretrained strength model from the checkout, so the unit tests pass even when
the wheel leaves those files out. This script builds from a fresh archive of
HEAD with tracked local changes applied. It installs the package into a separate
temporary target without dependencies and runs the loader checks from outside
the checkout.

Usage:
    python experiments/check_installed_package.py

``make test-package`` and the CI test job both run it.
The check skips outside a Git checkout.
"""

import io
import os
import subprocess
import sys
import tarfile
import tempfile

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SMOKE = """
import os
import sys

import boxcrete
from boxcrete import load_concrete_strength, load_pretrained_strength_gp
from boxcrete.mix_naming import legacy_name

installed = os.path.realpath(boxcrete.__file__)
assert installed.startswith(os.path.realpath(sys.argv[1])), installed
print("rows:", len(load_concrete_strength().X))
print("M1:", legacy_name("M1"))
print("model:", type(load_pretrained_strength_gp()).__name__)
"""


def copy_source(tmp: str) -> str:
    source = os.path.join(tmp, "source")
    archive = subprocess.check_output(["git", "archive", "HEAD"], cwd=REPO_DIR)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extraction_filter = getattr(tarfile, "data_filter", None)
        tar.extractall(source)

    patch = subprocess.check_output(
        [
            "git",
            "diff",
            "--binary",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "HEAD",
            "--",
        ],
        cwd=REPO_DIR,
    )
    if patch:
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=os.path.realpath(tmp))
        env.pop("GIT_DIR", None)
        env.pop("GIT_WORK_TREE", None)
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn"],
            cwd=source,
            env=env,
            input=patch,
            check=True,
        )
    return source


def is_git_checkout() -> bool:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=REPO_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    if result.returncode != 0:
        return False

    git_root = os.fsdecode(result.stdout.removesuffix(b"\n"))
    return bool(git_root) and os.path.samefile(git_root, REPO_DIR)


def main() -> int:
    if not is_git_checkout():
        print("check_installed_package: skipped, not a Git checkout")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        source = copy_source(tmp)
        target = os.path.join(tmp, "site-packages")
        install = [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps"]
        subprocess.run(install + ["--target", target, source], check=True)
        env = dict(os.environ, PYTHONPATH=target)
        smoke = [sys.executable, "-c", SMOKE, target]
        return subprocess.run(smoke, cwd=tmp, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
