"""Include method sources in wheels built from the full repository."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "06_qiu_2018/features.py",
    "06_qiu_2018/model.py",
)


class BuildMethods(build_py):
    def run(self):
        super().run()
        if self.editable_mode:  # Source checkouts resolve methods via __path__.
            return
        target = Path(self.build_lib) / "qiu_pad"
        for path in SOURCES:
            self.copy_file(str(ROOT / path), str(target / Path(path).name))


setup(cmdclass={"build_py": BuildMethods})
