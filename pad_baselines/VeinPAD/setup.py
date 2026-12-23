"""Include method sources in wheels built from the full repository."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "09_debiasi_nss/debiasi.py",
    "09_debiasi_nss/debiasi50.py",
    "12_haralick_glcm/glcm.py",
    "13_dense_sift_bovw/sift.py",
)


class BuildMethods(build_py):
    def run(self):
        super().run()
        if self.editable_mode:  # Source checkouts resolve methods via __path__.
            return
        target = Path(self.build_lib) / "vein_pad"
        for path in SOURCES:
            self.copy_file(str(ROOT / path), str(target / Path(path).name))


setup(cmdclass={"build_py": BuildMethods})
