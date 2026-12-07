from setuptools import setup, find_packages

setup(
    name='bd-tools',
    version='0.4.0',
    packages=find_packages(include=["bdtools", "bdtools.*"]),
    description='Collection of tools for recurring tasks',
    long_description=open('README.md', encoding='utf-8').read(),
    long_description_content_type='text/markdown',
    author='Benoit Dehapiot',
    author_email='b.dehapiot@gmail.com',
    license='GNU General Public License v3 (GPLv3)',

    # Core : check, conn, norm, nan, patch, mask, augment, io, data.create
    install_requires=[
        "numpy~=1.24.0",
        "scipy",
        "scikit-image",
        "joblib",
        "numba",
        "albumentations",
    ],

    # Optional : pip install "bd-tools[napari]" / "bd-tools[tf]" / "bd-tools[all]"
    extras_require={

        # annotate, data.load
        "napari": [
            "napari[pyqt5]",
        ],

        # model (build, callbacks, metrics, prepare, model)
        "tf": [
            "tensorflow==2.10.*",
            "segmentation-models",
            "scikit-learn",
            "matplotlib",
            "tifffile",
        ],

        "all": [
            "napari[pyqt5]",
            "tensorflow==2.10.*",
            "segmentation-models",
            "scikit-learn",
            "matplotlib",
            "tifffile",
        ],

    },

    python_requires='>=3.9, <3.12',
)
