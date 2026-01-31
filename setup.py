from setuptools import setup, find_packages

setup(
    name="communication_subspace",
    version="0.0.1",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "scipy",
        "scikit-learn", # Added based on your class names
    ],
    description="Tools for neural communication subspace analysis",
    author="EFO",
)