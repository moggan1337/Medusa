#!/usr/bin/env python
"""
Medusa - Swarm Intelligence with Emergent Computation
Setup script
"""

from setuptools import setup, find_packages

# Read version from package
VERSION = "1.0.0"

setup(
    name="medusa-swarm",
    version=VERSION,
    description="Swarm Intelligence with Emergent Computation",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Medusa Team",
    author_email="team@medusa-swarm.dev",
    url="https://github.com/moggan1337/Medusa",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="swarm-intelligence multi-agent emergent-computation ACO PSO flocking",
    entry_points={
        "console_scripts": [
            "medusa=medusa.__main__:main",
        ],
    },
)
