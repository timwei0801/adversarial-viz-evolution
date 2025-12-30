from setuptools import setup, find_packages

setup(
    name="adversarial-viz-evolution",
    version="0.1.0",
    description="Adversarial Self-Evolving Visualization System",
    author="Your Name",
    author_email="your.email@example.com",
    url="https://github.com/yourusername/adversarial-viz-evolution",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "openai>=1.0.0",
        "anthropic>=0.7.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "plotly>=5.15.0",
        "Pillow>=10.0.0",
        "pydantic>=2.0.0",
        "loguru>=0.7.0",
        "wandb>=0.15.0",
        "typer>=0.9.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "mypy>=1.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "adviz=cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Visualization",
    ],
)
