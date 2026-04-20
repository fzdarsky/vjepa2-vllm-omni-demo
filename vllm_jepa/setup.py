from setuptools import setup, find_packages

setup(
    name="vllm-jepa",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=["torch>=2.0", "av>=10.0", "numpy>=1.24"],
    entry_points={
        "vllm.io_processor_plugins": [
            "vision_jepa = vllm_jepa:register_vision",
        ],
    },
)
