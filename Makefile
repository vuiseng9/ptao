show-version:
	python -c "import torch; print('Torch version:\n', torch.__version__, '\n')"
	python -c "import torchao; print('AO version:\n', torchao.__version__, '\n')"

inst-stable: 
# nvidia pytorch image have ao installed out of the box
	pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu130
	pip install torchao==0.14.1 --index-url https://download.pytorch.org/whl/cu130
	python -c "import torch; print('\n### Torch version:', torch.__version__)"
	python -c "import torchao; print('\n### TorchAO version:', torchao.__version__)"



inst-dev:
# nvcc must match torch cuda version
# work in nvcr.io/nvidia/pytorch:25.10-py3
	pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130
	TORCH_CUDA_ARCH_LIST="10.0a" USE_CUDA=1 USE_CPP=1 MAX_JOBS=16 pip install --no-build-isolation -v -e ".[dev]"

purge-build:
	rm -rf build/ dist/ *.egg-info log.build
	find . -name "__pycache__" -type d -exec rm -rf {} +
	find . -name "*.so" -delete

uninst-ao:
	pip uninstall -y torchao
	
uninst-torch:
	pip uninstall -y torch torchvision torchaudio

uninst-all: uninst-ao uninst-torch

# Run ---------------------------------

verify-setup:
# verify setup using the quick start script - benchmark a linear layer between bf16 and int4 
	python scripts/quick_start.py

bench_mx_cast:
# require dev mode
	python benchmarks/mx_formats/cast_bench.py --mode dim0_mxfp8_floor