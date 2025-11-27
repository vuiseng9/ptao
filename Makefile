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

bench_quantize_f8f4:
# require dev mode
	python -m benchmarks.mx_formats.cast_bench --mode dim0_mxfp8_floor_no_compile
	python -m benchmarks.mx_formats.cast_bench --mode dim0_mxfp8_floor
	python -m benchmarks.mx_formats.cast_bench --mode dim0_mxfp8_rceil
	python -m benchmarks.mx_formats.cast_bench --mode dim0_mxfp8_triton_floor
	python -m benchmarks.mx_formats.cast_bench --mode dim0_mxfp4_floor
	python -m benchmarks.mx_formats.cast_bench --mode dim0_nvfp4
	python -m benchmarks.mx_formats.cast_bench --mode dim0_nvfp4_triton_swizzle

ubench_sweep_ep:
# require torchtitan
	CUDA_VISIBLE_DEVICES=0 python -m benchmarks.prototype.moe_training.benchmark_scaled_grouped_mm_dq --compile

bench_one_layer_llama4_17b_16e:
# require torchtitan
	CUDA_VISIBLE_DEVICES=0 python -m benchmarks.prototype.moe_training.bench_moe_layer --recipe mxfp8 --local_batch_size=16 --dim=5120 --hidden_dim=8192 --local_num_experts=8

bench_one_layer_dsv3_671b_256e:
# require torchtitan
	CUDA_VISIBLE_DEVICES=0 python -m benchmarks.prototype.moe_training.bench_moe_layer --recipe mxfp8 --local_batch_size=16 --dim=7168 --hidden_dim=2048 --local_num_experts=8

sample_mxfp8_usage:
	python mynotes/sample_using_mxfp8.py