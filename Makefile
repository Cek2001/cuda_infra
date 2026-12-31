.PHONY: check cuda debug verify-cuda clean
check:
	python3 -m unittest discover -s tests -v
	python3 scripts/check_repo.py
cuda:
	mkdir -p build
	nvcc -O3 -lineinfo -std=c++17 -arch=sm_80 labs/01-vector-add/vector_add.cu -o build/vector_add
debug:
	mkdir -p build
	nvcc -O0 -g -G -std=c++17 -arch=sm_80 labs/01-vector-add/vector_add.cu -o build/vector_add_debug
verify-cuda:
	bash scripts/verify_cuda.sh
clean:
	@echo "Build/results are local. Remove only files you intentionally no longer need."
