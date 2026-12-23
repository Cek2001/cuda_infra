"""Minimal Modal template for compiling and running CUDA / PyTorch checks on H100 / B200.

Usage (requires `pip install modal && modal setup` and billing configured):
    modal run templates/modal_cuda_lab.py --gpu H100
    modal run templates/modal_cuda_lab.py --gpu B200
    modal run templates/modal_cuda_lab.py --gpu B200 --cu-file labs/01-vector-add/vector_add.cu

Note:
- CUDA 12.8+ devel image provides `nvcc` supporting SM80 / SM90a / SM100a.
- Remember to configure a Spending Limit in Modal Settings -> Billing before running paid GPUs.
"""

from pathlib import Path
import modal

CUDA_IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.12"
    )
    .pip_install("torch", "numpy")
)

app = modal.App("cuda-infra-kernel-lab", image=CUDA_IMAGE)

ARCH_BY_GPU = {
    "A100": "sm_80",
    "L40S": "sm_89",
    "H100": "sm_90a",
    "H200": "sm_90a",
    "B200": "sm_100a",
    "B300": "sm_100a",
}

DEFAULT_PROBE_CU = r"""
#include <cstdio>
#include <cuda_runtime.h>

__global__ void saxpy(int n, float a, const float *x, float *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] = a * x[i] + y[i];
  }
}

int main() {
  int dev = 0;
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, dev);
  printf("CUDA Device: %s (SM %d.%d, SMs=%d, SMEM/block=%zu KB)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         prop.sharedMemPerBlockOptin / 1024);

  const int n = 1 << 20;
  float *d_x = nullptr, *d_y = nullptr;
  cudaMalloc(&d_x, n * sizeof(float));
  cudaMalloc(&d_y, n * sizeof(float));

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, d_x, d_y);
  cudaDeviceSynchronize();

  cudaEventRecord(start);
  for (int it = 0; it < 50; ++it) {
    saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, d_x, d_y);
  }
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  printf("SAXPY (n=%d) avg kernel time: %.3f us\n", n, (ms * 1000.0f) / 50.0f);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_x);
  cudaFree(d_y);
  return 0;
}
"""


def _run_cu_impl(cu_source: str, arch: str) -> None:
    import subprocess
    import torch

    print("=== nvidia-smi ===")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=True)
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | CC: {torch.cuda.get_device_capability(0)}")

    src_path = Path("/tmp/kernel_probe.cu")
    bin_path = Path("/tmp/kernel_probe")
    src_path.write_text(cu_source, encoding="utf-8")

    cmd = ["nvcc", "-O3", f"-arch={arch}", str(src_path), "-o", str(bin_path)]
    print("=== Compile ===", " ".join(cmd))
    subprocess.run(cmd, check=True)

    print("=== Run ===")
    subprocess.run([str(bin_path)], check=True)


@app.function(gpu="H100", timeout=300)
def run_on_h100(cu_source: str, arch: str = "sm_90a") -> None:
    _run_cu_impl(cu_source, arch)


@app.function(gpu="B200", timeout=300)
def run_on_b200(cu_source: str, arch: str = "sm_100a") -> None:
    _run_cu_impl(cu_source, arch)


@app.function(gpu="A100", timeout=300)
def run_on_a100(cu_source: str, arch: str = "sm_80") -> None:
    _run_cu_impl(cu_source, arch)


@app.local_entrypoint()
def main(gpu: str = "H100", cu_file: str = "") -> None:
    gpu_key = gpu.upper()
    if gpu_key not in ("A100", "H100", "B200"):
        raise ValueError(f"Unsupported starter gpu={gpu!r}; choose A100, H100, or B200 (or edit decorator).")
    cu_source = Path(cu_file).read_text(encoding="utf-8") if cu_file else DEFAULT_PROBE_CU
    arch = ARCH_BY_GPU[gpu_key]
    runners = {
        "A100": run_on_a100,
        "H100": run_on_h100,
        "B200": run_on_b200,
    }
    runners[gpu_key].remote(cu_source, arch)
