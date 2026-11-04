// Educational SM80-ready CUDA starter. GPU compilation and execution are required
// before treating this source as validated. All performance is measured at runtime.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif
static_assert(BLOCK_SIZE > 0 && BLOCK_SIZE <= 1024, "invalid block size");

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

struct DeviceBuffer {
  float* data = nullptr;
  explicit DeviceBuffer(size_t bytes) {
    check(cudaMalloc(reinterpret_cast<void**>(&data), bytes), "cudaMalloc");
  }
  ~DeviceBuffer() { if (data) cudaFree(data); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Event {
  cudaEvent_t value{};
  Event() { check(cudaEventCreate(&value), "cudaEventCreate"); }
  ~Event() { cudaEventDestroy(value); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

__global__ void vector_add(const float* a, const float* b, float* c, size_t n) {
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t index = first; index < n; index += stride) {
    c[index] = a[index] + b[index];
  }
}

size_t parse_positive(const char* text, size_t maximum) {
  const std::string input(text);
  if (input.empty() || input.find_first_not_of("0123456789") != std::string::npos) {
    throw std::invalid_argument("expected a positive decimal integer");
  }
  const unsigned long long value = std::stoull(input);
  if (value == 0 || value > maximum) throw std::invalid_argument("argument outside allowed range");
  return static_cast<size_t>(value);
}

std::string json_escape(const std::string& text) {
  std::string result;
  for (unsigned char ch : text) {
    if (ch == '"' || ch == '\\') { result += '\\'; result += static_cast<char>(ch); }
    else if (ch >= 32 && ch < 127) result += static_cast<char>(ch);
    else result += '?';
  }
  return result;
}

int main(int argc, char** argv) {
  try {
    if (argc > 5) throw std::invalid_argument("usage: vector_add [N [warmup [repeats [environment_id]]]]");
    const size_t n = argc > 1 ? parse_positive(argv[1], size_t{1} << 27) : size_t{1} << 20;
    const int warmup = argc > 2 ? static_cast<int>(parse_positive(argv[2], 10000)) : 20;
    const int repeats = argc > 3 ? static_cast<int>(parse_positive(argv[3], 10000)) : 100;
    const std::string environment = argc > 4 ? argv[4] : "unrecorded-save-environment-before-comparison";
    const size_t bytes = n * sizeof(float);
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    std::vector<float> a(n), b(n), c(n);
    for (size_t i = 0; i < n; ++i) {
      a[i] = static_cast<float>(static_cast<int>(i % 997) - 498) / 997.0f;
      b[i] = static_cast<float>(static_cast<int>(i % 991) - 495) / 991.0f;
    }
    DeviceBuffer da(bytes), db(bytes), dc(bytes);
    check(cudaMemcpy(da.data, a.data(), bytes, cudaMemcpyHostToDevice), "copy a H2D");
    check(cudaMemcpy(db.data, b.data(), bytes, cudaMemcpyHostToDevice), "copy b H2D");
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n + BLOCK_SIZE - 1) / BLOCK_SIZE, 65535));
    auto launch = [&]() {
      vector_add<<<blocks, BLOCK_SIZE>>>(da.data, db.data, dc.data, n);
      check(cudaGetLastError(), "vector_add launch");
    };
    for (int i = 0; i < warmup; ++i) launch();
    check(cudaDeviceSynchronize(), "warmup synchronization");
    Event start, stop;
    std::vector<float> samples;
    samples.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
      check(cudaEventRecord(start.value), "record start");
      launch();
      check(cudaEventRecord(stop.value), "record stop");
      check(cudaEventSynchronize(stop.value), "timed launch synchronization");
      float ms = 0;
      check(cudaEventElapsedTime(&ms, start.value, stop.value), "elapsed time");
      if (!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("invalid timing sample");
      samples.push_back(ms);
    }
    check(cudaMemcpy(c.data(), dc.data, bytes, cudaMemcpyDeviceToHost), "copy c D2H");
    double max_abs_error = 0;
    bool passed = true;
    constexpr double atol = 1e-5;
    for (size_t i = 0; i < n; ++i) {
      const double expected = static_cast<double>(a[i]) + static_cast<double>(b[i]);
      const double error = std::abs(static_cast<double>(c[i]) - expected);
      if (!std::isfinite(c[i]) || error > atol) passed = false;
      if (std::isfinite(error)) max_abs_error = std::max(max_abs_error, error);
    }
    std::cout << std::setprecision(10)
              << "{\n  \"schema_version\": 1,\n  \"measurement_type\": \"measured\",\n"
              << "  \"benchmark\": \"vector_add\",\n  \"variant\": \"grid_stride_block_" << BLOCK_SIZE << "\",\n"
              << "  \"hardware\": {\"gpu_name\": \"" << json_escape(properties.name) << "\", \"gpu_count\": 1},\n"
              << "  \"workload\": {\"n\": " << n << ", \"dtype\": \"float32\"},\n"
              << "  \"timing_scope\": \"kernel_only\",\n  \"unit\": \"ms\",\n  \"samples\": [";
    for (size_t i = 0; i < samples.size(); ++i) { if (i) std::cout << ", "; std::cout << samples[i]; }
    std::cout << "],\n  \"bytes_per_sample\": " << 3 * bytes
              << ",\n  \"work_units_per_sample\": " << n
              << ",\n  \"correctness\": {\"passed\": " << (passed ? "true" : "false")
              << ", \"max_abs_error\": " << max_abs_error << ", \"atol\": " << atol << ", \"rtol\": 0},\n"
              << "  \"metadata\": {\"environment_id\": \"" << json_escape(environment)
              << "\", \"warmup\": " << warmup << ", \"repeats\": " << repeats
              << ", \"seed\": 0, \"timing\": \"CUDA events, one launch per sample; excludes allocation and copies\"}\n}\n";
    return passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
