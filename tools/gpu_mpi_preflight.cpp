#include <cuda_runtime_api.h>
#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

[[noreturn]] void abort_world(const char* message, int code) {
  int rank = -1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::fprintf(stderr, "[PREFLIGHT-ERROR] rank=%d %s\n", rank, message);
  MPI_Abort(MPI_COMM_WORLD, code);
  std::abort();
}

void check_cuda(cudaError_t status, const char* where) {
  if (status == cudaSuccess) return;
  char message[512];
  std::snprintf(message, sizeof(message), "%s: %s", where,
                cudaGetErrorString(status));
  abort_world(message, 7101);
}

std::string uuid_string(const cudaUUID_t& uuid) {
  char text[64];
  const unsigned char* bytes =
      reinterpret_cast<const unsigned char*>(uuid.bytes);
  std::snprintf(text, sizeof(text),
                "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                "%02x%02x%02x%02x%02x%02x",
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
                bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
                bytes[12], bytes[13], bytes[14], bytes[15]);
  return text;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  MPI_Comm local_comm = MPI_COMM_NULL;
  if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                          MPI_INFO_NULL, &local_comm) != MPI_SUCCESS) {
    abort_world("MPI_Comm_split_type failed", 7102);
  }
  int local_rank = 0;
  int local_size = 0;
  MPI_Comm_rank(local_comm, &local_rank);
  MPI_Comm_size(local_comm, &local_size);

  int visible_devices = 0;
  check_cuda(cudaGetDeviceCount(&visible_devices), "cudaGetDeviceCount");
  if (visible_devices < 1) abort_world("no CUDA device is visible", 7103);

  int device = visible_devices == 1 ? 0 : local_rank;
  if (device >= visible_devices) {
    abort_world("node-local rank exceeds visible CUDA device count", 7104);
  }
  check_cuda(cudaSetDevice(device), "cudaSetDevice");

  cudaDeviceProp prop{};
  check_cuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  cudaUUID_t uuid = prop.uuid;

  char hostname[MPI_MAX_PROCESSOR_NAME]{};
  int hostname_length = 0;
  MPI_Get_processor_name(hostname, &hostname_length);
  hostname[hostname_length] = '\0';

  constexpr int kRecord = 512;
  char record[kRecord]{};
  const std::string uuid_text = uuid_string(uuid);
  const char* visible_env = std::getenv("CUDA_VISIBLE_DEVICES");
  if (visible_env == nullptr || visible_env[0] == '\0') visible_env = "UNSET";
  std::snprintf(record, sizeof(record),
                "rank=%d host=%s local_rank=%d local_size=%d "
                "CUDA_VISIBLE_DEVICES=%s visible=%d "
                "cuda_device=%d uuid=%s name=%s cc=%d.%d",
                rank, hostname, local_rank, local_size, visible_env,
                visible_devices, device, uuid_text.c_str(), prop.name,
                prop.major, prop.minor);

  std::vector<char> records;
  if (rank == 0) records.resize(static_cast<std::size_t>(size) * kRecord);
  MPI_Gather(record, kRecord, MPI_CHAR, records.data(), kRecord, MPI_CHAR, 0,
             MPI_COMM_WORLD);

  int mapping_ok = 1;
  if (rank == 0) {
    std::unordered_set<std::string> assignments;
    for (int i = 0; i < size; ++i) {
      const char* current = records.data() + static_cast<std::size_t>(i) * kRecord;
      std::printf("[RANK-GPU-MAP] %s\n", current);
      const char* host_begin = std::strstr(current, "host=");
      const char* uuid_begin = std::strstr(current, "uuid=");
      if (!host_begin || !uuid_begin) {
        mapping_ok = 0;
        continue;
      }
      std::string host_field(host_begin, std::strchr(host_begin, ' ') - host_begin);
      std::string uuid_field(uuid_begin, std::strchr(uuid_begin, ' ') - uuid_begin);
      if (!assignments.insert(host_field + "/" + uuid_field).second) mapping_ok = 0;
    }
  }
  MPI_Bcast(&mapping_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (!mapping_ok) abort_world("duplicate rank-to-GPU assignment detected", 7105);

  double host_send = static_cast<double>(rank + 1);
  double host_recv = -1.0;
  double* device_send = nullptr;
  double* device_recv = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_send), sizeof(double)),
             "cudaMalloc(send)");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_recv), sizeof(double)),
             "cudaMalloc(recv)");
  check_cuda(cudaMemcpy(device_send, &host_send, sizeof(double),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy(send)");

  const int mpi_status = MPI_Allreduce(device_send, device_recv, 1, MPI_DOUBLE,
                                       MPI_SUM, MPI_COMM_WORLD);
  if (mpi_status != MPI_SUCCESS) {
    char error[MPI_MAX_ERROR_STRING]{};
    int error_length = 0;
    MPI_Error_string(mpi_status, error, &error_length);
    abort_world(error, 7106);
  }
  check_cuda(cudaMemcpy(&host_recv, device_recv, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy(recv)");
  const double expected = 0.5 * static_cast<double>(size) * (size + 1.0);
  if (!std::isfinite(host_recv) || std::abs(host_recv - expected) > 1.0e-10) {
    abort_world("CUDA-aware MPI Allreduce returned the wrong value", 7107);
  }

  cudaFree(device_send);
  cudaFree(device_recv);
  MPI_Comm_free(&local_comm);
  if (rank == 0) {
    std::printf("[PASS] 1 rank / 1 GPU mapping\n");
    std::printf("[PASS] CUDA-aware MPI device-buffer test\n");
  }
  MPI_Finalize();
  return 0;
}
