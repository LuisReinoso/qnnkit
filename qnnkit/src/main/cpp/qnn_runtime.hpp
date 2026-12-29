// Process-wide QNN runtime (backend + device + log + power vote) plus the helpers that
// qnn_jni.cpp and qnn_session.cpp share: loading context binaries and client-side tensors.
#pragma once

#include <android/log.h>
#include <cstdarg>
#include <cstdint>
#include <mutex>
#include <string>

#include "QNN/QnnInterface.h"
#include "QNN/HTP/QnnHtpDevice.h"
#include "QNN/HTP/QnnHtpPerfInfrastructure.h"

#include "SampleApp.hpp"
#include "Utils/IOTensor.hpp"
#include "WrapperUtils/QnnWrapperUtils.hpp"
#include "QnnTypeMacros.hpp"

#define TAG "qnnkit"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace qnnkit {

using namespace qnn::tools;

struct Runtime {
  sample_app::QnnFunctionPointers qfp{};
  void* backendLib = nullptr;
  Qnn_LogHandle_t log = nullptr;
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;
  QnnHtpDevice_PerfInfrastructure_t* perf = nullptr;
  uint32_t powerId = 0;
  bool hasPower = false;
  int sessions = 0;
};

// Guards the runtime and gLastError. Hold it to acquire/release and to load or free graphs.
extern std::mutex gLock;
extern Runtime* gRt;
extern std::string gLastError;  // why the last open failed, for QnnSession.lastError()

void qnnLog(const char* fmt, QnnLog_Level_t, uint64_t, va_list ap);
void fail(const char* fmt, ...);

// One runtime is shared by every open model and session: created with the first, freed with
// the last. Null (see gLastError) if the NPU cannot be reached.
Runtime* acquireRuntime(const char* libdir, int socModel);
void releaseRuntime();
bool setPower(Runtime* rt, bool burst);

// A graph on the NPU with its client-side tensors.
struct Graph {
  Qnn_ContextHandle_t context = nullptr;
  qnn_wrapper_api::GraphInfo_t** graphs = nullptr;
  uint32_t numGraphs = 0;
  Qnn_Tensor_t* inputs = nullptr;
  Qnn_Tensor_t* outputs = nullptr;
  iotensor::IOTensor io;

  qnn_wrapper_api::GraphInfo_t& info() const { return *graphs[0]; }
};

// Loads a context binary and retrieves its first graph. On failure g is left empty.
bool loadContextBinary(Runtime* rt, const char* path, Graph* g);
// Allocates the client buffers of the graph's inputs and outputs.
bool setupGraphTensors(Graph* g);
Qnn_ErrorHandle_t executeGraph(Runtime* rt, Graph* g);
// Frees everything g holds, whatever state it is in, and leaves it empty.
void freeGraph(Runtime* rt, Graph* g);

}  // namespace qnnkit
