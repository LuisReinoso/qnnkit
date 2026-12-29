// qnnkit - shared QNN runtime, context binary loading and tensor setup.

#include "qnn_runtime.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "Utils/DynamicLoadUtil.hpp"
#include "Utils/QnnSampleAppUtils.hpp"

namespace qnnkit {

std::mutex gLock;
Runtime* gRt = nullptr;
std::string gLastError;

void qnnLog(const char* fmt, QnnLog_Level_t, uint64_t, va_list ap) {
  char b[1024];
  vsnprintf(b, sizeof(b), fmt, ap);
  __android_log_print(ANDROID_LOG_INFO, "QnnLib", "%s", b);
}

void fail(const char* fmt, ...) {
  char b[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof(b), fmt, ap);
  va_end(ap);
  gLastError = b;
  LOGE("%s", b);
}

// Unsigned process domain (no OEM signature needed),
// plus an explicit SoC when known.
static bool createDevice(Runtime* rt, int socModel) {
  QnnHtpDevice_CustomConfig_t soc{}, pd{};
  QnnDevice_Config_t cSoc{}, cPd{};
  std::vector<const QnnDevice_Config_t*> cfgs;
  pd.option = QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD;
  pd.useSignedProcessDomain.deviceId = 0;
  pd.useSignedProcessDomain.useSignedProcessDomain = false;
  cPd.option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
  cPd.customConfig = &pd;
  if (socModel > 0) {
    soc.option = QNN_HTP_DEVICE_CONFIG_OPTION_SOC;
    soc.socModel = (uint32_t)socModel;
    cSoc.option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
    cSoc.customConfig = &soc;
    cfgs.push_back(&cSoc);
  }
  cfgs.push_back(&cPd);
  cfgs.push_back(nullptr);
  return rt->qfp.qnnInterface.deviceCreate(rt->log, cfgs.data(), &rt->device) == QNN_SUCCESS;
}

static void freeRuntime(Runtime* rt) {
  auto& itf = rt->qfp.qnnInterface;
  if (rt->hasPower && rt->perf) rt->perf->destroyPowerConfigId(rt->powerId);
  if (rt->device && itf.deviceFree) itf.deviceFree(rt->device);
  if (rt->backend && itf.backendFree) itf.backendFree(rt->backend);
  if (rt->log && itf.logFree) itf.logFree(rt->log);
  delete rt;
}

Runtime* acquireRuntime(const char* libdir, int socModel) {
  if (gRt) {
    gRt->sessions++;
    return gRt;
  }
  setenv("ADSP_LIBRARY_PATH", libdir, 1);
  // The app linker namespace won't resolve the vendor FastRPC lib by soname.
  dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL);

  auto* rt = new Runtime();
  std::string dir(libdir);
  if (dynamicloadutil::getQnnFunctionPointers(dir + "/libQnnHtp.so", "", &rt->qfp, &rt->backendLib, false, nullptr)
          != dynamicloadutil::StatusCode::SUCCESS ||
      dynamicloadutil::getQnnSystemFunctionPointers(dir + "/libQnnSystem.so", &rt->qfp)
          != dynamicloadutil::StatusCode::SUCCESS) {
    fail("loading libQnnHtp/libQnnSystem failed");
    delete rt;
    return nullptr;
  }
  auto& itf = rt->qfp.qnnInterface;
  itf.logCreate(qnnLog, QNN_LOG_LEVEL_ERROR, &rt->log);
  if (itf.backendCreate(rt->log, nullptr, &rt->backend) != QNN_SUCCESS || !createDevice(rt, socModel)) {
    fail("backend/device create failed");
    freeRuntime(rt);
    return nullptr;
  }
  QnnDevice_Infrastructure_t infra = nullptr;
  if (itf.deviceGetInfrastructure && itf.deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
    auto* htp = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
    if (htp->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
      rt->perf = &htp->perfInfra;
      rt->hasPower = rt->perf->createPowerConfigId(0, 0, &rt->powerId) == QNN_SUCCESS;
    }
  }
  rt->sessions = 1;
  gRt = rt;
  return rt;
}

void releaseRuntime() {
  if (gRt && --gRt->sessions == 0) {
    freeRuntime(gRt);
    gRt = nullptr;
  }
}

// Burst while work is pending (DCVS off, max voltage corners, short sleep latency);
// otherwise hand the clocks back to DCVS so an idle keyboard does not drain the battery.
bool setPower(Runtime* rt, bool burst) {
  if (!rt->hasPower) return false;
  QnnHtpPerfInfrastructure_PowerConfig_t dcvs;
  memset(&dcvs, 0, sizeof(dcvs));
  dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
  auto& d = dcvs.dcvsV3Config;
  d.contextId = rt->powerId;
  d.setDcvsEnable = 1;
  d.dcvsEnable = burst ? 0 : 1;
  d.powerMode = burst ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE
                      : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
  d.setSleepLatency = 1;
  d.sleepLatency = burst ? 40 : 1000;
  d.setSleepDisable = 1;
  d.sleepDisable = burst ? 1 : 0;
  d.setBusParams = 1;
  d.setCoreParams = 1;
  auto hi = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  auto lo = DCVS_VOLTAGE_VCORNER_SVS;
  d.busVoltageCornerMin = burst ? hi : lo;
  d.busVoltageCornerTarget = burst ? hi : lo;
  d.busVoltageCornerMax = hi;
  d.coreVoltageCornerMin = burst ? hi : lo;
  d.coreVoltageCornerTarget = burst ? hi : lo;
  d.coreVoltageCornerMax = hi;

  QnnHtpPerfInfrastructure_PowerConfig_t rpc;
  memset(&rpc, 0, sizeof(rpc));
  rpc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
  rpc.rpcPollingTimeConfig = burst ? 9999 : 0;

  const QnnHtpPerfInfrastructure_PowerConfig_t* cfg[] = {&dcvs, &rpc, nullptr};
  return rt->perf->setPowerConfig(rt->powerId, cfg) == QNN_SUCCESS;
}

static size_t dataTypeSize(Qnn_DataType_t t) {
  switch (t) {
    case QNN_DATATYPE_INT_8: case QNN_DATATYPE_UINT_8: case QNN_DATATYPE_BOOL_8:
    case QNN_DATATYPE_SFIXED_POINT_8: case QNN_DATATYPE_UFIXED_POINT_8:
      return 1;
    case QNN_DATATYPE_INT_16: case QNN_DATATYPE_UINT_16: case QNN_DATATYPE_FLOAT_16:
    case QNN_DATATYPE_SFIXED_POINT_16: case QNN_DATATYPE_UFIXED_POINT_16:
      return 2;
    case QNN_DATATYPE_INT_32: case QNN_DATATYPE_UINT_32: case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_SFIXED_POINT_32: case QNN_DATATYPE_UFIXED_POINT_32:
      return 4;
    case QNN_DATATYPE_INT_64: case QNN_DATATYPE_UINT_64: case QNN_DATATYPE_FLOAT_64:
      return 8;
    default:
      return 0;
  }
}

// Client-side tensors for a retrieved graph: a deep copy of each tensor's info plus a zeroed
// RAW buffer sized from its dims and data type. Replaces SampleApp's IOTensor setup, whose
// allocator has no fp16 case (AI Hub exports fp16 I/O); teardown still goes through IOTensor,
// which frees with free() exactly what is allocated here.
static bool setupTensors(Qnn_Tensor_t** out, uint32_t count, const Qnn_Tensor_t* wrappers) {
  *out = static_cast<Qnn_Tensor_t*>(calloc(count ? count : 1, sizeof(Qnn_Tensor_t)));
  if (!*out) return false;
  for (uint32_t i = 0; i < count; i++) {
    Qnn_Tensor_t* t = *out + i;
    *t = QNN_TENSOR_INIT;
    if (!sample_app::deepCopyQnnTensorInfo(t, &wrappers[i])) return false;
    QNN_TENSOR_SET_MEM_TYPE(t, QNN_TENSORMEMTYPE_RAW);
    size_t bytes = dataTypeSize(QNN_TENSOR_GET_DATA_TYPE(t));
    if (bytes == 0) {
      fail("tensor %s has unsupported data type 0x%x", QNN_TENSOR_GET_NAME(t),
           (unsigned)QNN_TENSOR_GET_DATA_TYPE(t));
      return false;
    }
    for (uint32_t d = 0; d < QNN_TENSOR_GET_RANK(t); d++) bytes *= QNN_TENSOR_GET_DIMENSIONS(t)[d];
    Qnn_ClientBuffer_t buf = QNN_CLIENT_BUFFER_INIT;
    buf.data = calloc(1, bytes);
    buf.dataSize = (uint32_t)bytes;
    QNN_TENSOR_SET_CLIENT_BUF(t, buf);
    if (!buf.data) return false;
  }
  return true;
}

bool loadContextBinary(Runtime* rt, const char* path, Graph* g) {
  int fd = open(path, O_RDONLY);
  struct stat st{};
  if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) {
    fail("cannot read %s", path);
    if (fd >= 0) close(fd);
    return false;
  }
  size_t size = (size_t)st.st_size;
  // Map instead of reading: context binaries are hundreds of MB and only needed until created.
  void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map == MAP_FAILED) {
    fail("cannot map %s", path);
    return false;
  }
  auto& sysItf = rt->qfp.qnnSystemInterface;
  auto& itf = rt->qfp.qnnInterface;
  QnnSystemContext_Handle_t sys = nullptr;
  const QnnSystemContext_BinaryInfo_t* info = nullptr;
  Qnn_ContextBinarySize_t infoSize = 0;
  Qnn_ErrorHandle_t e = QNN_SUCCESS;
  const char* step = nullptr;
  if (sysItf.systemContextCreate(&sys) != QNN_SUCCESS) step = "systemContextCreate";
  else if ((e = sysItf.systemContextGetBinaryInfo(sys, map, size, &info, &infoSize)) != QNN_SUCCESS) step = "getBinaryInfo";
  else if (!sample_app::copyMetadataToGraphsInfo(info, g->graphs, g->numGraphs) || g->numGraphs == 0) step = "copyMetadata";
  else if ((e = itf.contextCreateFromBinary(rt->backend, rt->device, nullptr, map, size, &g->context, nullptr)) != QNN_SUCCESS) step = "contextCreateFromBinary";
  else if ((e = itf.graphRetrieve(g->context, g->info().graphName, &g->info().graph)) != QNN_SUCCESS) step = "graphRetrieve";
  if (step) {
    fail("%s failed (err %llu) for %s (%zu bytes)", step, (unsigned long long)e, path, size);
    freeGraph(rt, g);
  }
  if (sys) sysItf.systemContextFree(sys);
  munmap(map, size);
  return step == nullptr;
}

bool setupGraphTensors(Graph* g) {
  auto& i = g->info();
  return setupTensors(&g->inputs, i.numInputTensors, i.inputTensors) &&
         setupTensors(&g->outputs, i.numOutputTensors, i.outputTensors);
}

Qnn_ErrorHandle_t executeGraph(Runtime* rt, Graph* g) {
  auto& i = g->info();
  return rt->qfp.qnnInterface.graphExecute(i.graph, g->inputs, i.numInputTensors, g->outputs,
                                           i.numOutputTensors, nullptr, nullptr);
}

void freeGraph(Runtime* rt, Graph* g) {
  if (g->graphs && g->numGraphs)
    g->io.tearDownInputAndOutputTensors(g->inputs, g->outputs, g->info().numInputTensors,
                                        g->info().numOutputTensors);
  g->inputs = g->outputs = nullptr;
  // The context holds the graph's NPU memory: leaking it makes later loads fail with 6001.
  if (g->context) rt->qfp.qnnInterface.contextFree(g->context, nullptr);
  g->context = nullptr;
  if (g->graphs && g->numGraphs) qnn_wrapper_api::freeGraphsInfo(&g->graphs, g->numGraphs);
  g->graphs = nullptr;
  g->numGraphs = 0;
}

}  // namespace qnnkit
