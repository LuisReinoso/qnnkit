// qnnkit - reusable raw-QNN inference for Android (Qualcomm Hexagon NPU).
//
// JNI backing io.qnnkit.QnnNative:
//   probe(libDir, socModel)  -> a human-readable device-create diagnostic
//   open(...) / execute(handle, in) / close(handle)  -> a model kept on the NPU
//
// One code path serves both a QNN model .so (qnn-onnx-converter output) and a
// QAIRT DLC (qairt-converter output, loaded via libQnnModelDlc.so). Float graphs
// run on the HTP in FP16; the finalized graph is cached as a context binary so
// later runs skip the multi-second finalize. socModel == 0 lets the HTP detect
// the attached SoC (on-device); a non-zero value forces a specific SoC.

#include <jni.h>
#include <android/log.h>
#include <dlfcn.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>
#include <chrono>

#include "QNN/QnnInterface.h"
#include "QNN/QnnBackend.h"
#include "QNN/QnnContext.h"
#include "QNN/QnnDevice.h"
#include "QNN/QnnGraph.h"
#include "QNN/QnnLog.h"
#include "QNN/HTP/QnnHtpDevice.h"
#include "QNN/HTP/QnnHtpGraph.h"
#include "QNN/System/QnnSystemContext.h"

#include "qnn_runtime.hpp"

using namespace qnnkit;

typedef Qnn_ErrorHandle_t (*GetProvidersFn)(const QnnInterface_t***, uint32_t*);

// Signature of QnnModel_composeGraphsFromDlc (from libQnnModelDlc.so): dlcPath is
// arg 5, right after the graph-config array.
typedef qnn_wrapper_api::ModelError_t (*ComposeFromDlcFn)(
    Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE, Qnn_ContextHandle_t,
    const qnn_wrapper_api::GraphConfigInfo_t**, const char*, const uint32_t,
    qnn_wrapper_api::GraphInfo_t***, uint32_t*, bool, QnnLog_Callback_t, QnnLog_Level_t);

// Points the CDSP at the app's native lib dir (where the Hexagon skels live) and
// preloads the vendor FastRPC lib by full path with RTLD_GLOBAL - the app linker
// namespace won't resolve it by soname otherwise.
static void prepareDsp(const char* libdir) {
  setenv("ADSP_LIBRARY_PATH", libdir, 1);
  dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL);
}

// Builds the device config: always request an unsigned process domain (no OEM
// signing needed); add a fixed SoC only when socModel != 0.
static void deviceConfigs(int socModel,
                          QnnHtpDevice_CustomConfig_t& soc, QnnHtpDevice_CustomConfig_t& pd,
                          QnnDevice_Config_t& cSoc, QnnDevice_Config_t& cPd,
                          std::vector<const QnnDevice_Config_t*>& out) {
  pd.option = QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD;
  pd.useSignedProcessDomain.deviceId = 0;
  pd.useSignedProcessDomain.useSignedProcessDomain = false;
  cPd.option = QNN_DEVICE_CONFIG_OPTION_CUSTOM; cPd.customConfig = &pd;
  if (socModel > 0) {
    soc.option = QNN_HTP_DEVICE_CONFIG_OPTION_SOC; soc.socModel = (uint32_t)socModel;
    cSoc.option = QNN_DEVICE_CONFIG_OPTION_CUSTOM; cSoc.customConfig = &soc;
    out.push_back(&cSoc);
  }
  out.push_back(&cPd);
  out.push_back(nullptr);
}

// ---------------------------------------------------------------------------
// probe: prove the HTP/NPU device can be created inside the app process.
// ---------------------------------------------------------------------------
extern "C" JNIEXPORT jstring JNICALL
Java_io_qnnkit_QnnNative_probe(JNIEnv* env, jclass, jstring jlibdir, jint jsoc) {
  const char* libdir = env->GetStringUTFChars(jlibdir, nullptr);
  int socModel = (int)jsoc;
  std::string r;

  prepareDsp(libdir);
  r += std::string("ADSP_LIBRARY_PATH=") + libdir + "\n";
  const char* cdspPaths[] = {
    "/vendor/lib64/libcdsprpc.so", "/system/lib64/libcdsprpc.so", "/vendor/lib64/libadsprpc.so" };
  for (const char* p : cdspPaths) {
    void* c = dlopen(p, RTLD_NOW | RTLD_GLOBAL);
    r += std::string("preload ") + p + (c ? " OK\n" : (std::string(" FAIL: ") + dlerror() + "\n"));
  }

  void* h = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
  if (!h) { r += std::string("dlopen libQnnHtp.so FAILED: ") + dlerror() + "\n";
            env->ReleaseStringUTFChars(jlibdir, libdir); return env->NewStringUTF(r.c_str()); }
  r += "dlopen libQnnHtp.so OK\n";

  auto getProviders = (GetProvidersFn) dlsym(h, "QnnInterface_getProviders");
  if (!getProviders) { r += "dlsym getProviders FAILED\n";
                       env->ReleaseStringUTFChars(jlibdir, libdir); return env->NewStringUTF(r.c_str()); }

  const QnnInterface_t** providers = nullptr; uint32_t num = 0;
  Qnn_ErrorHandle_t err = getProviders(&providers, &num);
  r += "getProviders err=" + std::to_string((long long)err) + " num=" + std::to_string(num) + "\n";
  if (err != QNN_SUCCESS || num == 0 || !providers) {
    env->ReleaseStringUTFChars(jlibdir, libdir); return env->NewStringUTF(r.c_str()); }

  QNN_INTERFACE_VER_TYPE iface = providers[0]->QNN_INTERFACE_VER_NAME;
  Qnn_LogHandle_t logH = nullptr; iface.logCreate(qnnLog, QNN_LOG_LEVEL_INFO, &logH);
  Qnn_BackendHandle_t beH = nullptr;
  err = iface.backendCreate(logH, nullptr, &beH);
  r += "backendCreate err=" + std::to_string((long long)err) + "\n";
  if (err != QNN_SUCCESS) { env->ReleaseStringUTFChars(jlibdir, libdir); return env->NewStringUTF(r.c_str()); }

  QnnHtpDevice_CustomConfig_t soc{}, pd{}; QnnDevice_Config_t cSoc{}, cPd{};
  std::vector<const QnnDevice_Config_t*> cfgs;
  deviceConfigs(socModel, soc, pd, cSoc, cPd, cfgs);
  r += std::string("socModel=") + std::to_string(socModel) + (socModel > 0 ? "\n" : " (auto)\n");

  Qnn_DeviceHandle_t devH = nullptr;
  err = iface.deviceCreate(logH, cfgs.data(), &devH);
  r += "deviceCreate err=" + std::to_string((long long)err) +
       (err == QNN_SUCCESS ? "  <<< NPU DEVICE OK" : "  <<< DEVICE FAIL") + "\n";

  if (err == QNN_SUCCESS && iface.deviceFree) iface.deviceFree(devH);
  if (iface.backendFree) iface.backendFree(beH);
  if (iface.logFree) iface.logFree(logH);
  env->ReleaseStringUTFChars(jlibdir, libdir);
  __android_log_print(ANDROID_LOG_INFO, TAG, "%s", r.c_str());
  return env->NewStringUTF(r.c_str());
}

// ---------------------------------------------------------------------------
// Models: load the graph (.so or DLC), finalized in FP16 and cached as a context binary,
// and keep it on the NPU until closed.
// ---------------------------------------------------------------------------
static bool writeCache(Runtime* rt, Graph* g, const std::string& path) {
  auto& itf = rt->qfp.qnnInterface;
  Qnn_ContextBinarySize_t size = 0, written = 0;
  if (itf.contextGetBinarySize(g->context, &size) != QNN_SUCCESS || size == 0) return false;
  std::vector<uint8_t> buf(size);
  if (itf.contextGetBinary(g->context, buf.data(), size, &written) != QNN_SUCCESS) return false;
  // Rename into place, so an interrupted write never leaves a truncated cache.
  std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) return false;
  bool ok = fwrite(buf.data(), 1, written, f) == written;
  ok = fclose(f) == 0 && ok;
  if (ok && rename(tmp.c_str(), path.c_str()) == 0) return true;
  remove(tmp.c_str());
  return false;
}

// Composes and finalizes the graph from its model library.
static bool composeModel(Runtime* rt, const char* libdir, const char* modelPath, bool isDlc,
                         const char* graphName, Graph* g) {
  auto& itf = rt->qfp.qnnInterface;
  // A DLC goes through the shared DLC loader; a .so is itself the model library.
  std::string lib = isDlc ? std::string(libdir) + "/libQnnModelDlc.so" : std::string(modelPath);
  void* h = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) { fail("dlopen %s: %s", lib.c_str(), dlerror()); return false; }
  void* compose = dlsym(h, isDlc ? "QnnModel_composeGraphsFromDlc" : "QnnModel_composeGraphs");
  if (!compose) { fail("no compose function in %s", lib.c_str()); return false; }

  Qnn_ErrorHandle_t e = itf.contextCreate(rt->backend, rt->device, nullptr, &g->context);
  if (e != QNN_SUCCESS) { fail("contextCreate failed (err %llu)", (unsigned long long)e); return false; }

  QnnHtpGraph_CustomConfig_t hp{}; hp.option = QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION; hp.precision = QNN_PRECISION_FLOAT16;
  QnnGraph_Config_t g0{}; g0.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM; g0.customConfig = &hp;
  QnnHtpGraph_CustomConfig_t ho{}; ho.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
  ho.optimizationOption.type = QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG; ho.optimizationOption.floatValue = 3;
  QnnGraph_Config_t g1{}; g1.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM; g1.customConfig = &ho;
  const QnnGraph_Config_t* gc[] = { &g0, &g1, nullptr };
  qnn_wrapper_api::GraphConfigInfo_t gci{}; gci.graphName = (char*)graphName; gci.graphConfigs = gc;
  const qnn_wrapper_api::GraphConfigInfo_t* gcis[] = { &gci, nullptr };

  qnn_wrapper_api::ModelError_t me = isDlc
      ? ((ComposeFromDlcFn)compose)(rt->backend, itf, g->context, gcis, modelPath, 1, &g->graphs,
                                    &g->numGraphs, false, qnnLog, QNN_LOG_LEVEL_ERROR)
      : ((sample_app::ComposeGraphsFnHandleType_t)compose)(rt->backend, itf, g->context, gcis, 1, &g->graphs,
                                    &g->numGraphs, false, qnnLog, QNN_LOG_LEVEL_ERROR);
  if (me != qnn_wrapper_api::MODEL_NO_ERROR || g->numGraphs == 0) {
    fail("composing %s failed (err %d)", modelPath, (int)me);
    return false;
  }
  e = itf.graphFinalize(g->info().graph, nullptr, nullptr);
  LOGI("finalize=%lld graph=%s", (long long)e, g->info().graphName);
  if (e != QNN_SUCCESS) { fail("graphFinalize failed (err %llu)", (unsigned long long)e); return false; }
  return true;
}

static double msSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

extern "C" JNIEXPORT jlong JNICALL
Java_io_qnnkit_QnnNative_open(JNIEnv* env, jclass, jstring jlibdir, jstring jmodel, jboolean jIsDlc,
                              jstring jcache, jstring jgraph, jint socModel) {
  auto str = [env](jstring j) {
    const char* c = env->GetStringUTFChars(j, nullptr);
    std::string s(c);
    env->ReleaseStringUTFChars(j, c);
    return s;
  };
  std::string libdir = str(jlibdir), model = str(jmodel), cache = str(jcache), graph = str(jgraph);
  auto t0 = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(gLock);
  gLastError.clear();
  Runtime* rt = acquireRuntime(libdir.c_str(), (int)socModel);
  if (!rt) return 0;
  auto* g = new Graph();
  bool cached = access(cache.c_str(), R_OK) == 0 && loadContextBinary(rt, cache.c_str(), g);
  bool ok = cached;
  if (!cached) {
    gLastError.clear();  // an unusable cache is not an error: rebuild it
    ok = composeModel(rt, libdir.c_str(), model.c_str(), jIsDlc == JNI_TRUE, graph.c_str(), g);
    if (ok && !writeCache(rt, g, cache)) LOGE("could not write cache %s", cache.c_str());
  }
  ok = ok && setupGraphTensors(g);
  if (ok && (g->info().numInputTensors == 0 || g->info().numOutputTensors == 0 ||
             QNN_TENSOR_GET_DATA_TYPE(&g->inputs[0]) != QNN_DATATYPE_FLOAT_32 ||
             QNN_TENSOR_GET_DATA_TYPE(&g->outputs[0]) != QNN_DATATYPE_FLOAT_32)) {
    fail("QnnModel needs float32 input and output: %s", graph.c_str());
    ok = false;
  }
  if (!ok) {
    freeGraph(rt, g);
    delete g;
    releaseRuntime();
    return 0;
  }
  LOGI("open[%s] cached=%d (%.1f ms)", graph.c_str(), cached ? 1 : 0, msSince(t0));
  return reinterpret_cast<jlong>(g);
}

extern "C" JNIEXPORT jint JNICALL
Java_io_qnnkit_QnnNative_inputLength(JNIEnv*, jclass, jlong h) {
  auto* g = reinterpret_cast<Graph*>(h);
  return (jint)(QNN_TENSOR_GET_CLIENT_BUF(&g->inputs[0]).dataSize / sizeof(float));
}

// The caller (QnnModel) checks that the input has inputLength() floats.
extern "C" JNIEXPORT jfloatArray JNICALL
Java_io_qnnkit_QnnNative_execute(JNIEnv* env, jclass, jlong h, jfloatArray jinput) {
  auto* g = reinterpret_cast<Graph*>(h);
  env->GetFloatArrayRegion(jinput, 0, env->GetArrayLength(jinput),
                           (jfloat*)QNN_TENSOR_GET_CLIENT_BUF(&g->inputs[0]).data);
  auto t0 = std::chrono::steady_clock::now();
  Qnn_ErrorHandle_t e = executeGraph(gRt, g);
  LOGI("run[%s] execute=%lld (%.1f ms)", g->info().graphName, (long long)e, msSince(t0));
  if (e != QNN_SUCCESS) return nullptr;
  auto out = QNN_TENSOR_GET_CLIENT_BUF(&g->outputs[0]);
  jsize n = (jsize)(out.dataSize / sizeof(float));
  jfloatArray result = env->NewFloatArray(n);
  if (result) env->SetFloatArrayRegion(result, 0, n, (const jfloat*)out.data);
  return result;
}

extern "C" JNIEXPORT void JNICALL
Java_io_qnnkit_QnnNative_close(JNIEnv*, jclass, jlong h) {
  std::lock_guard<std::mutex> lock(gLock);
  auto* g = reinterpret_cast<Graph*>(h);
  freeGraph(gRt, g);
  delete g;
  releaseRuntime();
}
