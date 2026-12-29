// qnnkit - persistent sessions over prebuilt QNN context binaries.
//
// JNI backing io.qnnkit.QnnSession. A session loads a context binary compiled offline for
// the target SoC (e.g. with qnn-context-binary-generator) and keeps it on the NPU, so
// repeated calls only pay for graphExecute. Graphs may have any number of inputs and outputs of any
// data type: each tensor's client buffer is exposed to Java as a direct ByteBuffer, so data
// moves without extra copies.
//
// The runtime (backend + device + power vote) is shared with QnnModel; see qnn_runtime.hpp.

#include <jni.h>
#include <vector>

#include "qnn_runtime.hpp"

using namespace qnnkit;

namespace {

Graph* fromHandle(jlong h) { return reinterpret_cast<Graph*>(h); }

const Qnn_Tensor_t& tensorAt(Graph* s, bool output, int i) {
  return output ? s->outputs[i] : s->inputs[i];
}

uint32_t tensorCount(Graph* s, bool output) {
  return output ? s->info().numOutputTensors : s->info().numInputTensors;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_io_qnnkit_QnnSession_nativeOpen(JNIEnv* env, jclass, jstring jlibdir, jstring jpath, jint socModel) {
  const char* libdir = env->GetStringUTFChars(jlibdir, nullptr);
  const char* path = env->GetStringUTFChars(jpath, nullptr);
  Graph* s = nullptr;
  {
    std::lock_guard<std::mutex> lock(gLock);
    gLastError.clear();
    if (Runtime* rt = acquireRuntime(libdir, socModel)) {
      s = new Graph();
      if (loadContextBinary(rt, path, s) && setupGraphTensors(s)) {
        LOGI("session: opened %s graph=%s in=%u out=%u", path, s->info().graphName,
             tensorCount(s, false), tensorCount(s, true));
      } else {
        if (gLastError.empty()) fail("tensor setup failed for %s", path);
        freeGraph(rt, s);
        delete s;
        s = nullptr;
        releaseRuntime();
      }
    }
  }
  env->ReleaseStringUTFChars(jpath, path);
  env->ReleaseStringUTFChars(jlibdir, libdir);
  return reinterpret_cast<jlong>(s);
}

extern "C" JNIEXPORT jstring JNICALL
Java_io_qnnkit_QnnSession_nativeLastError(JNIEnv* env, jclass) {
  std::lock_guard<std::mutex> lock(gLock);
  return env->NewStringUTF(gLastError.c_str());
}

extern "C" JNIEXPORT jint JNICALL
Java_io_qnnkit_QnnSession_nativeCount(JNIEnv*, jclass, jlong h, jboolean output) {
  return (jint)tensorCount(fromHandle(h), output == JNI_TRUE);
}

extern "C" JNIEXPORT jstring JNICALL
Java_io_qnnkit_QnnSession_nativeName(JNIEnv* env, jclass, jlong h, jboolean output, jint i) {
  return env->NewStringUTF(QNN_TENSOR_GET_NAME(tensorAt(fromHandle(h), output == JNI_TRUE, i)));
}

extern "C" JNIEXPORT jintArray JNICALL
Java_io_qnnkit_QnnSession_nativeDims(JNIEnv* env, jclass, jlong h, jboolean output, jint i) {
  const Qnn_Tensor_t& t = tensorAt(fromHandle(h), output == JNI_TRUE, i);
  uint32_t rank = QNN_TENSOR_GET_RANK(t);
  jintArray dims = env->NewIntArray((jsize)rank);
  std::vector<jint> v(rank);
  for (uint32_t k = 0; k < rank; k++) v[k] = (jint)QNN_TENSOR_GET_DIMENSIONS(t)[k];
  env->SetIntArrayRegion(dims, 0, (jsize)rank, v.data());
  return dims;
}

extern "C" JNIEXPORT jint JNICALL
Java_io_qnnkit_QnnSession_nativeDataType(JNIEnv*, jclass, jlong h, jboolean output, jint i) {
  return (jint)QNN_TENSOR_GET_DATA_TYPE(tensorAt(fromHandle(h), output == JNI_TRUE, i));
}

extern "C" JNIEXPORT jobject JNICALL
Java_io_qnnkit_QnnSession_nativeBuffer(JNIEnv* env, jclass, jlong h, jboolean output, jint i) {
  Qnn_ClientBuffer_t b = QNN_TENSOR_GET_CLIENT_BUF(tensorAt(fromHandle(h), output == JNI_TRUE, i));
  return env->NewDirectByteBuffer(b.data, (jlong)b.dataSize);
}

extern "C" JNIEXPORT jint JNICALL
Java_io_qnnkit_QnnSession_nativeExecute(JNIEnv*, jclass, jlong h) {
  return (jint)executeGraph(gRt, fromHandle(h));
}

extern "C" JNIEXPORT void JNICALL
Java_io_qnnkit_QnnSession_nativeClose(JNIEnv*, jclass, jlong h) {
  std::lock_guard<std::mutex> lock(gLock);
  Graph* s = fromHandle(h);
  if (!s) return;
  freeGraph(gRt, s);
  delete s;
  releaseRuntime();
}

extern "C" JNIEXPORT jboolean JNICALL
Java_io_qnnkit_QnnSession_nativeSetBurst(JNIEnv*, jclass, jboolean burst) {
  std::lock_guard<std::mutex> lock(gLock);
  return (gRt && setPower(gRt, burst == JNI_TRUE)) ? JNI_TRUE : JNI_FALSE;
}
