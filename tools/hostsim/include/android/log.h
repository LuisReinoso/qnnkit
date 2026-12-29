// Host stand-in for the NDK's <android/log.h>: logs go to stderr.
#pragma once
#include <cstdarg>
#include <cstdio>
enum { ANDROID_LOG_INFO = 4, ANDROID_LOG_ERROR = 6 };
static inline int __android_log_print(int prio, const char* tag, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fprintf(stderr, "%c/%s: ", prio == ANDROID_LOG_ERROR ? 'E' : 'I', tag);
  int n = vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  va_end(ap);
  return n;
}
