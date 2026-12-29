package android.util;
public final class Log {
  public static int e(String tag, String msg) { System.err.println("E/" + tag + ": " + msg); return 0; }
}
