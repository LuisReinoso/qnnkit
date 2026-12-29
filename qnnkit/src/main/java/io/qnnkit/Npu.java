package io.qnnkit;

import android.content.Context;
import android.content.pm.ApplicationInfo;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * Entry point for running models on the Qualcomm Hexagon NPU, offline, inside your
 * app process. No server, no NNAPI, no extra runtime: just the bundled QNN libs.
 *
 * <pre>{@code
 * if (Npu.isAvailable(ctx)) {
 *   QnnModel det = Npu.loadDlc(ctx, "detector.dlc", "detector_qairt"); // from assets/
 *   QnnModel rec = Npu.loadSo(ctx, "librecognizer.so", "recognizer");  // from jniLibs/
 *   float[] heat = det.run(input);
 * }
 * }</pre>
 *
 * The SoC is detected at runtime ({@link SocInfo}); on unknown Snapdragons the HTP
 * auto-detects the chip. The context binary is cached per model and rebuilt when the
 * model or the QNN runtime changes.
 */
public final class Npu {
  private Npu() {}

  /** Detected SoC (chip model, Qualcomm-or-not, QNN SoC id). */
  public static SocInfo soc() { return SocInfo.detect(); }

  /** True when this is a Qualcomm device and the QNN HTP runtime lib is bundled. */
  public static boolean isAvailable(Context c) {
    return SocInfo.detect().qualcomm && new File(libDir(c), "libQnnHtp.so").exists();
  }

  /** Device-create diagnostic string (also logged under logcat tag "qnnkit"). */
  public static String probe(Context c) {
    return QnnNative.probe(libDir(c), SocInfo.detect().qnnSocModel);
  }

  /**
   * Load a QAIRT DLC (qairt-converter output). {@code dlc} is either an assets/ file
   * name (copied to the cache dir) or an absolute file path. {@code graphName} is the
   * graph inside the DLC (visible in the "finalize=... graph=..." log line).
   */
  public static QnnModel loadDlc(Context c, String dlc, String graphName) {
    String path = resolve(c, dlc);
    return new QnnModel(libDir(c), path, true,
        cacheFor(c, graphName, path, isFile(dlc) ? null : "assets/" + dlc), graphName, SocInfo.detect().qnnSocModel);
  }

  /**
   * Load a QNN model .so (qnn-onnx-converter + qnn-model-lib-generator output) that
   * ships in the app's jniLibs, e.g. {@code "librecognizer.so"}.
   */
  public static QnnModel loadSo(Context c, String soFileName, String graphName) {
    String path = new File(libDir(c), soFileName).getAbsolutePath();
    return new QnnModel(libDir(c), path, false,
        cacheFor(c, graphName, path, "lib/arm64-v8a/" + soFileName), graphName, SocInfo.detect().qnnSocModel);
  }

  /**
   * Open a prebuilt context binary (compiled offline for this SoC with the bundled QAIRT
   * version) as a persistent, multi input/output session. Null if it cannot be loaded.
   */
  public static QnnSession openContext(Context c, File contextBinary) {
    return QnnSession.open(libDir(c), contextBinary, SocInfo.detect().qnnSocModel);
  }

  // --- helpers -------------------------------------------------------------

  private static String libDir(Context c) {
    return c.getApplicationInfo().nativeLibraryDir;
  }

  /**
   * Where the finalized context binary of a model lives. Retrained weights often leave the
   * file size unchanged, so packaged models are told apart by their checksum in the APK (free
   * to read, and stable across app updates that do not touch the model: finalizing can take
   * most of a minute) and the app's own files by their modified time.
   */
  private static String cacheFor(Context c, String graphName, String modelPath, String entry) {
    File model = new File(modelPath);
    // The native lib dir changes on every install, so packaged models go by entry name.
    String id = entry != null ? entry : modelPath;
    String prefix = "qnnkit_" + safe(graphName) + "_" + Integer.toHexString(id.hashCode()) + "_";
    String version = entry != null ? apkChecksum(c, entry) : Long.toHexString(model.lastModified());
    String name = prefix + model.length() + "_" + version
        + "_" + apkChecksum(c, "lib/arm64-v8a/libQnnHtp.so") + ".bin";
    // Binaries of previous versions of this same model are never read again.
    File[] old = c.getCacheDir().listFiles((dir, n) -> n.startsWith(prefix) && !n.equals(name));
    if (old != null) for (File f : old) f.delete();
    return new File(c.getCacheDir(), name).getAbsolutePath();
  }

  /** CRC of a file inside the installed APK(s); the install time if it is not in any. */
  private static String apkChecksum(Context c, String entry) {
    ApplicationInfo app = c.getApplicationInfo();
    List<String> apks = new ArrayList<>();
    apks.add(app.sourceDir);
    if (app.splitSourceDirs != null) apks.addAll(Arrays.asList(app.splitSourceDirs));
    for (String apk : apks) {
      try (ZipFile zip = new ZipFile(apk)) {
        ZipEntry e = zip.getEntry(entry);
        if (e != null) return Long.toHexString(e.getCrc());
      } catch (IOException e) {
        // Unreadable: fall through to the install time.
      }
    }
    return "t" + Long.toHexString(new File(app.sourceDir).lastModified());
  }

  private static boolean isFile(String name) {
    File f = new File(name);
    return f.isAbsolute() && f.exists();
  }

  /** Absolute path if {@code name} points at a file; otherwise copy the asset to
   *  the cache dir and return that (composeGraphsFromDlc needs a real file path). */
  private static String resolve(Context c, String name) {
    File direct = new File(name);
    if (direct.isAbsolute() && direct.exists()) return direct.getAbsolutePath();
    File dest = new File(c.getCacheDir(), "qnnkit_asset_" + safe(name));
    try (InputStream in = c.getAssets().open(name);
         OutputStream out = new FileOutputStream(dest)) {
      byte[] b = new byte[1 << 16]; int n;
      while ((n = in.read(b)) > 0) out.write(b, 0, n);
    } catch (Exception e) {
      // If it wasn't an asset, fall back to treating it as a path.
      return direct.getAbsolutePath();
    }
    return dest.getAbsolutePath();
  }

  private static String safe(String s) {
    return s == null ? "x" : s.replaceAll("[^A-Za-z0-9_.-]", "_");
  }
}
