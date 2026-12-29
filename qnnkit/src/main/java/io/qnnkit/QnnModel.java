package io.qnnkit;

import java.io.Closeable;

/**
 * A model for the NPU. Obtain one via {@link Npu#loadDlc} or {@link Npu#loadSo}.
 *
 * <p>On its own, each {@link #run} loads the model, executes it and frees the NPU again, so
 * there is nothing to close. To run it several times in a row, {@link #open} it first: the
 * model then stays loaded until {@link #close}, and each run only executes.
 *
 * <pre>{@code
 * try (QnnModel rec = Npu.loadSo(ctx, "librecognizer.so", "recognizer").open()) {
 *   for (float[] line : lines) use(rec.run(line));
 * }
 * }</pre>
 *
 * The very first load also composes and finalizes the graph (seconds); the result is cached
 * as a context binary. Calls are serialized: {@link #close} waits for a run in progress.
 */
public final class QnnModel implements Closeable {
  private final String libDir;
  private final String modelPath;
  private final boolean isDlc;
  private final String cachePath;
  private final String graphName;
  private final int socModel;
  private long handle;

  QnnModel(String libDir, String modelPath, boolean isDlc,
           String cachePath, String graphName, int socModel) {
    this.libDir = libDir;
    this.modelPath = modelPath;
    this.isDlc = isDlc;
    this.cachePath = cachePath;
    this.graphName = graphName;
    this.socModel = socModel;
  }

  /**
   * Keeps the model loaded on the NPU until {@link #close}. If it cannot be loaded,
   * {@link #isOpen} stays false and {@link #run} tries again on each call.
   */
  public synchronized QnnModel open() {
    if (handle == 0) handle = load();
    return this;
  }

  public synchronized boolean isOpen() { return handle != 0; }

  /**
   * Runs one forward pass. The input is copied into the graph's first input tensor
   * (row-major, in the layout the graph expects); the first output tensor's floats
   * are returned. Returns null if inference failed (see logcat tag "qnnkit").
   *
   * @throws IllegalArgumentException if the input does not have the size the graph expects
   */
  public synchronized float[] run(float[] input) {
    if (handle != 0) return execute(handle, input);
    long h = load();
    if (h == 0) return null;
    try {
      return execute(h, input);
    } finally {
      QnnNative.close(h);
    }
  }

  /** Frees the NPU. The model can still be used, or opened again, afterwards. */
  @Override public synchronized void close() {
    if (handle != 0) {
      QnnNative.close(handle);
      handle = 0;
    }
  }

  public String graphName() { return graphName; }

  private long load() {
    return QnnNative.open(libDir, modelPath, isDlc, cachePath, graphName, socModel);
  }

  private float[] execute(long h, float[] input) {
    int expected = QnnNative.inputLength(h);
    if (input.length != expected)
      throw new IllegalArgumentException(
          graphName + " expects " + expected + " input floats, got " + input.length);
    return QnnNative.execute(h, input);
  }
}
