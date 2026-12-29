package io.qnnkit;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Random;

/**
 * Runs qnnkit on a PC against QAIRT's x86 HTP simulator. Checks results and lifecycle, not
 * speed. Usage: HostSimTest &lt;work dir&gt; [big.dlc graph input.raw expected.raw]
 */
public final class HostSimTest {
  private static final int IN = 64, OUT = 32;
  private static final double TOL = 0.02;  // fp16 on the HTP
  private static Path work;

  interface Body { void run() throws Exception; }

  private static int failures;

  private static void test(String name, Body body) {
    try {
      body.run();
      System.out.println("PASS " + name);
    } catch (Throwable t) {
      failures++;
      System.out.println("FAIL " + name + ": " + t);
    }
  }

  private static void check(boolean ok, String what) {
    if (!ok) throw new AssertionError(what);
  }

  private static float[] floats(Path p) throws Exception {
    FloatBuffer b = ByteBuffer.wrap(Files.readAllBytes(p)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
    float[] r = new float[b.remaining()];
    b.get(r);
    return r;
  }

  private static float[] input(long seed) {
    Random r = new Random(seed);
    float[] x = new float[IN];
    for (int i = 0; i < IN; i++) x[i] = (float) r.nextGaussian();
    return x;
  }

  /** Largest difference between y and relu(x @ W), computed here. */
  private static double error(String model, float[] x, float[] y) throws Exception {
    check(y != null, "run returned null");
    check(y.length == OUT, "output length " + y.length);
    float[] w = floats(work.resolve(model + ".weights"));
    double max = 0;
    for (int j = 0; j < OUT; j++) {
      double s = 0;
      for (int i = 0; i < IN; i++) s += x[i] * w[i * OUT + j];
      max = Math.max(max, Math.abs(Math.max(0, s) - y[j]));
    }
    return max;
  }

  private static void good(String model, float[] x, float[] y) throws Exception {
    double e = error(model, x, y);
    check(e < TOL, "error " + e + " vs model " + model);
  }

  private static HostContext app(String name) throws Exception {
    Path d = work.resolve("apps").resolve(name);
    return new HostContext(work.resolve("libs").toFile(), d.resolve("assets").toFile(), d.resolve("cache").toFile());
  }

  private static void ship(HostContext c, String model) throws Exception {
    Files.copy(work.resolve(model + "/tiny.dlc"), c.assets.toPath().resolve("tiny.dlc"),
        StandardCopyOption.REPLACE_EXISTING);
    c.install("runtime 1");
  }

  private static File[] binaries(HostContext c) {
    return c.cache.listFiles((d, n) -> n.endsWith(".bin"));
  }

  public static void main(String[] a) throws Exception {
    work = Path.of(a[0]);

    test("one-shot run, fresh and from cache", () -> {
      HostContext c = app("oneshot");
      ship(c, "a");
      for (int i = 0; i < 3; i++) {
        QnnModel m = Npu.loadDlc(c, "tiny.dlc", "tiny");
        good("a", input(i), m.run(input(i)));
        check(!m.isOpen(), "one-shot run left the model open");
      }
      check(binaries(c).length == 1, "expected one cached binary");
    });

    test("open model: many runs, close, reuse", () -> {
      HostContext c = app("open");
      ship(c, "a");
      QnnModel m = Npu.loadDlc(c, "tiny.dlc", "tiny");
      try (QnnModel o = m.open()) {
        check(o.isOpen(), "not open");
        o.open();  // idempotent
        for (int i = 0; i < 200; i++) good("a", input(i), o.run(input(i)));
      }
      check(!m.isOpen(), "still open after close");
      m.close();
      good("a", input(1), m.run(input(1)));
      good("a", input(2), m.open().run(input(2)));
      m.close();
    });

    test("two models open at once, and one-shot runs meanwhile", () -> {
      HostContext c = app("two");
      String pa = work.resolve("a/tiny.dlc").toString(), pb = work.resolve("b/tiny.dlc").toString();
      try (QnnModel ma = Npu.loadDlc(c, pa, "tiny").open(); QnnModel mb = Npu.loadDlc(c, pb, "tiny").open()) {
        for (int i = 0; i < 20; i++) {
          good("a", input(i), ma.run(input(i)));
          good("b", input(i), mb.run(input(i)));
        }
        good("b", input(5), Npu.loadDlc(c, pb, "tiny").run(input(5)));
        good("a", input(6), ma.run(input(6)));
      }
      check(binaries(c).length == 2, "models at different paths must not evict each other");
    });

    test("app update: same-size new weights rebuild the cache, unchanged ones keep it", () -> {
      HostContext c = app("update");
      ship(c, "a");
      good("a", input(1), Npu.loadDlc(c, "tiny.dlc", "tiny").run(input(1)));
      File first = binaries(c)[0];
      long written = first.lastModified();
      Thread.sleep(20);
      ship(c, "a");
      good("a", input(1), Npu.loadDlc(c, "tiny.dlc", "tiny").run(input(1)));
      check(binaries(c).length == 1 && first.lastModified() == written, "rebuilt for nothing");
      ship(c, "b");
      good("b", input(1), Npu.loadDlc(c, "tiny.dlc", "tiny").run(input(1)));
      check(binaries(c).length == 1 && !first.exists(), "old binary not removed");
      File second = binaries(c)[0];
      c.install("runtime 2");
      good("b", input(1), Npu.loadDlc(c, "tiny.dlc", "tiny").run(input(1)));
      check(binaries(c).length == 1 && !second.exists(), "kept a binary from another runtime");
    });

    test("replaced model file of the same size rebuilds the cache", () -> {
      HostContext c = app("file");
      Path f = c.assets.toPath().resolve("downloaded.dlc");
      Files.copy(work.resolve("a/tiny.dlc"), f, StandardCopyOption.REPLACE_EXISTING);
      f.toFile().setLastModified(1_000_000);
      good("a", input(1), Npu.loadDlc(c, f.toString(), "tiny").run(input(1)));
      Files.copy(work.resolve("b/tiny.dlc"), f, StandardCopyOption.REPLACE_EXISTING);
      f.toFile().setLastModified(2_000_000);
      good("b", input(1), Npu.loadDlc(c, f.toString(), "tiny").run(input(1)));
    });

    test("wrong input size is rejected and the model survives", () -> {
      HostContext c = app("size");
      ship(c, "a");
      QnnModel m = Npu.loadDlc(c, "tiny.dlc", "tiny");
      for (int round = 0; round < 2; round++) {  // one-shot, then open
        for (int n : new int[]{0, IN - 1, IN + 1}) {
          try {
            m.run(new float[n]);
            check(false, "accepted " + n + " floats");
          } catch (IllegalArgumentException expected) { }
        }
        good("a", input(1), m.run(input(1)));
        m.open();
      }
      m.close();
    });

    test("corrupt cache is rebuilt", () -> {
      HostContext c = app("corrupt");
      ship(c, "a");
      Npu.loadDlc(c, "tiny.dlc", "tiny").run(input(1));
      Path bin = binaries(c)[0].toPath();
      byte[] all = Files.readAllBytes(bin);
      Files.write(bin, java.util.Arrays.copyOf(all, all.length / 2));
      good("a", input(1), Npu.loadDlc(c, "tiny.dlc", "tiny").run(input(1)));
      check(Files.size(bin) == all.length, "cache not rewritten");
    });

    test("missing model fails cleanly", () -> {
      HostContext c = app("missing");
      QnnModel m = Npu.loadDlc(c, "nope.dlc", "tiny").open();
      check(!m.isOpen(), "open");
      check(m.run(input(1)) == null, "ran");
      check(!QnnSession.lastError().isEmpty(), "no lastError");
      m.close();
    });

    test("QnnSession over the cached binary, alongside an open model", () -> {
      HostContext c = app("session");
      ship(c, "a");
      try (QnnModel m = Npu.loadDlc(c, "tiny.dlc", "tiny").open();
           QnnSession s = Npu.openContext(c, binaries(c)[0])) {
        check(s != null, "open: " + QnnSession.lastError());
        String in = s.inputNames()[0], out = s.outputNames()[0];
        check(s.inputShape(in)[1] == IN && s.inputDataType(in) == QnnSession.FLOAT_32, "input metadata");
        s.input(in).asFloatBuffer().put(input(3));
        check(s.execute(), "execute");
        float[] y = new float[OUT];
        s.output(out).asFloatBuffer().get(y);
        good("a", input(3), y);
        good("a", input(4), m.run(input(4)));
      }
      check(Npu.openContext(c, work.resolve("a.weights").toFile()) == null, "opened garbage");
    });

    // One graph at a time: the simulator hangs or mixes up results when two execute at once,
    // whatever the caller does. A real SM8450 does not (200 concurrent runs, all correct).
    test("closing a model from another thread while it runs", () -> {
      HostContext c = app("race");
      ship(c, "a");
      for (int round = 0; round < 50; round++) {
        QnnModel m = Npu.loadDlc(c, "tiny.dlc", "tiny").open();
        Throwable[] err = new Throwable[1];
        Thread t = new Thread(() -> {
          try {
            for (int i = 0; i < 20; i++) good("a", input(i), m.run(input(i)));
          } catch (Throwable e) { err[0] = e; }
        });
        t.start();
        Thread.sleep(round % 4);
        m.close();
        t.join();
        if (err[0] != null) throw new AssertionError(err[0]);
      }
    });

    test("closing a session from another thread while it runs", () -> {
      HostContext c = app("race");
      File bin = binaries(c)[0];
      for (int round = 0; round < 50; round++) {
        QnnSession s = Npu.openContext(c, bin);
        boolean[] failed = new boolean[1];
        Thread t = new Thread(() -> {
          try {
            while (true) if (!s.execute()) failed[0] = true;
          } catch (IllegalStateException closed) { }
        });
        t.start();
        Thread.sleep(round % 4);
        s.close();
        t.join();
        check(!failed[0], "execute failed");
      }
    });

    if (a.length == 5) test("real model, closed one second into the run: " + a[2], () -> {
      HostContext c = app("big");
      float[] x = floats(Path.of(a[3])), want = floats(Path.of(a[4]));
      QnnModel m = Npu.loadDlc(c, a[1], a[2]).open();
      float[][] y = new float[1][];
      long[] done = new long[1];
      Thread t = new Thread(() -> { y[0] = m.run(x); done[0] = System.nanoTime(); });
      t.start();
      Thread.sleep(1000);
      long asked = System.nanoTime();
      m.close();
      t.join();
      check(y[0] != null && y[0].length == want.length, "no output");
      double dot = 0, p = 0, q = 0;
      for (int i = 0; i < want.length; i++) {
        dot += want[i] * y[0][i];
        p += want[i] * want[i];
        q += y[0][i] * y[0][i];
      }
      double cos = dot / Math.sqrt(p * q);
      System.out.printf("     cosine vs CPU %.6f; close() arrived %.1f s before the run ended%n",
          cos, (done[0] - asked) / 1e9);
      check(cos > 0.999, "cosine " + cos);
    });

    System.out.println(failures == 0 ? "ALL PASSED" : failures + " FAILED");
    System.exit(failures == 0 ? 0 : 1);
  }
}
