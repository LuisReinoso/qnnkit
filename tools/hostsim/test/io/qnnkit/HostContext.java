package io.qnnkit;

import android.content.Context;
import android.content.pm.ApplicationInfo;
import android.content.res.AssetManager;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/** An app Context over plain directories: native libs, assets and cache. */
final class HostContext extends Context {
  final File libs, assets, cache, apk;

  HostContext(File libs, File assets, File cache) {
    this.libs = libs;
    this.assets = assets;
    this.cache = cache;
    this.apk = new File(cache.getParentFile(), "base.apk");
    assets.mkdirs();
    cache.mkdirs();
  }

  @Override public ApplicationInfo getApplicationInfo() {
    ApplicationInfo i = new ApplicationInfo();
    i.nativeLibraryDir = libs.getAbsolutePath();
    i.sourceDir = apk.getAbsolutePath();
    return i;
  }

  @Override public File getCacheDir() { return cache; }

  @Override public AssetManager getAssets() { return new AssetManager(assets); }

  /** Builds the "installed APK" from the assets directory plus a runtime library entry. */
  void install(String runtimeVersion) throws IOException {
    try (ZipOutputStream z = new ZipOutputStream(new FileOutputStream(apk))) {
      for (File f : assets.listFiles()) {
        z.putNextEntry(new ZipEntry("assets/" + f.getName()));
        Files.copy(f.toPath(), z);
      }
      z.putNextEntry(new ZipEntry("lib/arm64-v8a/libQnnHtp.so"));
      z.write(runtimeVersion.getBytes());
    }
  }
}
