package com.fenscanner;

import android.app.*;
import android.content.*;
import android.content.pm.ServiceInfo;
import android.graphics.PixelFormat;
import android.hardware.display.*;
import android.media.*;
import android.media.projection.*;
import android.os.*;
import android.provider.Settings;
import android.util.DisplayMetrics;
import android.view.*;
import com.chaquo.python.*;
import com.chaquo.python.android.AndroidPlatform;
import org.json.*;
import java.nio.ByteBuffer;
import java.util.concurrent.*;

public class ScanService extends Service {
    static volatile boolean running, appVisible, dirty, overlayOn = true;
    static volatile String status = "Остановлено", fen = "", eval = "";
    static volatile JSONArray grid;
    static volatile int depth = 18, moveMs = 1500, lines = 1, threads = 2;
    static ScanService self;

    private MediaProjection projection;
    private VirtualDisplay display;
    private ImageReader reader;
    private HandlerThread thread;
    private Handler handler;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService analysis = Executors.newSingleThreadExecutor();
    private OverlayView overlay;
    private byte[] last;
    private int width, height, rowStride, pixelStride, repeats;
    private String analysedKey = "";
    private volatile String wantedKey = "";

    static PyObject py(Context c) {
        if (!Python.isStarted()) Python.start(new AndroidPlatform(c.getApplicationContext()));
        return Python.getInstance().getModule("bridge");
    }

    @Override public IBinder onBind(Intent i) { return null; }

    @Override public int onStartCommand(Intent i, int flags, int id) {
        String action = i == null ? "stop" : String.valueOf(i.getAction());
        if (action.equals("stop")) { stopSelf(); return START_NOT_STICKY; }
        if (action.equals("overlay")) { setOverlay(!overlayOn); return START_NOT_STICKY; }
        if (running) return START_NOT_STICKY;
        notifyForeground();
        try {
            projection = getSystemService(MediaProjectionManager.class)
                    .getMediaProjection(i.getIntExtra("code", 0), i.getParcelableExtra("data"));
            thread = new HandlerThread("capture");
            thread.start();
            handler = new Handler(thread.getLooper());
            projection.registerCallback(new MediaProjection.Callback() {
                @Override public void onStop() { stopSelf(); }
            }, ui);
            resize();
            running = true;
            self = this;
            status = "Откройте шахматную доску";
            setOverlay(overlayOn);
            handler.post(tick);
        } catch (Exception e) {
            status = "Ошибка захвата: " + e.getMessage();
            stopSelf();
        }
        return START_NOT_STICKY;
    }

    private void notifyForeground() {
        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel("scan", "Сканер", NotificationManager.IMPORTANCE_LOW));
        Notification n = new Notification.Builder(this, "scan")
                .setSmallIcon(android.R.drawable.ic_menu_view).setContentTitle("FEN Scanner работает")
                .addAction(new Notification.Action.Builder(null, "Стрелки вкл/выкл", pending("overlay", 1)).build())
                .addAction(new Notification.Action.Builder(null, "Стоп", pending("stop", 2)).build())
                .build();
        if (Build.VERSION.SDK_INT >= 29) startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION);
        else startForeground(1, n);
    }

    private PendingIntent pending(String action, int req) {
        return PendingIntent.getService(this, req, new Intent(this, ScanService.class).setAction(action),
                PendingIntent.FLAG_IMMUTABLE);
    }

    /** Создаёт VirtualDisplay; при повороте меняет размер (на Android 14 второй раз создавать нельзя). */
    private void resize() {
        DisplayMetrics m = new DisplayMetrics();
        getSystemService(DisplayManager.class).getDisplay(Display.DEFAULT_DISPLAY).getRealMetrics(m);
        if (m.widthPixels == width && m.heightPixels == height) return;
        width = m.widthPixels;
        height = m.heightPixels;
        ImageReader old = reader;
        reader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2);
        if (display == null) {
            display = projection.createVirtualDisplay("fen", width, height, m.densityDpi,
                    DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, reader.getSurface(), null, handler);
        } else {
            display.resize(width, height, m.densityDpi);
            display.setSurface(reader.getSurface());
        }
        if (old != null) old.close();
        last = null;
        analysedKey = wantedKey = "";
        arrows(null);
    }

    private final Runnable tick = new Runnable() {
        @Override public void run() {
            if (!running) return;
            try {
                resize();
                try (Image img = reader.acquireLatestImage()) {
                    if (img != null) {
                        Image.Plane p = img.getPlanes()[0];
                        rowStride = p.getRowStride();
                        pixelStride = p.getPixelStride();
                        ByteBuffer b = p.getBuffer();
                        // в последней строке padding может отсутствовать, поэтому массив полного размера
                        byte[] data = new byte[rowStride * height];
                        b.get(data, 0, Math.min(b.remaining(), data.length));
                        last = data;
                        repeats = 0;
                    }
                }
                if (dirty) { dirty = false; repeats = 0; analysedKey = ""; }
                // экран неподвижен -> новых кадров нет, поэтому один кадр разбираем до 3 раз (подтверждение)
                if (!appVisible && last != null && repeats < 3) { repeats++; process(); }
            } catch (Exception e) {
                status = "Ошибка: " + e.getMessage();
            }
            handler.postDelayed(this, 400);
        }
    };

    private void process() throws JSONException {
        JSONObject r = new JSONObject(py(this).callAttr("process", last, width, height, rowStride, pixelStride).toString());
        if (!r.getBoolean("found")) {
            status = r.optString("msg").isEmpty() ? "Доска не найдена" : r.getString("msg");
            wantedKey = analysedKey = "";
            arrows(null);
            return;
        }
        String f = r.getString("fen"), msg = r.getString("msg");
        status = !msg.isEmpty() ? msg : r.getBoolean("held") ? "Держу последнюю позицию"
                : r.getBoolean("pending") ? "Проверяю…" : "Позиция распознана";
        if (f.isEmpty() || r.getBoolean("held") || r.isNull("geom")) return;
        fen = f;
        grid = r.getJSONArray("grid");
        JSONArray g = r.getJSONArray("geom");
        String key = f + g.getInt(1) / 8 + "," + g.getInt(2) / 8 + "," + g.getInt(3) / 8 + ":" + depth + "/" + moveMs + "/" + lines + "/" + threads;
        if (!r.getBoolean("ok") || key.equals(analysedKey)) return;
        analysedKey = wantedKey = key;
        arrows(null);
        analysis.execute(() -> analyse(key, f, g));
    }

    private void analyse(String key, String f, JSONArray g) {
        if (!key.equals(wantedKey)) return;
        try {
            JSONObject a = new JSONObject(py(this).callAttr("analyse", getApplicationInfo().nativeLibraryDir,
                    getFilesDir().getPath(), f, depth, moveMs, threads, lines).toString());
            if (!key.equals(wantedKey)) return;
            eval = a.getString("text");
            JSONArray moves = a.getJSONArray("moves");
            float[][] out = new float[moves.length()][4];
            float x = g.getInt(1), y = g.getInt(2), cw = g.getInt(3) / 8f, ch = g.getInt(4) / 8f;
            for (int i = 0; i < out.length; i++)
                for (int e = 0; e < 2; e++) {
                    JSONArray rc = moves.getJSONArray(i).getJSONArray(e);
                    out[i][e * 2] = x + (rc.getInt(1) + .5f) * cw;
                    out[i][e * 2 + 1] = y + (rc.getInt(0) + .5f) * ch;
                }
            arrows(out);
        } catch (Exception e) {
            eval = "Ошибка анализа: " + e.getMessage();
        }
    }

    private void arrows(float[][] a) {
        ui.post(() -> { if (overlay != null) overlay.set(a); });
    }

    void setOverlay(boolean on) {
        overlayOn = on;
        ui.post(() -> {
            WindowManager wm = getSystemService(WindowManager.class);
            if (on && running && overlay == null && Settings.canDrawOverlays(this)) {
                overlay = new OverlayView(this);
                WindowManager.LayoutParams p = new WindowManager.LayoutParams(-1, -1,
                        WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                                | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                        PixelFormat.TRANSLUCENT);
                p.alpha = 0.75f; // Android 12+: при alpha > 0.8 касания сквозь чужое окно блокируются
                if (Build.VERSION.SDK_INT >= 28) p.layoutInDisplayCutoutMode =
                        WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
                if (Build.VERSION.SDK_INT >= 30) p.setFitInsetsTypes(0);
                wm.addView(overlay, p);
                dirty = true;
            } else if (!on && overlay != null) {
                wm.removeView(overlay);
                overlay = null;
            }
        });
    }

    @Override public void onDestroy() {
        running = false;
        self = null;
        setOverlay(false);
        overlayOn = true;
        wantedKey = "";
        analysis.execute(() -> { if (Python.isStarted()) py(this).callAttr("stop_engine"); });
        analysis.shutdown();
        if (display != null) display.release();
        if (projection != null) projection.stop();
        if (thread != null) thread.quitSafely();
        status = "Остановлено";
        super.onDestroy();
    }
}
