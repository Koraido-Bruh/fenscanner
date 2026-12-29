package com.fenscanner;

import android.app.Activity;
import android.content.*;
import android.media.projection.MediaProjectionManager;
import android.net.Uri;
import android.os.*;
import android.provider.Settings;
import android.view.View;
import android.widget.*;
import java.util.function.IntConsumer;

public class MainActivity extends Activity {
    private final Handler handler = new Handler(Looper.getMainLooper());
    private LinearLayout root;
    private Button start;
    private TextView status, fen, eval;
    private BoardView board;
    private int turn;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(32, 32, 32, 32);
        start = button("Старт", v -> toggle());
        status = text(16);
        board = new BoardView(this);
        root.addView(board);
        fen = text(14);
        fen.setTextIsSelectable(true);
        button("Копировать FEN", v -> getSystemService(ClipboardManager.class)
                .setPrimaryClip(ClipData.newPlainText("FEN", ScanService.fen)));
        eval = text(15);
        Switch sw = new Switch(this);
        sw.setText("Стрелки поверх игры");
        sw.setChecked(ScanService.overlayOn);
        sw.setOnCheckedChangeListener((v, on) -> {
            if (on && !Settings.canDrawOverlays(this)) askOverlay();
            ScanService.overlayOn = on;
            if (ScanService.self != null) ScanService.self.setOverlay(on);
        });
        root.addView(sw);
        button("Новая партия / Сброс", v -> {
            ScanService.py(this).callAttr("reset");
            ScanService.fen = ScanService.eval = "";
            ScanService.grid = null;
            ScanService.dirty = true;
        });
        button("Обучиться на начальной позиции", v -> {
            toast(ScanService.py(this).callAttr("teach").toString());
            ScanService.dirty = true;
        });
        button("Очередь хода: авто", v -> {
            turn = (turn + 1) % 3;
            ScanService.py(this).callAttr("set_turn", new String[]{"auto", "w", "b"}[turn]);
            ((Button) v).setText("Очередь хода: " + new String[]{"авто", "белые", "чёрные"}[turn]);
            ScanService.dirty = true;
        });
        slider("Глубина", 1, 30, ScanService.depth, x -> ScanService.depth = x);
        slider("Время на ход, сек", 1, 10, 2, x -> ScanService.moveMs = x * 1000);
        slider("Линии", 1, 3, ScanService.lines, x -> ScanService.lines = x);
        slider("Потоки", 1, Math.max(1, Runtime.getRuntime().availableProcessors() - 2), ScanService.threads,
                x -> ScanService.threads = x);
        ScrollView scroll = new ScrollView(this);
        scroll.setFitsSystemWindows(true);
        scroll.addView(root);
        setContentView(scroll);
        ScanService.py(this);
        if (Build.VERSION.SDK_INT >= 33)
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 2);
    }

    private Button button(String label, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setOnClickListener(l);
        root.addView(b);
        return b;
    }

    private TextView text(int size) {
        TextView t = new TextView(this);
        t.setTextSize(size);
        t.setPadding(0, 12, 0, 12);
        root.addView(t);
        return t;
    }

    private void slider(String name, int min, int max, int value, IntConsumer set) {
        TextView t = text(14);
        t.setText(name + ": " + value);
        SeekBar s = new SeekBar(this);
        s.setMax(max - min);
        s.setProgress(value - min);
        set.accept(value);
        s.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar bar, int p, boolean user) {
                t.setText(name + ": " + (p + min));
                set.accept(p + min);
                ScanService.dirty = true;
            }
            public void onStartTrackingTouch(SeekBar bar) { }
            public void onStopTrackingTouch(SeekBar bar) { }
        });
        root.addView(s);
    }

    private void askOverlay() {
        toast("Разрешите «Поверх других приложений» и вернитесь назад");
        startActivity(new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:" + getPackageName())));
    }

    private void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }

    private void toggle() {
        if (ScanService.running) stopService(new Intent(this, ScanService.class));
        else if (ScanService.overlayOn && !Settings.canDrawOverlays(this)) askOverlay();
        else startActivityForResult(getSystemService(MediaProjectionManager.class).createScreenCaptureIntent(), 1);
    }

    @Override protected void onActivityResult(int req, int result, Intent data) {
        if (req != 1 || result != RESULT_OK || data == null) return;
        startForegroundService(new Intent(this, ScanService.class).setAction("start")
                .putExtra("code", result).putExtra("data", data));
        moveTaskToBack(true);
    }

    private final Runnable refresh = new Runnable() {
        @Override public void run() {
            start.setText(ScanService.running ? "Стоп" : "Старт");
            status.setText(ScanService.status);
            fen.setText(ScanService.fen);
            eval.setText(ScanService.eval);
            board.invalidate();
            handler.postDelayed(this, 500);
        }
    };

    // пока наше окно на экране, кадры не разбираем, иначе сканер найдёт собственное превью доски
    @Override protected void onStart() { super.onStart(); ScanService.appVisible = true; handler.post(refresh); }
    @Override protected void onStop() {
        ScanService.appVisible = false;
        ScanService.dirty = true;
        handler.removeCallbacks(refresh);
        super.onStop();
    }
}
