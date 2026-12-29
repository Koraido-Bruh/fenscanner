package com.fenscanner;

import android.content.Context;
import android.graphics.*;
import android.view.View;

class BoardView extends View {
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    BoardView(Context c) { super(c); p.setTextAlign(Paint.Align.CENTER); }

    @Override protected void onMeasure(int w, int h) {
        int s = Math.min(MeasureSpec.getSize(w), getResources().getDisplayMetrics().heightPixels / 2);
        setMeasuredDimension(s, s);
    }

    @Override protected void onDraw(Canvas c) {
        float s = getWidth() / 8f;
        p.setTextSize(s * .8f);
        for (int i = 0; i < 64; i++) {
            float x = i % 8 * s, y = i / 8 * s;
            p.setColor((i % 8 + i / 8) % 2 == 0 ? 0xFFF0D9B5 : 0xFFB58863);
            c.drawRect(x, y, x + s, y + s, p);
            String sym = ScanService.grid == null ? "" : ScanService.grid.optString(i);
            if (sym.isEmpty()) continue;
            int k = "kqrbnp".indexOf(Character.toLowerCase(sym.charAt(0)));
            boolean white = Character.isUpperCase(sym.charAt(0));
            p.setColor(white ? Color.WHITE : Color.BLACK);
            p.setShadowLayer(3, 0, 0, white ? Color.BLACK : Color.WHITE);
            // залитые символы ♚..♟ + принудительно текстовое (не эмодзи) начертание
            c.drawText((char) ('\u265A' + k) + "\uFE0E", x + s / 2, y + s * .78f, p);
            p.clearShadowLayer();
        }
    }
}
