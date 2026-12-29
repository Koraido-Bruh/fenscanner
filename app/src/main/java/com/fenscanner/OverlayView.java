package com.fenscanner;

import android.content.Context;
import android.graphics.*;
import android.view.View;

class OverlayView extends View {
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private float[][] arrows;

    OverlayView(Context c) { super(c); }

    void set(float[][] a) { arrows = a; invalidate(); }

    @Override protected void onDraw(Canvas c) {
        if (arrows == null) return;
        int[] o = new int[2];
        getLocationOnScreen(o);
        c.translate(-o[0], -o[1]);
        for (int i = arrows.length - 1; i >= 0; i--) {
            float[] a = arrows[i];
            float dx = a[2] - a[0], dy = a[3] - a[1], len = (float) Math.hypot(dx, dy);
            float ux = dx / len, uy = dy / len, w = i == 0 ? 14 : 8, h = w * 3;
            paint.setColor(i == 0 ? Color.rgb(30, 200, 90) : Color.rgb(40, 140, 255));
            paint.setStrokeWidth(w);
            float bx = a[2] - ux * h, by = a[3] - uy * h;
            c.drawLine(a[0], a[1], bx, by, paint);
            Path head = new Path();
            head.moveTo(a[2], a[3]);
            head.lineTo(bx - uy * h * .7f, by + ux * h * .7f);
            head.lineTo(bx + uy * h * .7f, by - ux * h * .7f);
            head.close();
            c.drawPath(head, paint);
        }
    }
}
