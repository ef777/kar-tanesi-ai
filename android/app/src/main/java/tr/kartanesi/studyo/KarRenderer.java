package tr.kartanesi.studyo;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.opengl.GLES30;
import android.opengl.GLSurfaceView;
import android.opengl.GLUtils;
import android.util.Log;

import org.json.JSONObject;

import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Random;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/**
 * Canlı kar yağışı: arka planda sığ alan derinliğiyle Noel gecesi (bokeh ışıklar yanıp söner),
 * önde sinir ağının ürettiği kristaller. Her tane 3B yönelimiyle kameraya izdüşürülür; alan derinliği = mip seviyesi,
 * hareket bulanıklığı = hız boyunca 5 örnek, parıltı = Blinn–Phong (normal · yarım vektör).
 */
final class KarRenderer implements GLSurfaceView.Renderer {
    private static final int YAKIN_MAX = 600, UZAK_MAX = 3200, KATMAN = 64, STRIDE = 16;
    private final Context ctx;
    private final Ayarlar ay;
    private final Uretici uretici;

    private int W = 1280, H = 720;
    private float FOC = 900f;
    private final float PITCH = (float) Math.toRadians(7.0);
    private final float[] R = {1, 0, 0}, U = new float[3], F = new float[3];
    private static final float ZMIN = 0.3f, ZMAX = 4f, ZFAR = 25f, ZFOCUS = 1.0f;

    private int progBg, progKar, vao, vboQuad, vboInst, texDizi;
    private final int[] texSahne = new int[5];
    private float sBase = 1f, sLayer = 1f, sIllum = 1f;
    private int[] illum; private int iw, ih;
    private FloatBuffer inst;

    private final Fizik.Ruzgar ruzgar = new Fizik.Ruzgar(3, 64, 600f);
    private final Random rnd = new Random(2024);
    private final Fizik.Kar yakin = new Fizik.Kar(YAKIN_MAX, rnd, 1.5f, 6f);
    private final Fizik.Kar uzak = new Fizik.Kar(UZAK_MAX, rnd, 1f, 5f);
    private boolean basladi = false;
    private float tSim = 0f;
    private long sonNs = 0, fpsNs = 0; private int fpsSay = 0;

    // banka: GPU dokusu katmanları (0 = yumuşak disk)
    private final ArrayList<Uretici.Tane> bankaCpu = new ArrayList<>();
    private final float[] katmanFill = new float[KATMAN];
    private int sonrakiKatman = 1, doluKatman = 0;
    private final int[] sonEklenen = new int[8]; private int sonSay = 0;

    KarRenderer(Context ctx, Ayarlar ay, Uretici u) { this.ctx = ctx; this.ay = ay; this.uretici = u; }

    // ---------------------------------------------------------------- GL kurulum
    private static final String VS_BG = "#version 300 es\n" +
            "layout(location=0) in vec2 a;\nout vec2 uv;\n" +
            "void main(){ uv = a*0.5+0.5; uv.y = 1.0-uv.y; gl_Position = vec4(a,0.0,1.0); }";
    private static final String FS_BG = "#version 300 es\nprecision highp float;\n" +
            "in vec2 uv; out vec4 o;\n" +
            "uniform sampler2D tb, t0, t1, t2, t3; uniform vec4 w; uniform vec3 sc; uniform vec4 cover; uniform float gece;\n" +
            "vec3 d(vec3 e, float s){ return e*e*s; }\n" +
            "void main(){ vec2 p = uv*cover.xy + cover.zw; vec3 c;\n" +
            " if (gece < 0.5) {\n" +
            "  c = d(texture(tb,p).rgb, sc.x) + w.x*d(texture(t0,p).rgb, sc.y) + w.y*d(texture(t1,p).rgb, sc.y)\n" +
            "    + w.z*d(texture(t2,p).rgb, sc.y) + w.w*d(texture(t3,p).rgb, sc.y);\n" +
            " } else {\n" +
            "  c = mix(vec3(0.006,0.014,0.05), vec3(0.03,0.06,0.15), uv.y);\n" +
            "  float l = exp(-dot(uv-vec2(0.2,0.15), uv-vec2(0.2,0.15))/0.09); c += pow(l,1.5)*vec3(0.16,0.13,0.085);\n" +
            " }\n" +
            " c = 1.0 - exp(-1.5*c); c = pow(c, vec3(1.0/1.1));\n" +
            " vec2 q = uv-0.5; c *= 1.0 - 0.45*dot(q,q)/0.5;\n" +
            " o = vec4(c,1.0); }";
    private static final String VS_KAR = "#version 300 es\n" +
            "layout(location=0) in vec2 a;\n" +
            "layout(location=1) in vec2 ipos; layout(location=2) in vec4 im; layout(location=3) in vec4 imisc;\n" +
            "layout(location=4) in vec3 icol; layout(location=5) in vec2 imot;\n" +
            "uniform vec2 res;\n" +
            "out vec2 vuv; out vec2 vmot; flat out float vlay; flat out float vlod; out vec4 vcol;\n" +
            "void main(){ mat2 M = mat2(im.xy, im.zw);\n" +
            " float det = M[0][0]*M[1][1]-M[1][0]*M[0][1]; float n2 = dot(im,im)*0.5;\n" +
            " float sd = (det<0.0?-1.0:1.0)*max(abs(det), 0.01*n2+1e-4);\n" +
            " mat2 Mi = mat2(M[1][1], -M[0][1], -M[1][0], M[0][0]) / sd;\n" +
            " vec2 mu = Mi*imot; float k = sqrt(max(n2,1e-4));\n" +
            " float ext = 0.5 + 0.5*length(mu) + min(imisc.w/k, 0.25);\n" +
            " vec2 u = a*min(ext, 2.0); vec2 p = ipos + M*u;\n" +
            " gl_Position = vec4(p.x/res.x*2.0-1.0, 1.0-p.y/res.y*2.0, 0.0, 1.0);\n" +
            " vuv = u+0.5; vmot = mu; vlay = imisc.x; vlod = imisc.y; vcol = vec4(icol, imisc.z); }";
    private static final String FS_KAR = "#version 300 es\nprecision highp float; precision highp sampler2DArray;\n" +
            "uniform sampler2DArray tx; in vec2 vuv; in vec2 vmot; flat in float vlay; flat in float vlod; in vec4 vcol; out vec4 o;\n" +
            "void main(){ vec4 s = vec4(0.0);\n" +
            " for (int k=0;k<9;k++){ vec2 q = vuv + (float(k)*0.125-0.5)*vmot; s += textureLod(tx, vec3(q, vlay), vlod); }\n" +
            " s *= 1.0/9.0; vec3 c = s.rgb*1.5*vcol.rgb; c = 1.0 - exp(-1.3*c);\n" +
            " o = vec4(c, s.a*vcol.a); }";

    @Override public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        progBg = program(VS_BG, FS_BG);
        progKar = program(VS_KAR, FS_KAR);
        int[] ids = new int[3];
        GLES30.glGenVertexArrays(1, ids, 0); vao = ids[0];
        GLES30.glGenBuffers(2, ids, 0); vboQuad = ids[0]; vboInst = ids[1];
        float[] quad = {-1, -1, 1, -1, -1, 1, 1, 1};
        GLES30.glBindVertexArray(vao);
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vboQuad);
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, 32, fb(quad), GLES30.GL_STATIC_DRAW);
        GLES30.glEnableVertexAttribArray(0);
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 8, 0);
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vboInst);
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, (YAKIN_MAX + UZAK_MAX) * STRIDE * 4, null, GLES30.GL_STREAM_DRAW);
        int[][] lay = {{1, 2, 0}, {2, 4, 2}, {3, 4, 6}, {4, 3, 10}, {5, 2, 13}};
        for (int[] l : lay) {
            GLES30.glEnableVertexAttribArray(l[0]);
            GLES30.glVertexAttribPointer(l[0], l[1], GLES30.GL_FLOAT, false, STRIDE * 4, l[2] * 4);
            GLES30.glVertexAttribDivisor(l[0], 1);
        }
        GLES30.glBindVertexArray(0);
        inst = ByteBuffer.allocateDirect((YAKIN_MAX + UZAK_MAX) * STRIDE * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        sahneYukle();
        // kar tanesi doku dizisi
        GLES30.glGenTextures(1, ids, 0); texDizi = ids[0];
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, texDizi);
        GLES30.glTexStorage3D(GLES30.GL_TEXTURE_2D_ARRAY, 9, GLES30.GL_RGBA8, Uretici.SPRITE, Uretici.SPRITE, KATMAN);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR_MIPMAP_LINEAR);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
        katmanYukle(0, disk());
        // bağlam yeniden kurulduysa (uygulama arka plandan döndü) bankayı yeniden yükle
        synchronized (bankaCpu) {
            for (int i = 0; i < bankaCpu.size() && i < KATMAN - 1; i++) katmanYukle(i + 1, bankaCpu.get(i).sprite);
        }
        GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D_ARRAY);
    }

    private void sahneYukle() {
        try {
            JSONObject j = new JSONObject(oku("sahne.json"));
            sBase = (float) j.getDouble("base_scale"); sLayer = (float) j.getDouble("layer_scale"); sIllum = (float) j.getDouble("illum_scale");
            String[] ad = {"sahne_taban.jpg", "sahne_isik0.jpg", "sahne_isik1.jpg", "sahne_isik2.jpg", "sahne_isik3.jpg"};
            GLES30.glGenTextures(5, texSahne, 0);
            BitmapFactory.Options op = new BitmapFactory.Options(); op.inScaled = false; op.inPreferredConfig = Bitmap.Config.ARGB_8888;
            for (int i = 0; i < 5; i++) {
                try (InputStream in = ctx.getAssets().open(ad[i])) {
                    Bitmap b = BitmapFactory.decodeStream(in, null, op);
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texSahne[i]);
                    GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
                    GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
                    GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
                    GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
                    GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, b, 0);
                    b.recycle();
                }
            }
            try (InputStream in = ctx.getAssets().open("sahne_isik_harita.png")) {
                Bitmap b = BitmapFactory.decodeStream(in, null, op);
                iw = b.getWidth(); ih = b.getHeight(); illum = new int[iw * ih];
                b.getPixels(illum, 0, iw, 0, 0, iw, ih); b.recycle();
            }
        } catch (Exception e) { Log.e("kar", "sahne yüklenemedi", e); }
    }

    private String oku(String ad) throws Exception {
        try (InputStream in = ctx.getAssets().open(ad)) {
            byte[] b = new byte[in.available()];
            int k = 0, r;
            while (k < b.length && (r = in.read(b, k, b.length - k)) > 0) k += r;
            return new String(b, "UTF-8");
        }
    }

    private static byte[] disk() {
        int S = Uretici.SPRITE; byte[] b = new byte[S * S * 4];
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) {
                float dx = (x + 0.5f) / S - 0.5f, dy = (y + 0.5f) / S - 0.5f;
                float r2 = (dx * dx + dy * dy) / (0.16f * 0.16f);
                float a = (float) Math.exp(-r2 * 1.5);
                int i = (y * S + x) * 4;
                byte v = (byte) Math.round(a * 0.62f * 255), al = (byte) Math.round(a * 0.85f * 255);
                b[i] = v; b[i + 1] = v; b[i + 2] = (byte) Math.round(a * 0.66f * 255); b[i + 3] = al;
            }
        return b;
    }

    private void katmanYukle(int k, byte[] rgba) {
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, texDizi);
        ByteBuffer bb = ByteBuffer.allocateDirect(rgba.length).order(ByteOrder.nativeOrder());
        bb.put(rgba).position(0);
        GLES30.glTexSubImage3D(GLES30.GL_TEXTURE_2D_ARRAY, 0, 0, 0, k, Uretici.SPRITE, Uretici.SPRITE, 1,
                GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, bb);
    }

    @Override public void onSurfaceChanged(GL10 gl, int w, int h) {
        W = w; H = h; FOC = 900f * H / 720f;
        GLES30.glViewport(0, 0, W, H);
        U[0] = 0; U[1] = (float) Math.cos(PITCH); U[2] = -(float) Math.sin(PITCH);
        F[0] = 0; F[1] = (float) Math.sin(PITCH); F[2] = (float) Math.cos(PITCH);
        if (!basladi) {
            for (int i = 0; i < YAKIN_MAX; i++) dog(yakin, i, ZMIN, ZMAX, false, false);
            for (int i = 0; i < UZAK_MAX; i++) dog(uzak, i, ZMAX, ZFAR, false, true);
            basladi = true;
        }
    }

    // ---------------------------------------------------------------- kar doğumu / geri dönüşüm
    private void dog(Fizik.Kar k, int i, float zlo, float zhi, boolean ust, boolean hacim) {
        float r = rnd.nextFloat();
        float zc = hacim ? (float) Math.cbrt(zlo * zlo * zlo + r * (zhi * zhi * zhi - zlo * zlo * zlo)) : zlo + r * (zhi - zlo);
        float hw = W / 2f / FOC * zc, hh = H / 2f / FOC * zc;
        float wn = Math.min(1f, ruzgar.Ux / 1.5f);
        float xc = (ust ? -1.1f - 0.7f * wn + (2.2f + 0.7f * wn) * rnd.nextFloat() : -1.1f + 2.2f * rnd.nextFloat()) * hw;
        float yc = ust ? hh * (1.02f + 0.25f * rnd.nextFloat()) : (-1.1f + 2.3f * rnd.nextFloat()) * hh;
        k.X[i] = xc * R[0] + yc * U[0] + zc * F[0];
        k.Y[i] = xc * R[1] + yc * U[1] + zc * F[1];
        k.Z[i] = xc * R[2] + yc * U[2] + zc * F[2];
        if (k == yakin) {
            int kat = 0; float f = 0.6f;
            if (doluKatman > 0) {
                kat = (sonSay > 0 && rnd.nextFloat() < 0.4f) ? sonEklenen[rnd.nextInt(Math.min(sonSay, 8))] : 1 + rnd.nextInt(doluKatman);
                f = katmanFill[kat];
            }
            k.tane(i, kat, f);
        }
        k.VX[i] = ruzgar.Ux * 0.5f; k.VY[i] = -k.vt[i]; k.VZ[i] = ruzgar.Uz * 0.5f;
    }

    private void geriDonustur(Fizik.Kar k, int n, float zlo, float zhi, boolean hacim) {
        float m = 0.15f * W;
        for (int i = 0; i < n; i++) {
            float xc = k.X[i] * R[0] + k.Y[i] * R[1] + k.Z[i] * R[2];
            float yc = k.X[i] * U[0] + k.Y[i] * U[1] + k.Z[i] * U[2];
            float zc = k.X[i] * F[0] + k.Y[i] * F[1] + k.Z[i] * F[2];
            float iz = 1f / Math.max(zc, 1e-3f);
            float px = W / 2f + FOC * xc * iz, py = H / 2f - FOC * yc * iz;
            boolean bayat = k == yakin && k.katman[i] == 0 && doluKatman > 0 && rnd.nextFloat() < 0.01f;
            if (zc < zlo * 0.9f || zc > zhi * 1.3f || py > H + m || px > W + m || px < -W || py < -2 * H || bayat)
                dog(k, i, zlo, zhi, !bayat, hacim);
        }
    }

    // ---------------------------------------------------------------- kare
    @Override public void onDrawFrame(GL10 gl) {
        long now = System.nanoTime();
        float dtReal = sonNs == 0 ? 1 / 60f : Math.min((now - sonNs) / 1e9f, 0.05f);
        sonNs = now;
        fpsSay++;
        if (now - fpsNs > 1_000_000_000L) { ay.fps = fpsSay * 1e9f / (now - fpsNs); fpsSay = 0; fpsNs = now; if ((now / 1_000_000_000L) % 5 == 0) Log.i("kar", "fps " + ay.fps + " banka " + doluKatman); }

        // yeni taneler -> GPU
        boolean yeni = false;
        Uretici.Tane t;
        while ((t = uretici.kuyruk.poll()) != null) {
            int k = sonrakiKatman;
            katmanYukle(k, t.sprite);
            katmanFill[k] = t.dolgunluk;
            synchronized (bankaCpu) { if (bankaCpu.size() < k) bankaCpu.add(t); else bankaCpu.set(k - 1, t); }
            sonEklenen[sonSay % 8] = k; sonSay++;
            doluKatman = Math.max(doluKatman, k);
            sonrakiKatman = k + 1 >= KATMAN ? 1 : k + 1;
            yeni = true;
        }
        if (yeni) { GLES30.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, texDizi); GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D_ARRAY); }
        ay.bankaSayi = doluKatman;

        // fizik
        ruzgar.Ux = ay.ruzgar; ruzgar.Uz = 0.25f * ay.ruzgar; ruzgar.turb = 0.9f * ay.turbulans;
        int ny = Math.min(ay.yakinSayi, YAKIN_MAX), nu = Math.min(ay.uzakSayi, UZAK_MAX);
        float dt = dtReal * ay.agirCekim;
        yakin.adim(ny, tSim, dt, ruzgar, 64);
        uzak.adim(nu, tSim, dt, ruzgar, 12);
        tSim += dt;
        geriDonustur(yakin, ny, ZMIN, ZMAX, false);
        geriDonustur(uzak, nu, ZMAX, ZFAR, true);

        // arka plan
        GLES30.glDisable(GLES30.GL_BLEND);
        GLES30.glUseProgram(progBg);
        String[] un = {"tb", "t0", "t1", "t2", "t3"};
        for (int i = 0; i < 5; i++) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + i);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texSahne[i]);
            GLES30.glUniform1i(GLES30.glGetUniformLocation(progBg, un[i]), i);
        }
        float wt = (now / 1e9f) % 10000f;
        float[] w = new float[4];
        for (int k = 0; k < 4; k++) { double s = Math.sin(2 * Math.PI * (0.23 + 0.07 * k) * wt + 1.7 * k); w[k] = (float) (0.62 + 0.38 * s * s); }
        GLES30.glUniform4f(GLES30.glGetUniformLocation(progBg, "w"), w[0], w[1], w[2], w[3]);
        GLES30.glUniform3f(GLES30.glGetUniformLocation(progBg, "sc"), sBase, sLayer, 0);
        float[] cov = kapla();
        GLES30.glUniform4f(GLES30.glGetUniformLocation(progBg, "cover"), cov[0], cov[1], cov[2], cov[3]);
        GLES30.glUniform1f(GLES30.glGetUniformLocation(progBg, "gece"), ay.noelSahnesi ? 0f : 1f);
        GLES30.glBindVertexArray(vao);
        GLES30.glVertexAttribDivisor(0, 0);
        for (int l = 1; l <= 5; l++) GLES30.glDisableVertexAttribArray(l);
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4);
        for (int l = 1; l <= 5; l++) GLES30.glEnableVertexAttribArray(l);

        // kar taneleri
        inst.clear();
        int say = uzakDoldur(nu, cov) + yakinDoldur(ny, cov);
        inst.position(0);
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vboInst);
        GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, say * STRIDE * 4, inst);
        GLES30.glEnable(GLES30.GL_BLEND);
        GLES30.glBlendFunc(GLES30.GL_ONE, GLES30.GL_ONE_MINUS_SRC_ALPHA);
        GLES30.glUseProgram(progKar);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, texDizi);
        GLES30.glUniform1i(GLES30.glGetUniformLocation(progKar, "tx"), 0);
        GLES30.glUniform2f(GLES30.glGetUniformLocation(progKar, "res"), W, H);
        GLES30.glDrawArraysInstanced(GLES30.GL_TRIANGLE_STRIP, 0, 4, say);
        GLES30.glBindVertexArray(0);
    }

    /** Sahne 2:1; ekranı "cover" ile doldur, ağacı kadrajda tutmak için hafif sağa kaydır. */
    private float[] kapla() {
        float A = W / (float) H, S = 2f;
        if (A < S) { float sx = A / S; return new float[]{sx, 1f, Math.min(1 - sx, (1 - sx) * 0.62f), 0f}; }
        float sy = S / A; return new float[]{1f, sy, 0f, (1 - sy) * 0.5f};
    }

    private float[] isik(float px, float py, float[] cov) {
        if (illum == null || !ay.noelSahnesi) return new float[]{0.8f, 0.9f, 1.0f};
        float u = px / W * cov[0] + cov[2], v = py / H * cov[1] + cov[3];
        int x = Math.min(iw - 1, Math.max(0, (int) (u * iw))), y = Math.min(ih - 1, Math.max(0, (int) (v * ih)));
        int c = illum[y * iw + x];
        float s = sIllum / 0.5f;
        return new float[]{((c >> 16) & 255) / 255f * s, ((c >> 8) & 255) / 255f * s, (c & 255) / 255f * s};
    }

    private int uzakDoldur(int n, float[] cov) {
        int say = 0;
        float boost = ay.buyutme;
        for (int i = 0; i < n; i++) {
            float xc = uzak.X[i] * R[0] + uzak.Y[i] * R[1] + uzak.Z[i] * R[2];
            float yc = uzak.X[i] * U[0] + uzak.Y[i] * U[1] + uzak.Z[i] * U[2];
            float zc = uzak.X[i] * F[0] + uzak.Y[i] * F[1] + uzak.Z[i] * F[2];
            if (zc < 0.2f) continue;
            float px = W / 2f + FOC * xc / zc, py = H / 2f - FOC * yc / zc;
            if (px < -20 || px > W + 20 || py < -20 || py > H + 20) continue;
            float size = Math.max(8f, FOC / zc * uzak.D[i] * 1e-3f * boost * 2.2f);     // disk dokunun ~1/3'ü görünür
            float br = Math.min(0.5f, Math.max(0.03f, (float) Math.pow(FOC * uzak.D[i] * 1e-3f * boost / zc, 2) * 0.05f)) * (float) Math.exp(-zc / 22f);
            float[] li = isik(px, py, cov);
            float g = 1.6f * br;
            float vx = FOC * (uzak.VX[i] * R[0] + uzak.VY[i] * R[1] + uzak.VZ[i] * R[2]) / zc;
            float vy = -FOC * (uzak.VX[i] * U[0] + uzak.VY[i] * U[1] + uzak.VZ[i] * U[2]) / zc;
            float sh = ay.agirCekim / 60f;
            // alfa 0 → toplamsal ışık
            koy(px, py, size, 0, 0, size, 0, 0, 0f, 0, g * (0.55f * 0.8f + 0.45f * li[0]), g * (0.55f * 0.9f + 0.45f * li[1]), g * (0.55f + 0.45f * li[2]), vx * sh, vy * sh);
            say++;
        }
        return say;
    }

    private final float[] orient = new float[9];

    private int yakinDoldur(int n, float[] cov) {
        float[] zs = new float[n];
        long[] sira = new long[n];
        for (int i = 0; i < n; i++) {
            zs[i] = yakin.X[i] * F[0] + yakin.Y[i] * F[1] + yakin.Z[i] * F[2];
            sira[i] = ((long) Float.floatToIntBits(-Math.max(zs[i], 0f)) << 32) | i;   // uzaktan yakına
        }
        Arrays.sort(sira);
        float lx = -0.45f, ly = 0.8f, lz = -0.35f; float ll = (float) Math.sqrt(lx * lx + ly * ly + lz * lz);
        float hx = lx / ll - F[0], hy = ly / ll - F[1], hz = lz / ll - F[2]; float hl = (float) Math.sqrt(hx * hx + hy * hy + hz * hz);
        hx /= hl; hy /= hl; hz /= hl;
        int say = 0;
        float boost = ay.buyutme, apert = ay.bulaniklik, tt = tSim;
        for (int s = 0; s < n; s++) {
            int i = (int) (sira[s] & 0xffffffffL);
            float z = zs[i];
            if (z <= 0.08f) continue;
            float xc = yakin.X[i] * R[0] + yakin.Y[i] * R[1] + yakin.Z[i] * R[2];
            float yc = yakin.X[i] * U[0] + yakin.Y[i] * U[1] + yakin.Z[i] * U[2];
            float scale = FOC / z, size = scale * yakin.D[i] * 1e-3f * boost;
            if (size < 1.5f) continue;
            float px = W / 2f + FOC * xc / z, py = H / 2f - FOC * yc / z;
            if (px < -size * 2 || px > W + size * 2 || py < -size * 2 || py > H + size * 2) continue;
            yakin.yonelim(i, tt, orient);
            float k = size * 1.4f;     // doku kenar payı dahil
            float m00 = k * (orient[0] * R[0] + orient[1] * R[1] + orient[2] * R[2]);
            float m01 = -k * (orient[0] * U[0] + orient[1] * U[1] + orient[2] * U[2]);
            float m10 = k * (orient[3] * R[0] + orient[4] * R[1] + orient[5] * R[2]);
            float m11 = -k * (orient[3] * U[0] + orient[4] * U[1] + orient[5] * U[2]);
            float coc = apert * FOC * Math.abs(z - ZFOCUS) / (z * ZFOCUS);
            float texel = k / Uretici.SPRITE;
            float lod = Math.min(3.6f, (float) Math.max(0, Math.log(Math.max(1f, coc / Math.max(texel, 1e-3f))) / Math.log(2)));   // kenar payını aşmasın
            float glint = (float) Math.pow(Math.abs(orient[6] * hx + orient[7] * hy + orient[8] * hz), 60);
            float[] li = isik(px, py, cov);
            float lum = (li[0] + li[1] + li[2]) / 3f;
            float inten = 1.25f * (0.75f + 0.9f * Math.min(lum, 1.5f)) * (1 + 2.5f * glint) * (float) Math.exp(-z / 12f);
            float tr = 0.8f * 0.55f + 0.45f * li[0], tg = 0.9f * 0.55f + 0.45f * li[1], tb = 0.55f + 0.45f * li[2];
            float vx = FOC * ((yakin.VX[i] * R[0] + yakin.VY[i] * R[1] + yakin.VZ[i] * R[2]) * z - xc * (yakin.VX[i] * F[0] + yakin.VY[i] * F[1] + yakin.VZ[i] * F[2])) / (z * z);
            float vy = -FOC * ((yakin.VX[i] * U[0] + yakin.VY[i] * U[1] + yakin.VZ[i] * U[2]) * z - yc * (yakin.VX[i] * F[0] + yakin.VY[i] * F[1] + yakin.VZ[i] * F[2])) / (z * z);
            float sh = ay.agirCekim * 0.3f / 30f;      // ~110° obtüratör
            int kat = yakin.katman[i];
            float alfa = kat == 0 ? 0.6f : 0.9f;
            koy(px, py, m00, m01, m10, m11, kat, lod, alfa, coc, inten * tr, inten * tg, inten * tb, vx * sh, vy * sh);
            say++;
        }
        return say;
    }

    private void koy(float px, float py, float m00, float m01, float m10, float m11, int kat, float lod, float alfa, float coc,
                     float r, float g, float b, float mx, float my) {
        inst.put(px).put(py).put(m00).put(m01).put(m10).put(m11).put(kat).put(lod).put(alfa).put(coc)
                .put(r).put(g).put(b).put(mx).put(my).put(0f);
    }

    // ---------------------------------------------------------------- yardımcılar
    private static FloatBuffer fb(float[] a) {
        FloatBuffer f = ByteBuffer.allocateDirect(a.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        f.put(a).position(0);
        return f;
    }

    private static int shader(int tip, String src) {
        int s = GLES30.glCreateShader(tip);
        GLES30.glShaderSource(s, src);
        GLES30.glCompileShader(s);
        int[] ok = new int[1];
        GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) throw new RuntimeException("shader: " + GLES30.glGetShaderInfoLog(s));
        return s;
    }

    private static int program(String vs, String fs) {
        int p = GLES30.glCreateProgram();
        GLES30.glAttachShader(p, shader(GLES30.GL_VERTEX_SHADER, vs));
        GLES30.glAttachShader(p, shader(GLES30.GL_FRAGMENT_SHADER, fs));
        GLES30.glLinkProgram(p);
        int[] ok = new int[1];
        GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0);
        if (ok[0] == 0) throw new RuntimeException("link: " + GLES30.glGetProgramInfoLog(p));
        return p;
    }
}
