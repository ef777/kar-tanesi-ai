package tr.kartanesi.studyo;

import android.graphics.Bitmap;

import java.util.HashMap;

/**
 * Altıgen kafes matematiği (Colab notebook'undaki torch kodunun birebir karşılığı):
 * eksenel koordinatlar (q,r), küp koordinatlarında D6 grubu (12 indeks permütasyonu),
 * üçgen kafeste barisentrik Kartezyen dönüşüm ve kalınlık alanından buz gölgelendirmesi.
 */
final class Altigen {
    final int n, hexR, c;
    final float[] hexmask;
    final int[][] d6;

    Altigen(int n, int hexR) {
        this.n = n; this.hexR = hexR; this.c = n / 2;
        hexmask = new float[n * n];
        for (int ri = 0; ri < n; ri++)
            for (int qi = 0; qi < n; qi++)
                hexmask[ri * n + qi] = hexDist(qi - c, ri - c) <= hexR ? 1f : 0f;
        d6 = new int[12][n * n];
        int g = 0;
        for (int refl = 0; refl < 2; refl++)
            for (int k = 0; k < 6; k++, g++)
                for (int ri = 0; ri < n; ri++)
                    for (int qi = 0; qi < n; qi++) {
                        int q = qi - c, r = ri - c;
                        int x = q, y = -q - r, z = r;
                        if (refl == 1) { int t = y; y = z; z = t; }
                        for (int j = 0; j < k; j++) { int nx = -z, ny = -x, nz = -y; x = nx; y = ny; z = nz; }
                        int sq = x + c, sr = z + c;
                        d6[g][ri * n + qi] = (sq >= 0 && sq < n && sr >= 0 && sr < n) ? sr * n + sq : n * n;
                    }
    }

    static int hexDist(int q, int r) { return Math.max(Math.max(Math.abs(q), Math.abs(r)), Math.abs(q + r)); }

    /** Π_D6(f) = (1/12) Σ_g f∘g  (dizi dışı = -1, yani "kristal yok") */
    void simetrize(float[] x, float[] out) {
        int nn = n * n;
        for (int i = 0; i < nn; i++) {
            float s = 0f;
            for (int g = 0; g < 12; g++) { int j = d6[g][i]; s += j == nn ? -1f : x[j]; }
            out[i] = s / 12f;
        }
    }

    // ------------------------------------------------ Kartezyen dönüşüm
    private static final class Plan { int[] l0, l1, l2; float[] w0, w1, w2; }
    private final HashMap<Integer, Plan> planlar = new HashMap<>();

    private synchronized Plan plan(int out) {
        Plan p = planlar.get(out);
        if (p != null) return p;
        p = new Plan();
        int m = out * out;
        p.l0 = new int[m]; p.l1 = new int[m]; p.l2 = new int[m];
        p.w0 = new float[m]; p.w1 = new float[m]; p.w2 = new float[m];
        float ext = c * 0.97f;
        for (int yi = 0; yi < out; yi++)
            for (int xi = 0; xi < out; xi++) {
                float yy = -ext + 2 * ext * yi / (out - 1f), xx = -ext + 2 * ext * xi / (out - 1f);
                float rf = yy * 2f / (float) Math.sqrt(3), qf = xx - rf / 2f;
                float r0 = (float) Math.floor(rf), q0 = (float) Math.floor(qf);
                float fr = rf - r0, fq = qf - q0;
                boolean up = fq + fr >= 1f;
                int i = yi * out + xi;
                set(p, 0, i, up ? q0 + 1 : q0, up ? r0 + 1 : r0, up ? fq + fr - 1 : 1 - fq - fr);
                set(p, 1, i, q0 + 1, r0, up ? 1 - fr : fq);
                set(p, 2, i, q0, r0 + 1, up ? 1 - fq : fr);
            }
        planlar.put(out, p);
        return p;
    }

    private void set(Plan p, int v, int i, float qv, float rv, float w) {
        int qi = (int) qv + c, ri = (int) rv + c;
        boolean ok = qi >= 0 && qi < n && ri >= 0 && ri < n;
        int lin = Math.min(Math.max(ri, 0), n - 1) * n + Math.min(Math.max(qi, 0), n - 1);
        float ww = ok ? w : 0f;
        if (v == 0) { p.l0[i] = lin; p.w0[i] = ww; } else if (v == 1) { p.l1[i] = lin; p.w1[i] = ww; } else { p.l2[i] = lin; p.w2[i] = ww; }
    }

    float[] kartezyen(float[] f, int out) {
        Plan p = plan(out);
        float[] img = new float[out * out];
        for (int i = 0; i < img.length; i++)
            img[i] = f[p.l0[i]] * p.w0[i] + f[p.l1[i]] * p.w1[i] + f[p.l2[i]] * p.w2[i];
        return img;
    }

    static float[] kalinlik(float[] x) {
        float[] h = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            if (x[i] > -0.8f) h[i] = 0.12f + 0.88f * Math.min(Math.max((x[i] + 0.6f) / 1.6f, 0f), 1f);
        }
        return h;
    }

    /** Kalınlığı yükseklik alanı sayıp normal, Lambert + Blinn–Phong ve kenar kırılması: önceden alfa çarpılmış RGBA. */
    static float[] buzGolge(float[] h, int S) {
        final float k = 7f;
        float lx = -0.45f, ly = -0.55f, lz = 0.70f;
        float ln = (float) Math.sqrt(lx * lx + ly * ly + lz * lz); lx /= ln; ly /= ln; lz /= ln;
        float hx = lx, hy = ly, hz = lz + 1f;
        float hn = (float) Math.sqrt(hx * hx + hy * hy + hz * hz); hx /= hn; hy /= hn; hz /= hn;
        float[] out = new float[S * S * 4];
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) {
                int i = y * S + x;
                float hv = h[i];
                float gx = (h[y * S + Math.min(x + 1, S - 1)] - h[y * S + Math.max(x - 1, 0)]) * 0.5f;
                float gy = (h[Math.min(y + 1, S - 1) * S + x] - h[Math.max(y - 1, 0) * S + x]) * 0.5f;
                float nx = -k * gx, ny = -k * gy, nz = 1f;
                float nl = (float) Math.sqrt(nx * nx + ny * ny + nz * nz); nx /= nl; ny /= nl; nz /= nl;
                float diff = Math.max(nx * lx + ny * ly + nz * lz, 0f);
                float sp = Math.max(nx * hx + ny * hy + nz * hz, 0f);
                float spec = (float) Math.pow(sp, 30);
                float edge = Math.min(k * (float) Math.sqrt(gx * gx + gy * gy), 1f);
                float a = Math.min(Math.max((hv - 0.03f) / 0.08f, 0f), 1f); a = a * a * (3 - 2 * a);
                float lum = 0.22f + 0.30f * hv + 0.55f * edge + 0.22f * diff + 0.65f * spec;
                float mix = Math.min(Math.max(lum, 0f), 1f);
                float r = (0.35f * (1 - mix) + 0.93f * mix) * lum;
                float g = (0.58f * (1 - mix) + 0.97f * mix) * lum;
                float b = (0.95f * (1 - mix) + 1.00f * mix) * lum;
                float alpha = a * (0.55f + 0.45f * Math.min(edge + hv, 1f));
                out[i * 4] = Math.min(r * alpha, 1.5f);
                out[i * 4 + 1] = Math.min(g * alpha, 1.5f);
                out[i * 4 + 2] = Math.min(b * alpha, 1.5f);
                out[i * 4 + 3] = Math.min(alpha, 1f);
            }
        return out;
    }

    /** GPU dokusu: S×S RGBA8, kristal ortada (kenarda bulanıklık payı), rgb/1.5 ölçekli önceden çarpılmış. */
    byte[] sprite(float[] x, int S) {
        int inner = (int) (S / 1.4f) / 2 * 2;
        float[] rgba = buzGolge(kartezyen(kalinlik(x), inner), inner);
        byte[] b = new byte[S * S * 4];
        int o = (S - inner) / 2;
        for (int y = 0; y < inner; y++)
            for (int xx = 0; xx < inner; xx++) {
                int si = (y * inner + xx) * 4, di = ((y + o) * S + xx + o) * 4;
                for (int ch = 0; ch < 3; ch++) b[di + ch] = (byte) Math.round(Math.min(rgba[si + ch] / 1.5f, 1f) * 255f);
                b[di + 3] = (byte) Math.round(rgba[si + 3] * 255f);
            }
        return b;
    }

    /** Ekranda gösterim / PNG: saydam=true ise düz alfa, değilse koyu gece arka planı. */
    Bitmap bitmap(float[] x, int S, boolean saydam) {
        float[] rgba = buzGolge(kartezyen(kalinlik(x), S), S);
        int[] px = new int[S * S];
        for (int i = 0; i < S * S; i++) {
            float a = rgba[i * 4 + 3];
            float r, g, b;
            int A;
            if (saydam) {
                float inv = a > 1e-4f ? 1f / a : 0f;
                r = rgba[i * 4] * inv; g = rgba[i * 4 + 1] * inv; b = rgba[i * 4 + 2] * inv; A = Math.round(a * 255f);
            } else {
                r = rgba[i * 4] + (1 - a) * 0.03f; g = rgba[i * 4 + 1] + (1 - a) * 0.05f; b = rgba[i * 4 + 2] + (1 - a) * 0.11f; A = 255;
            }
            px[i] = (A << 24) | (cl(r) << 16) | (cl(g) << 8) | cl(b);
        }
        return Bitmap.createBitmap(px, S, S, Bitmap.Config.ARGB_8888);
    }

    private static int cl(float v) { return Math.min(255, Math.max(0, Math.round(v * 255f))); }

    float dolgunluk(float[] x) {
        int say = 0;
        for (float v : x) if (v > -0.8f) say++;
        int rt = 56;
        return say / (float) (3 * rt * rt + 3 * rt + 1);
    }
}
