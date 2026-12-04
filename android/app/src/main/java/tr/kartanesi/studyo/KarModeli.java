package tr.kartanesi.studyo;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * Colab'da eğitilen koşullu difüzyon modeli (altıgen U-Net, v-tahmini, kosinüs takvimi) — telefonun CPU'sunda ONNX Runtime ile.
 * Örnekleme: DDIM + sınıflandırıcısız rehberlik + her adımda D6 simetri projeksiyonu (Colab'daki generate() ile aynı).
 */
final class KarModeli implements AutoCloseable {
    interface Ilerleme { void adim(int i, int toplam); }
    interface Iptal { boolean mi(); }

    final OrtEnvironment env;
    final OrtSession sess;
    final int N, hexR;
    final float[] mu = new float[2], sd = new float[2];
    final float[][] egri;         // (φ, D_f) morfoloji eğrisi: plaka → eğrelti
    final Altigen hex;
    String motor = "";

    KarModeli(Context ctx) throws Exception {
        File dis = ctx.getExternalFilesDir(null);
        File modelDosya = dis != null ? new File(dis, "kar_net.onnx") : null;     // adb ile güncellenmiş model
        File metaDosya = dis != null ? new File(dis, "kar_meta.json") : null;
        if (modelDosya == null || !modelDosya.exists()) {
            modelDosya = new File(ctx.getFilesDir(), "kar_net.onnx");
            long boy = -1;
            try (android.content.res.AssetFileDescriptor fd = ctx.getAssets().openFd("kar_net.onnx")) { boy = fd.getLength(); } catch (Exception ignored) { }
            // uygulama yeni modelle güncellendiyse (boyut farklı) eski kopyayı değiştir
            if (!modelDosya.exists() || modelDosya.length() < 1000 || (boy > 0 && modelDosya.length() != boy)) kopyala(ctx, "kar_net.onnx", modelDosya);
        }
        String metaJson = (metaDosya != null && metaDosya.exists()) ? oku(new java.io.FileInputStream(metaDosya)) : oku(ctx.getAssets().open("kar_meta.json"));
        JSONObject m = new JSONObject(metaJson);
        N = m.getInt("N"); hexR = m.getInt("HEX_R");
        JSONArray a = m.getJSONArray("COND_MU"), b = m.getJSONArray("COND_SD");
        for (int i = 0; i < 2; i++) { mu[i] = (float) a.getDouble(i); sd[i] = (float) b.getDouble(i); }
        JSONArray cv = m.getJSONArray("CURVE");
        egri = new float[cv.length()][2];
        for (int i = 0; i < cv.length(); i++) { egri[i][0] = (float) cv.getJSONArray(i).getDouble(0); egri[i][1] = (float) cv.getJSONArray(i).getDouble(1); }
        hex = new Altigen(N, hexR);
        env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions so = new OrtSession.SessionOptions();
        int cekirdek = Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors() / 2));
        so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        so.setIntraOpNumThreads(cekirdek);        // ölçüm (Exynos 1580): CPU 4 iş parçacığı 721 ms/adım, XNNPACK 1816 ms
        OrtSession s0 = env.createSession(modelDosya.getAbsolutePath(), so);
        String m0 = "CPU";
        sess = s0; motor = m0 + " · " + cekirdek + " çekirdek";
    }


    /** Geliştirici ölçümü: adb shell am start ... --ez bench true */
    static void bench(Context ctx) {
        try {
            File f = new File(ctx.getFilesDir(), "kar_net.onnx");
            if (!f.exists()) kopyala(ctx, "kar_net.onnx", f);
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            int nn = 128 * 128;
            float[] x = new float[nn];
            Random r = new Random(1);
            for (int i = 0; i < nn; i++) x[i] = (float) r.nextGaussian();
            String[] ad = {"cpu4", "cpu6", "cpu8", "xnn4", "xnn8"};
            for (String a : ad) {
                OrtSession.SessionOptions so = new OrtSession.SessionOptions();
                so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                int th = Integer.parseInt(a.substring(3));
                if (a.startsWith("xnn")) { HashMap<String, String> xo = new HashMap<>(); xo.put("intra_op_num_threads", "" + th); so.addXnnpack(xo); so.setIntraOpNumThreads(1); }
                else so.setIntraOpNumThreads(th);
                try (OrtSession s = env.createSession(f.getAbsolutePath(), so)) {
                    long best = Long.MAX_VALUE;
                    for (int k = 0; k < 3; k++) {
                        HashMap<String, OnnxTensor> in = new HashMap<>();
                        in.put("x", OnnxTensor.createTensor(env, FloatBuffer.wrap(x), new long[]{1, 1, 128, 128}));
                        in.put("t", OnnxTensor.createTensor(env, FloatBuffer.wrap(new float[]{0.5f}), new long[]{1}));
                        in.put("cond", OnnxTensor.createTensor(env, FloatBuffer.wrap(new float[]{0f, 0f}), new long[]{1, 2}));
                        in.put("drop", OnnxTensor.createTensor(env, FloatBuffer.wrap(new float[]{0f}), new long[]{1}));
                        long t0 = System.nanoTime();
                        try (OrtSession.Result res = s.run(in)) { }
                        best = Math.min(best, System.nanoTime() - t0);
                        for (OnnxTensor t : in.values()) t.close();
                    }
                    android.util.Log.i("kar", "BENCH " + a + " B=1: " + best / 1000000 + " ms");
                }
            }
        } catch (Throwable e) { android.util.Log.e("kar", "bench", e); }
    }

    private static void kopyala(Context ctx, String ad, File hedef) throws Exception {
        File tmp = new File(hedef.getPath() + ".tmp");
        try (InputStream in = ctx.getAssets().open(ad); OutputStream out = new FileOutputStream(tmp)) {
            byte[] buf = new byte[1 << 20];
            int k;
            while ((k = in.read(buf)) > 0) out.write(buf, 0, k);
        }
        if (!tmp.renameTo(hedef)) throw new Exception("model kopyalanamadı");
    }

    private static String oku(InputStream in) throws Exception {
        try (InputStream s = in; ByteArrayOutputStream o = new ByteArrayOutputStream()) {
            byte[] buf = new byte[8192];
            int k;
            while ((k = s.read(buf)) > 0) o.write(buf, 0, k);
            return o.toString(StandardCharsets.UTF_8.name());
        }
    }

    /** Nakaya diyagramının nitel eşlemesi: −15 °C civarı + yüksek nem → eğrelti dendrit; kuru hava → altıgen plaka. */
    static float nakayaQ(float T, float nem) {
        double delta = nem * Math.exp(-Math.pow((T + 15) / 4.0, 2));
        return (float) Math.min(Math.max(0.3 * nem + 0.7 * delta, 0), 1);
    }

    /** Dendritiklik q ∈ [0,1] -> ağın standartlaştırılmış koşulu (φ, D_f). */
    float[] kosul(float q, Random rnd) {
        q = Math.min(Math.max(q, 0f), 0.93f);
        int K = egri.length;
        float pos = q * (K - 1);
        int i0 = Math.min((int) pos, K - 2);
        float f = pos - i0;
        float phi = egri[i0][0] * (1 - f) + egri[i0 + 1][0] * f + (float) rnd.nextGaussian() * 0.03f;
        float df = egriDf(phi) + (float) rnd.nextGaussian() * 0.02f;
        return new float[]{(phi - mu[0]) / sd[0], (df - mu[1]) / sd[1]};
    }

    private float egriDf(float phi) {     // eğri φ'ye göre azalan sırada
        if (phi >= egri[0][0]) return egri[0][1];
        for (int i = 0; i < egri.length - 1; i++) {
            float p0 = egri[i][0], p1 = egri[i + 1][0];
            if (phi <= p0 && phi >= p1) { float f = (p0 - phi) / (p0 - p1); return egri[i][1] * (1 - f) + egri[i + 1][1] * f; }
        }
        return egri[egri.length - 1][1];
    }

    private static float[] alphaSigma(double t) {
        double a = (t + 0.008) / 1.008 * Math.PI / 2;
        return new float[]{(float) Math.cos(a), (float) Math.sin(a)};
    }

    /** Bir kar tanesi üretir. Dönüş: N×N ağ uzayı ([-1,1], -1 = kristal yok) ya da iptalde null. */
    float[] uret(float[] kosul, int adim, float w, float sym, long tohum, Ilerleme il, Iptal ip) throws Exception {
        final int nn = N * N;
        Random rnd = new Random(tohum);
        float[] x = new float[nn], x0 = new float[nn], tmp = new float[nn], v = new float[nn];
        for (int i = 0; i < nn; i++) x[i] = (float) rnd.nextGaussian();
        boolean cfg = Math.abs(w - 1f) > 1e-3f;
        int B = cfg ? 2 : 1;
        float[] xb = new float[B * nn], tb = new float[B], cb = new float[B * 2], db = new float[B], vb = new float[B * nn];
        for (int k = 0; k < B; k++) { cb[2 * k] = kosul[0]; cb[2 * k + 1] = kosul[1]; db[k] = k; }   // k=1: koşulsuz
        for (int s = 0; s < adim; s++) {
            long t0ns = System.nanoTime();
            if (ip != null && ip.mi()) return null;
            double t = 1.0 - (double) s / adim, tn = 1.0 - (double) (s + 1) / adim;
            float[] as = alphaSigma(t), asn = alphaSigma(tn);
            for (int k = 0; k < B; k++) { System.arraycopy(x, 0, xb, k * nn, nn); tb[k] = (float) t; }
            Map<String, OnnxTensor> in = new HashMap<>();
            OnnxTensor tx = OnnxTensor.createTensor(env, FloatBuffer.wrap(xb), new long[]{B, 1, N, N});
            OnnxTensor tt = OnnxTensor.createTensor(env, FloatBuffer.wrap(tb), new long[]{B});
            OnnxTensor tc = OnnxTensor.createTensor(env, FloatBuffer.wrap(cb), new long[]{B, 2});
            OnnxTensor td = OnnxTensor.createTensor(env, FloatBuffer.wrap(db), new long[]{B});
            in.put("x", tx); in.put("t", tt); in.put("cond", tc); in.put("drop", td);
            try (OrtSession.Result r = sess.run(in)) {
                FloatBuffer fb = ((OnnxTensor) r.get(0)).getFloatBuffer();
                fb.get(vb);
            } finally { tx.close(); tt.close(); tc.close(); td.close(); }
            if (cfg) for (int i = 0; i < nn; i++) { float vc = vb[i], vu = vb[nn + i]; v[i] = vu + w * (vc - vu); }
            else System.arraycopy(vb, 0, v, 0, nn);
            float a = as[0], sg = as[1];
            for (int i = 0; i < nn; i++) {
                float p = a * x[i] - sg * v[i];
                p = Math.min(Math.max(p, -1f), 1f);
                x0[i] = hex.hexmask[i] > 0 ? p : -1f;
            }
            if (sym > 0) {
                hex.simetrize(x0, tmp);
                for (int i = 0; i < nn; i++) x0[i] = (1 - sym) * x0[i] + sym * tmp[i];
            }
            for (int i = 0; i < nn; i++) {
                float eps = (x[i] - a * x0[i]) / sg;
                x[i] = asn[0] * x0[i] + asn[1] * eps;
            }
            if (il != null) il.adim(s + 1, adim);
            if (s == 0) android.util.Log.i("kar", "adım süresi (ms, B=" + B + "): " + (System.nanoTime() - t0ns) / 1000000);
        }
        return x0;
    }

    @Override public void close() { try { sess.close(); } catch (Exception ignored) { } }
}
