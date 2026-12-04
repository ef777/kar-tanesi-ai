package tr.kartanesi.studyo;

import android.content.Context;
import android.graphics.Bitmap;
import android.util.Log;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.ConcurrentLinkedQueue;

/** Arka planda sinir ağıyla sürekli yeni kar tanesi üretir; her taneyi diske (banka) yazar ve çizime yollar. */
final class Uretici extends Thread {
    static final int SPRITE = 256, BANKA_MAX = 63;

    static final class Tane {
        float[] x; byte[] sprite; Bitmap onizleme; float dolgunluk; String bilgi;
    }

    interface Dinleyici { void yeniTane(Tane t); }

    private final Context ctx;
    private final Ayarlar ay;
    final ConcurrentLinkedQueue<Tane> kuyruk = new ConcurrentLinkedQueue<>();
    private final Dinleyici dinleyici;
    private volatile boolean calis = true;
    volatile KarModeli model;
    volatile Altigen hex;
    private final Random rnd = new Random();

    Uretici(Context ctx, Ayarlar ay, Dinleyici d) {
        super("kar-uretici");
        this.ctx = ctx.getApplicationContext(); this.ay = ay; this.dinleyici = d;
        setPriority(Thread.MIN_PRIORITY + 1);
    }

    void durdur() { calis = false; interrupt(); }

    private File bankaDir() {
        File d = new File(ctx.getFilesDir(), "banka");
        d.mkdirs();
        return d;
    }

    @Override public void run() {
        try {
            ay.durum = "Sinir ağı yükleniyor…";
            hex = new Altigen(128, 63);
            // 1) önceki oturumlarda üretilmiş taneler: anında kar yağışı
            File[] eski = bankaDir().listFiles((dd, n) -> n.endsWith(".bin"));
            if (eski != null) {
                Arrays.sort(eski, (p, q) -> Long.compare(p.lastModified(), q.lastModified()));
                int bas = Math.max(0, eski.length - BANKA_MAX);
                for (int i = 0; i < eski.length; i++) {
                    if (i < bas) { eski[i].delete(); continue; }
                    if (!calis) return;
                    float[] x = yukle(eski[i]);
                    if (x != null) gonder(tane(x, "kayıtlı tane"));
                }
            }
            model = new KarModeli(ctx);
            ay.motor = "ONNX Runtime " + model.motor;
            ay.durum = "Hazır";
            // 2) canlı üretim döngüsü
            while (calis) {
                if (!ay.canliUretim && !ay.hemenUret) { ay.durum = "Canlı üretim duraklatıldı"; Thread.sleep(300); continue; }
                ay.hemenUret = false;
                float T = ay.sicaklik, nem = ay.nem, sym = ay.simetri;
                int adim = ay.adim(); float w = ay.rehberlik();
                if (ay.bankaSayi < 6) { adim = 14; w = 1f; }      // banka boşken önce hızlı taneler: kar yağışı çabuk dolsun
                float q = KarModeli.nakayaQ(T, nem);
                float[] kosul = model.kosul(q, rnd);
                long t0 = System.currentTimeMillis();
                final long bas = t0;
                ay.ilerleme = 0f;
                float[] x = model.uret(kosul, adim, w, sym, rnd.nextLong(), (i, n) -> {
                    ay.ilerleme = i / (float) n;
                    long gecen = System.currentTimeMillis() - bas;
                    long kalan = i > 0 ? gecen * (n - i) / i / 1000 : 0;
                    ay.durum = String.format(Locale.ROOT, "Sinir ağı yazıyor %d/%d · ~%d sn", i, n, kalan);
                }, () -> !calis);
                if (x == null) break;
                float sn = (System.currentTimeMillis() - t0) / 1000f;
                String bilgi = String.format(new Locale("tr"), "%.0f °C · nem %.2f · λ=%.2f · %d adım · %.0f sn", T, nem, sym, adim, sn);
                kaydet(x);
                gonder(tane(x, bilgi));
                ay.durum = String.format(new Locale("tr"), "Yeni tane hazır (%.0f sn)", sn);
            }
        } catch (InterruptedException ignored) {
        } catch (Throwable e) {
            Log.e("kar", "üretici hatası", e);
            ay.durum = "Hata: " + e.getMessage();
        }
    }

    private Tane tane(float[] x, String bilgi) {
        Tane t = new Tane();
        t.x = x; t.sprite = hex.sprite(x, SPRITE); t.dolgunluk = hex.dolgunluk(x);
        t.onizleme = hex.bitmap(x, 320, false);
        t.bilgi = bilgi + String.format(new Locale("tr"), " · φ≈%.2f", t.dolgunluk);
        return t;
    }

    private void gonder(Tane t) {
        kuyruk.add(t);
        if (dinleyici != null) dinleyici.yeniTane(t);
    }

    private void kaydet(float[] x) {
        try {
            byte[] b = new byte[x.length];
            for (int i = 0; i < x.length; i++) b[i] = (byte) Math.round((Math.min(Math.max(x[i], -1f), 1f) + 1f) * 127.5f);
            File f = new File(bankaDir(), "kar_" + System.currentTimeMillis() + ".bin");
            try (FileOutputStream o = new FileOutputStream(f)) { o.write(b); }
            File[] hep = bankaDir().listFiles((dd, n) -> n.endsWith(".bin"));
            if (hep != null && hep.length > BANKA_MAX) {
                Arrays.sort(hep, (p, q) -> Long.compare(p.lastModified(), q.lastModified()));
                for (int i = 0; i < hep.length - BANKA_MAX; i++) hep[i].delete();
            }
        } catch (Exception e) { Log.w("kar", "kaydedilemedi", e); }
    }

    private static float[] yukle(File f) {
        try (FileInputStream in = new FileInputStream(f)) {
            byte[] b = new byte[128 * 128];
            int k = 0, r;
            while (k < b.length && (r = in.read(b, k, b.length - k)) > 0) k += r;
            if (k != b.length) return null;
            float[] x = new float[b.length];
            for (int i = 0; i < b.length; i++) x[i] = (b[i] & 0xff) / 127.5f - 1f;
            return x;
        } catch (Exception e) { return null; }
    }
}
