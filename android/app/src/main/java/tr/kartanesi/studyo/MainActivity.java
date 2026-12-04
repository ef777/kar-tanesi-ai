package tr.kartanesi.studyo;

import android.app.Activity;
import android.content.ContentValues;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.media.MediaPlayer;
import android.net.Uri;
import android.opengl.GLSurfaceView;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import java.io.OutputStream;
import java.util.Locale;

public class MainActivity extends Activity {
    private final Ayarlar ay = new Ayarlar();
    private GLSurfaceView glView;
    private Uretici uretici;
    private MediaPlayer muzik;
    private boolean muzikAcik = true;
    private TextView durum, taneBilgi;
    private ProgressBar bar;
    private ImageView onizleme;
    private ScrollView panel;
    private volatile Uretici.Tane sonTane;
    private final Handler ui = new Handler(Looper.getMainLooper());

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        FrameLayout kok = new FrameLayout(this);
        kok.setBackgroundColor(Color.BLACK);

        uretici = new Uretici(this, ay, t -> { sonTane = t; ui.post(this::onizlemeGuncelle); });
        glView = new GLSurfaceView(this);
        glView.setEGLContextClientVersion(3);
        glView.setPreserveEGLContextOnPause(true);
        glView.setRenderer(new KarRenderer(this, ay, uretici));
        kok.addView(glView, new FrameLayout.LayoutParams(-1, -1));

        // durum satırı (sol üst)
        LinearLayout ust = new LinearLayout(this);
        ust.setOrientation(LinearLayout.VERTICAL);
        ust.setPadding(dp(14), dp(10), dp(14), dp(10));
        durum = metin("", 12); durum.setShadowLayer(4, 0, 0, Color.BLACK);
        bar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        bar.setMax(1000);
        ust.addView(durum);
        ust.addView(bar, new LinearLayout.LayoutParams(dp(220), dp(6)));
        kok.addView(ust, new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.START));

        // ayar düğmesi (sağ alt)
        Button ayarBtn = new Button(this);
        ayarBtn.setText("❄  Ayarlar");
        ayarBtn.setTextColor(Color.WHITE); ayarBtn.setAllCaps(false);
        ayarBtn.setBackground(yuvarlak(0x660A1430, 0x88AACCFF));
        FrameLayout.LayoutParams lpB = new FrameLayout.LayoutParams(-2, dp(44), Gravity.BOTTOM | Gravity.END);
        lpB.setMargins(dp(12), dp(12), dp(16), dp(14));
        kok.addView(ayarBtn, lpB);

        panel = panelKur();
        panel.setVisibility(View.GONE);
        int genislik = Math.min(dp(360), (int) (getResources().getDisplayMetrics().widthPixels * 0.42f));
        FrameLayout.LayoutParams lpP = new FrameLayout.LayoutParams(genislik, -1, Gravity.END);
        kok.addView(panel, lpP);
        ayarBtn.setOnClickListener(v -> panel.setVisibility(panel.getVisibility() == View.VISIBLE ? View.GONE : View.VISIBLE));
        glView.setOnClickListener(v -> panel.setVisibility(View.GONE));

        setContentView(kok);
        tamEkran();
        if (getIntent().getBooleanExtra("bench", false)) new Thread(() -> KarModeli.bench(this)).start();
        else uretici.start();
        ui.post(durumDongu);
        try {
            muzik = MediaPlayer.create(this, R.raw.jingle);
            if (muzik != null) { muzik.setLooping(true); muzik.setVolume(0.8f, 0.8f); }
        } catch (Exception ignored) { }
    }

    private final Runnable durumDongu = new Runnable() {
        @Override public void run() {
            durum.setText(String.format(new Locale("tr"), "%s\nbanka: %d kar tanesi · %.0f fps · %s",
                    ay.durum, ay.bankaSayi, ay.fps, ay.motor.isEmpty() ? "yükleniyor" : ay.motor));
            bar.setProgress((int) (ay.ilerleme * 1000));
            ui.postDelayed(this, 250);
        }
    };

    private void onizlemeGuncelle() {
        Uretici.Tane t = sonTane;
        if (t == null || onizleme == null) return;
        onizleme.setImageBitmap(t.onizleme);
        taneBilgi.setText(t.bilgi);
    }

    // ---------------------------------------------------------------- panel
    private ScrollView panelKur() {
        ScrollView sv = new ScrollView(this);
        sv.setBackground(yuvarlak(0xE00A1020, 0x334466AA));
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.VERTICAL);
        l.setPadding(dp(16), dp(14), dp(16), dp(24));
        sv.addView(l);

        l.addView(baslik("Kar Tanesi YZ"));
        TextView ac = metin("Her kristali, fizikten öğrenen difüzyon sinir ağı bu telefonda canlı olarak üretiyor. " +
                "Taneler Kolmogorov türbülanslı rüzgârda düşüyor.", 11);
        ac.setTextColor(0xFF9FB0D0); l.addView(ac);

        l.addView(baslik("Yeni kar taneleri (Nakaya)"));
        onizleme = new ImageView(this);
        onizleme.setBackgroundColor(0xFF070D1C);
        l.addView(onizleme, new LinearLayout.LayoutParams(-1, dp(150)));
        onizleme.setScaleType(ImageView.ScaleType.FIT_CENTER);
        taneBilgi = metin("Henüz tane yok", 11); taneBilgi.setTextColor(0xFFB8C8E8); l.addView(taneBilgi);
        kaydirici(l, "Sıcaklık", -22, -10, ay.sicaklik, "%.1f °C", v -> ay.sicaklik = v);
        kaydirici(l, "Nem (aşırı doygunluk)", 0, 1, ay.nem, "%.2f", v -> ay.nem = v);
        kaydirici(l, "Simetri λ (0 = ham ağ, 1 = kusursuz)", 0, 1, ay.simetri, "%.2f", v -> ay.simetri = v);
        kaydirici(l, "Kalite (0 hızlı · 1 normal · 2 yüksek)", 0, 2, ay.kalite, "%.0f", v -> ay.kalite = Math.round(v));
        anahtar(l, "Canlı üretim (sürekli yeni tane)", ay.canliUretim, v -> ay.canliUretim = v);
        LinearLayout dugmeler = new LinearLayout(this);
        dugmeler.addView(dugme("Şimdi üret", v -> { ay.hemenUret = true; Toast.makeText(this, "Sıradaki tane bu ayarlarla üretilecek", Toast.LENGTH_SHORT).show(); }), new LinearLayout.LayoutParams(0, -2, 1));
        dugmeler.addView(dugme("PNG kaydet", v -> pngKaydet()), new LinearLayout.LayoutParams(0, -2, 1));
        l.addView(dugmeler);

        l.addView(baslik("Kar yağışı"));
        kaydirici(l, "Yakın tane sayısı", 30, 600, ay.yakinSayi, "%.0f", v -> ay.yakinSayi = Math.round(v));
        kaydirici(l, "Uzak kar", 0, 3200, ay.uzakSayi, "%.0f", v -> ay.uzakSayi = Math.round(v));
        kaydirici(l, "Rüzgâr", 0, 3, ay.ruzgar, "%.1f m/s", v -> ay.ruzgar = v);
        kaydirici(l, "Türbülans", 0, 1, ay.turbulans, "%.2f", v -> ay.turbulans = v);
        kaydirici(l, "Tane büyütme", 4, 30, ay.buyutme, "%.0f×", v -> ay.buyutme = v);
        kaydirici(l, "Zaman (ağır çekim)", 0.1f, 1.5f, ay.agirCekim, "%.2f×", v -> ay.agirCekim = v);
        kaydirici(l, "Alan derinliği bulanıklığı", 0, 0.02f, ay.bulaniklik, "%.3f", v -> ay.bulaniklik = v);
        anahtar(l, "Noel sahnesi (kapalı: gece göğü)", ay.noelSahnesi, v -> ay.noelSahnesi = v);
        anahtar(l, "Müzik: Jingle Bells", true, v -> { muzikAcik = v; if (muzik == null) return; if (v) muzik.start(); else muzik.pause(); });
        TextView not = metin("Video kaydı için Samsung ekran kaydediciyi (Hızlı panel → Ekran kaydedici, \"Medya sesleri\") kullanın.", 10);
        not.setTextColor(0xFF7F90B0); not.setPadding(0, dp(12), 0, 0);
        l.addView(not);
        return sv;
    }

    interface F { void al(float v); }
    interface B { void al(boolean v); }

    private void kaydirici(LinearLayout l, String ad, float min, float max, float bas, String fmt, F f) {
        TextView t = metin("", 12);
        t.setPadding(0, dp(8), 0, 0);
        SeekBar s = new SeekBar(this);
        s.setMax(1000);
        s.setProgress(Math.round((bas - min) / (max - min) * 1000));
        t.setText(ad + ":  " + String.format(new Locale("tr"), fmt, bas));
        s.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar sb, int p, boolean u) {
                float v = min + (max - min) * p / 1000f;
                t.setText(ad + ":  " + String.format(new Locale("tr"), fmt, v));
                f.al(v);
            }
            @Override public void onStartTrackingTouch(SeekBar sb) { }
            @Override public void onStopTrackingTouch(SeekBar sb) { }
        });
        l.addView(t); l.addView(s);
    }

    private void anahtar(LinearLayout l, String ad, boolean bas, B f) {
        Switch s = new Switch(this);
        s.setText(ad); s.setTextColor(0xFFDDE8FF); s.setChecked(bas);
        s.setPadding(0, dp(10), 0, 0);
        s.setOnCheckedChangeListener((v, c) -> f.al(c));
        l.addView(s);
    }

    private Button dugme(String ad, View.OnClickListener c) {
        Button b = new Button(this);
        b.setText(ad); b.setAllCaps(false); b.setTextColor(Color.WHITE);
        b.setBackground(yuvarlak(0x553355AA, 0x887FD4FF));
        b.setOnClickListener(c);
        return b;
    }

    private TextView baslik(String s) {
        TextView t = metin(s, 15);
        t.setTextColor(0xFF7FD4FF);
        t.setPadding(0, dp(16), 0, dp(4));
        t.setTypeface(t.getTypeface(), android.graphics.Typeface.BOLD);
        return t;
    }

    private TextView metin(String s, int sp) {
        TextView t = new TextView(this);
        t.setText(s); t.setTextColor(0xFFE8F0FF);
        t.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        return t;
    }

    private GradientDrawable yuvarlak(int dolgu, int kenar) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(dolgu); g.setCornerRadius(dp(14)); g.setStroke(dp(1), kenar);
        return g;
    }

    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    // ---------------------------------------------------------------- PNG
    private void pngKaydet() {
        Uretici.Tane t = sonTane;
        Altigen hex = uretici.hex;
        if (t == null || hex == null) { Toast.makeText(this, "Önce bir kar tanesi üretilmeli", Toast.LENGTH_SHORT).show(); return; }
        Toast.makeText(this, "Kaydediliyor…", Toast.LENGTH_SHORT).show();
        new Thread(() -> {
            String mesaj;
            try {
                Bitmap bmp = hex.bitmap(t.x, 1024, true);
                String ad = "kar_tanesi_" + System.currentTimeMillis() + ".png";
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.Images.Media.DISPLAY_NAME, ad);
                cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
                if (Build.VERSION.SDK_INT >= 29) cv.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/KarTanesi");
                Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
                try (OutputStream o = getContentResolver().openOutputStream(uri)) { bmp.compress(Bitmap.CompressFormat.PNG, 100, o); }
                mesaj = "Galeri → Pictures/KarTanesi/" + ad;
            } catch (Exception e) { mesaj = "Kaydedilemedi: " + e.getMessage(); }
            final String m = mesaj;
            ui.post(() -> Toast.makeText(this, m, Toast.LENGTH_LONG).show());
        }).start();
    }

    // ---------------------------------------------------------------- yaşam döngüsü
    private void tamEkran() {
        if (Build.VERSION.SDK_INT >= 30) {
            WindowInsetsController c = getWindow().getInsetsController();
            if (c != null) {
                c.hide(WindowInsets.Type.statusBars() | WindowInsets.Type.navigationBars());
                c.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            }
        } else {
            getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY);
        }
    }

    @Override public void onWindowFocusChanged(boolean f) { super.onWindowFocusChanged(f); if (f) tamEkran(); }

    @Override protected void onResume() {
        super.onResume(); glView.onResume();
        if (muzik != null && muzikAcik) muzik.start();
    }

    @Override protected void onPause() {
        glView.onPause();
        if (muzik != null && muzik.isPlaying()) muzik.pause();
        super.onPause();
    }

    @Override protected void onDestroy() {
        uretici.durdur();
        if (muzik != null) muzik.release();
        ui.removeCallbacksAndMessages(null);
        super.onDestroy();
    }
}
