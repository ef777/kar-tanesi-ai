package tr.kartanesi.studyo;

/** Arayüz (UI iş parçacığı) ile çizim/üretim iş parçacıkları arasında paylaşılan ayarlar. */
final class Ayarlar {
    // kar yağışı
    volatile int yakinSayi = 280;        // kameraya yakın, sinir ağı kristalleri
    volatile int uzakSayi = 1600;        // uzak kar (bulanık noktalar)
    volatile float ruzgar = 0.6f;        // ortalama rüzgâr [m/s]
    volatile float turbulans = 0.5f;     // türbülans şiddeti (u_rms çarpanı)
    volatile float buyutme = 16f;        // görünürlük için tane büyütme
    volatile float agirCekim = 0.6f;     // zaman ölçeği
    volatile float bulaniklik = 0.008f;  // mercek açıklığı (alan derinliği)
    volatile boolean noelSahnesi = true;
    // yeni kar taneleri (Nakaya)
    volatile float sicaklik = -15f;      // °C
    volatile float nem = 0.75f;          // 0..1
    volatile float simetri = 0.6f;       // D6 projeksiyonu λ
    volatile int kalite = 1;             // 0 hızlı, 1 normal, 2 yüksek
    volatile boolean canliUretim = true;
    volatile boolean hemenUret = false;
    // durum (çizim/üretim -> arayüz)
    volatile String durum = "Başlıyor…";
    volatile float ilerleme = 0f;
    volatile int bankaSayi = 0;
    volatile float fps = 0f;
    volatile String motor = "";

    int adim() { return kalite == 0 ? 14 : kalite == 1 ? 20 : 32; }
    float rehberlik() { return kalite == 0 ? 1f : 2f; }
}
