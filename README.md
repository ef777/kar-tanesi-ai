# ❄ Kar Tanesi YZ · *Snowflake AI*

**Fizikten öğrenen bir sinir ağı, altıgen bir kafeste kar taneleri büyütüyor ve onları rüzgârlı bir Noel gecesine bırakıyor.**
*A neural network that learned from physics grows snowflakes on a hexagonal lattice and lets them fall into a windy Christmas night.*

[![Colab'da aç / Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ef777/kar-tanesi-ai/blob/main/kar_tanesi_ai.ipynb)
&nbsp;[🇹🇷 Türkçe](#-türkçe) · [🇬🇧 English](#-english)

<p align="center">
  <img src="medya/kar_yagisi.gif" width="720" alt="Sinir ağının ürettiği kar tanelerinin düştüğü Noel gecesi">
</p>

<p align="center">
  🎬 <a href="medya/kar_yagisi_onizleme.mp4"><b>Videoyu izle (sesli, 32 sn)</b></a> ·
  <a href="https://github.com/ef777/kar-tanesi-ai/releases/latest">Tam kalite video, model ve veri seti (Releases)</a>
</p>

---

## 🇹🇷 Türkçe

> Her kar tanesi, gökyüzünden yazılmış bir mektuptur.
> Hangi sıcaklıkta doğduğunu, ne kadar nemli bir bulutta büyüdüğünü,
> düşerken hangi rüzgârlara karıştığını kollarında taşır.
> Ukichiro Nakaya bunu 1930'larda söyledi; ben de o mektupları
> bir makineye okumayı ve yazmayı öğretmek istedim.

Ben bir fizik öğrencisiyim. Bu proje, kar tanesinin o bildik altı kollu güzelliğinin
arkasındaki fiziği gerçekten anlamak isteğinden doğdu. Sonra şu soruyu sordum:
*Bir sinir ağına rastgele resimler göstermek yerine fiziğin kendisini öğretirsem ne olur?*

Bu depoda o sorunun cevabı var. Tek bir Colab not defteri, bir kar tanesinin doğuşundan
yere düşüşüne kadar her şeyi baştan sona hesaplıyor.

### Yolculuk: buhardan kara

**1 · Fizik öğretmeni.** Kar tanesi buharın donmasıyla büyür. Uçlar buhara daha yakın olduğu için
daha hızlı büyür, bu da dallanmayı başlatır (Mullins–Sekerka kararsızlığı). Bunu
**Gravner–Griffeath mezoskopik kafes modeli** ile GPU üzerinde simüle ettim: buhar difüzyonu, sınır
tabakası, donma, bağlanma ve erime aynı denklemlerin içinde. Parametreleri değiştirince
aynı denklemlerden yıldız dendritler, sektörlü plakalar ve eğrelti dalları çıkıyor.

<p align="center"><img src="figurler/02_buyume_ve_buhar.png" width="900" alt="Bir kar tanesinin büyümesi ve etrafındaki buhar alanı"></p>

**2 · Veri seti.** Fizik modeliyle **11 324 kristal** büyüttüm. Her birinin dolgunluğunu (φ) ve kutu sayma
yöntemiyle fraktal boyutunu (D_f) ölçtüm. İlk eğitimde ince dendritlerin az olduğunu fark edince,
düşük buhar yoğunluğunda hedefli ek simülasyonlar yaptım ve nadir şekilleri eğitimde daha sık gösterdim.

<p align="center"><img src="figurler/03_veri_galerisi.png" width="900" alt="Fizik modelinin ürettiği eğitim verisi, plakadan dendrite"></p>

**3 · Sinir ağı.** Ağ, kristalin kendi yaşadığı yerde, yani **altıgen bir kafeste** çalışıyor. Böylece
60 derecelik dönmeler piksel kaybı olmadan tam olarak uygulanabiliyor (D₆ simetri grubu).

- **Model:** koşullu bir difüzyon modeli (yaklaşık 23 M parametreli altıgen U-Net).
- **Eğitim yöntemi:** v-tahmini, kosinüs gürültü takvimi ve sınıflandırıcısız yönlendirme.
- **Örnekleme:** DDIM; her adımda kristal, ayarlanabilir bir λ ağırlığıyla D₆ simetrisine doğru çekiliyor. λ küçükken doğanın küçük kusurları kalıyor, λ = 1'de kusursuz bir altıgen çıkıyor.
- **Eğitim süreci:** Colab'da tek bir A100 üzerinde 18 000 adım, ardından dendritçe zengin veriyle 8 000 adım ince ayar.

<p align="center"><img src="figurler/06_uretilen_galeri.png" width="900" alt="Sinir ağının ürettiği yeni kar taneleri"></p>

Aynı başlangıç gürültüsünden başlayıp yalnızca koşulu plakadan eğreltiye kaydırınca, kristal gözünüzün önünde
sürekli biçimde dönüşüyor:

<p align="center"><img src="figurler/07_morfoloji_haritasi.png" width="900" alt="Koşul kaydırılınca kristalin sürekli dönüşümü"></p>

**4 · Matematiksel sınav.** Güzel görünmek yetmez, ölçmek gerekir:

| Ölçü | Sonuç |
|---|---|
| İstenen ↔ üretilen dolgunluk (φ) korelasyonu | **r = 1.00** |
| İstenen ↔ üretilen fraktal boyut (D_f) korelasyonu | **r = 0.97** |
| Ortalama fraktal boyut, fizik ↔ ağ | **1.11 ↔ 1.11** |
| Simetri hatası, fizik ↔ ağ (λ = 0.85) | 0.180 ↔ 0.003 |
| Ezber testi, eşleştirilmiş d<sub>ağ</sub>/d<sub>veri</sub> medyanı | 0.70 (kopyaya yakın: %7) |

<p align="center"><img src="figurler/09_matematiksel_sinav.png" width="900" alt="Koşula uyum, fraktal boyut dağılımı ve ezber testi"></p>

**5 · Nakaya diyagramı.** Ağa sıcaklık ve nem verince, Nakaya'nın ünlü diyagramına nitel olarak benzeyen bir tablo
çiziyor: −15 °C ile yüksek nemde eğrelti dendritleri, kuru havada altıgen plakalar.

<p align="center"><img src="figurler/13_nakaya_izgarasi.png" width="640" alt="Ağın Nakaya diyagramı"></p>

**6 · Gökyüzü.** Taneler gerçekçi bir rüzgârda düşüyor:

- **Türbülans:** von Kármán / Kolmogorov enerji spektrumlu (k<sup>−5/3</sup>), diverjanssız bir türbülans alanı (Kraichnan rastgele Fourier modları). Üstüne Taylor'ın donmuş türbülans varsayımı ve Ornstein–Uhlenbeck rüzgâr sağanakları ekli.
- **Düşme hızı:** tek kristaller için ölçülen aralıkta, V<sub>t</sub> ≈ 0.30 D<sup>0.25</sup>(0.9 + 0.6φ) m/s.
- **Hareket:** sallanarak (flutter) dönen taneler.
- **Görüntü:** buz için ışık gölgelemesi, alan derinliği, hareket bulanıklığı ve tamamen kodla çizilmiş bir Noel gecesi.
- **Müzik:** kamu malı olan *Jingle Bells* (1857) melodisi, çan ve zil sesleri dahil, sayısal olarak sentezlendi. Videoda hazır kayıt kullanılmadı.

<p align="center"><img src="figurler/11_fizik_paneli.png" width="900" alt="Türbülans spektrumu, girdaplar, düşme hızı ve yörüngeler"></p>

**7 · Cebimde kar.** Eğitilen ağı ONNX'e çevirip bir Android uygulamasına koydum. Telefon, internet olmadan,
kendi işlemcisinde yeni kar taneleri yazıyor ve onları 60 fps'de, OpenGL ile aynı türbülanslı Noel gecesine yağdırıyor.

- **Ayarlar:** Sıcaklık, nem ve simetri kaydırıcılarıyla hangi kristalin doğacağını siz seçiyorsunuz.
- **Üretim süresi:** Hızlı modda bir tane yaklaşık 10 saniye, normal modda 30–50 saniye sürüyor (Exynos 1580).
- **Kaydetme:** Her yeni tane saydam PNG olarak kaydedilebiliyor.

<p align="center">
  <img src="medya/telefon_1.jpg" width="440" alt="Telefonda canlı kar yağışı">
  <img src="medya/telefon_2.jpg" width="440" alt="Telefonda üretilen yeni kar tanesi ve ayarlar">
</p>

APK [Releases](https://github.com/ef777/kar-tanesi-ai/releases/latest) sayfasında (`KarTanesiYZ.apk`, yalnızca arm64). Kaynak kodu `android/` klasöründe.

### Dürüst notlar

- **Fiziksel model:** Gravner–Griffeath *mezoskopik* bir modeldir. Gerçek kristal fiziğinin bütününü değil, temel mekanizmasını taşır. Ağ da iki boyutlu, tek kristal şekilleri öğreniyor.
- **Nakaya eşlemesi** sıcaklık ve nemden fizik parametrelerine *nitel* bir köprüdür. Bazı köşelerde, örneğin −21 °C ve −10 °C'de yüksek nemde, gerçek diyagramdan saparak dendrit üretiyor.
- **Ezber testi:** Ağın ürettiği taneler, eğitim örneklerinin birbirine olan uzaklığından biraz daha yakın duruyor (oran 0.70).
  - Bunun bir kısmı, üretilen tanelerin simetrize edilmesinden, eğitim verisinin ise doğal kusurlarını korumasından kaynaklanıyor.
  - Yan yana konunca taneler benzer ama aynı değil (bkz. `figurler/10_ezber_testi.png`). Yine de bu, daha sıkı bir testle sınanmayı hak ediyor.
- **En ince dendritler:** D_f > 1.4 kuyruğu ağda hâlâ biraz eksik.

### Çalıştırmak

1. Yukarıdaki **Open in Colab** düğmesine basın ve çalışma zamanı türü olarak **A100 GPU** seçin.
2. **Tümünü çalıştır.** Sıfırdan çalıştırmak (simülasyon, eğitim ve video) A100'de birkaç saat sürer.
3. **Hızlı yol:** [Releases](https://github.com/ef777/kar-tanesi-ai/releases/latest) sayfasından `veri_seti_v2.pt` ve `model_ckpt_v2.pt` dosyalarını indirip Google Drive'da `MyDrive/kar_tanesi_ai/` klasörüne koyun. Not defteri simülasyonu ve eğitimi atlayıp doğrudan sınav ve video aşamasına geçer.
4. **Kendi müziğiniz ya da arka planınız:** Aynı klasöre `muzik.mp3` veya `arka_plan.mp4` koyabilirsiniz.

### Depo içeriği

| Dosya | İçerik |
|---|---|
| `kar_tanesi_ai.ipynb` | Fizik simülasyonu → veri seti → D₆ difüzyon modeli → sınav → kar yağışı videosu |
| `figurler/` | Not defterinin ürettiği tüm şekiller |
| `medya/` | Videonun sıkıştırılmış önizlemesi ve GIF |
| `metrikler.json` | Sınav sonuçları |
| `android/` | Telefon uygulaması (Java, OpenGL ES 3, ONNX Runtime) |
| `araclar/` | Modeli telefona çeviren betikler (`v2_cevir.py`, `onnx_cevir.py`) ve Noel sahnesi + müzik sentezi (`noel.py`) |
| **Releases** | Tam kalite video, EMA model ağırlıkları, eğitim kontrol noktası, 11 324 kristallik veri seti, tüm çıktıların zip'i, Android APK |

**Uygulamayı derlemek:** Önce `kar_net.onnx` dosyasını üretip `android/app/src/main/assets/` içine koyun:
`python araclar/v2_cevir.py kar_tanesi_ema.pt veri_seti_v2.pt cikti/`. 88 MB olduğu için depoda yok.
Sonra JDK 17, Android SDK 36 ve Gradle 8.13 ile `android/` içinde `gradle assembleRelease` çalıştırın.

### Kullanılan araçlar ve kaynaklar

**Araçlar:** PyTorch, Google Colab (NVIDIA A100), NumPy, Matplotlib, OpenCV, imageio / FFmpeg.

**Kaynaklar:**
- J. Gravner & D. Griffeath, *Modeling snow crystal growth II: A mesoscopic lattice map with plausible dynamics*, Physica D 237 (2008).
- U. Nakaya, *Snow Crystals: Natural and Artificial*, Harvard University Press (1954).
- K. G. Libbrecht, *The physics of snow crystals*, Rep. Prog. Phys. 68 (2005).
- J. Ho, A. Jain, P. Abbeel, *Denoising Diffusion Probabilistic Models* (2020) · J. Song et al., *DDIM* (2021) · T. Salimans & J. Ho, *Progressive Distillation* (v-tahmini, 2022) · J. Ho & T. Salimans, *Classifier-Free Diffusion Guidance* (2022).
- R. H. Kraichnan, *Diffusion by a random velocity field*, Phys. Fluids 13 (1970) · A. N. Kolmogorov (1941).
- M. Kajikawa, *Measurement of falling velocity of individual snow crystals*, J. Meteor. Soc. Japan 50 (1972).

---

## 🇬🇧 English

> Every snowflake is a letter written by the sky.
> Its arms remember the temperature it was born in,
> the humidity of the cloud it grew through,
> and the winds it met on the way down.
> Ukichiro Nakaya said so in the 1930s; I wanted to teach a machine
> to both read and write those letters.

I am a physics student. This project grew out of wanting to truly understand the physics behind the
familiar six-armed beauty of a snowflake, and then asking one question:
*what happens if, instead of showing a neural network random pictures, I teach it the physics itself?*

This repository is the answer. A single Colab notebook computes everything, from a crystal's birth to the
moment it lands.

### The journey: from vapour to snow

**1 · The physics teacher.** A snowflake grows as vapour freezes onto it. Tips sit closer to the vapour and grow
faster, which starts branching (the Mullins–Sekerka instability). I simulate this on the GPU with the
**Gravner–Griffeath mesoscopic lattice model**: vapour diffusion, the boundary layer, freezing, attachment and
melting all live in the same equations. Change the parameters, and the same equations give stellar dendrites,
sectored plates and fern-like branches.

**2 · The dataset.** The physics model grew **11,324 crystals**. For each one I measured the filling fraction (φ) and the
box-counting fractal dimension (D_f). The first training run showed that thin dendrites were under-represented,
so I added targeted low-vapour simulations and showed rare shapes more often during training.

**3 · The neural network.** The network works where the crystal itself lives, on a **hexagonal lattice**, so 60° rotations are
applied exactly, with no pixel loss (the D₆ symmetry group).

- **Model:** a conditional diffusion model (a hexagonal U-Net with ~23 M parameters).
- **Training method:** v-prediction, a cosine noise schedule and classifier-free guidance.
- **Sampling:** DDIM; at each step the crystal is pulled towards D₆ symmetry with a tunable weight λ. Small λ keeps nature's small imperfections, while λ = 1 gives a perfect hexagon.
- **Training run:** 18,000 steps on a single Colab A100, then 8,000 fine-tuning steps on dendrite-enriched data.

Starting from the same noise and only sliding the condition from plate to fern, the crystal morphs continuously
(see `figurler/07_morfoloji_haritasi.png`).

**4 · The mathematical exam.** Looking pretty is not enough, so I measured:

| Metric | Result |
|---|---|
| Requested ↔ generated filling fraction (φ) correlation | **r = 1.00** |
| Requested ↔ generated fractal dimension (D_f) correlation | **r = 0.97** |
| Mean fractal dimension, physics ↔ network | **1.11 ↔ 1.11** |
| Symmetry error, physics ↔ network (λ = 0.85) | 0.180 ↔ 0.003 |
| Matched memorisation test, median d<sub>net</sub>/d<sub>data</sub> | 0.70 (near-copies: 7%) |

**5 · Nakaya diagram.** Given temperature and humidity, the network draws a table that qualitatively resembles Nakaya's
famous diagram: fern dendrites at −15 °C and high humidity, hexagonal plates in dry air.

**6 · The sky.** The flakes fall through realistic wind:

- **Turbulence:** a divergence-free turbulence field with a von Kármán / Kolmogorov energy spectrum (k<sup>−5/3</sup>), built from Kraichnan random Fourier modes. Taylor's frozen-turbulence hypothesis and Ornstein–Uhlenbeck gusts sit on top.
- **Fall speed:** within the measured range for single crystals, V<sub>t</sub> ≈ 0.30 D<sup>0.25</sup>(0.9 + 0.6φ) m/s.
- **Motion:** fluttering, rotating flakes.
- **Rendering:** ice shading, depth of field, motion blur and a Christmas night drawn entirely in code.
- **Music:** the public-domain *Jingle Bells* (1857) melody, with bells and sleigh bells, is synthesized numerically. No recording was used.

**7 · Snow in my pocket.** I converted the trained network to ONNX and put it in an Android app. With no internet, the
phone writes new snowflakes on its own CPU and lets them fall at 60 fps, with OpenGL, into the same turbulent Christmas night.

- **Settings:** temperature, humidity and symmetry sliders choose which crystal is born.
- **Generation time:** about 10 s per flake in fast mode and 30–50 s in normal mode (Exynos 1580).
- **Saving:** every new flake can be saved as a transparent PNG.

The APK is on the [Releases](https://github.com/ef777/kar-tanesi-ai/releases/latest) page (`KarTanesiYZ.apk`, arm64 only), and the source is in `android/`.
To build it yourself:

1. Generate `kar_net.onnx` with `araclar/v2_cevir.py` and put it into `android/app/src/main/assets/`.
2. Run `gradle assembleRelease` inside `android/` (JDK 17, Android SDK 36, Gradle 8.13).

### Honest notes

- **The physics model:** Gravner–Griffeath is a *mesoscopic* model. It captures the core mechanism, not the whole physics of real crystals, and the network learns two-dimensional, single-crystal shapes.
- **The Nakaya mapping** from temperature and humidity to physics parameters is *qualitative*. In some corners, for example −21 °C and −10 °C at high humidity, it departs from the real diagram and produces dendrites.
- **The memorisation test:** generated flakes sit a bit closer to the training set than training flakes sit to each other (ratio 0.70).
  - Part of that comes from the generated flakes being symmetrised while the data keeps its natural imperfections.
  - Side by side they are similar but not identical (see `figurler/10_ezber_testi.png`). Still, this deserves a stricter test.
- **The thinnest dendrites:** the D_f > 1.4 tail is still slightly under-produced.

### Running it

1. Click **Open in Colab** above and choose an **A100 GPU** runtime.
2. **Run all.** A full run from scratch (simulation, training and video) takes a few hours on an A100.
3. **Shortcut:** download `veri_seti_v2.pt` and `model_ckpt_v2.pt` from [Releases](https://github.com/ef777/kar-tanesi-ai/releases/latest) and put them in `MyDrive/kar_tanesi_ai/` on Google Drive. The notebook then skips simulation and training and goes straight to the exam and the video.
4. **Your own music or background:** drop `muzik.mp3` or `arka_plan.mp4` into the same folder.

### Tools and references

**Tools:** PyTorch, Google Colab (NVIDIA A100), NumPy, Matplotlib, OpenCV, imageio / FFmpeg. The references are listed in the Turkish section above. The notebook's comments and plots are in Turkish.

---

<p align="center"><sub>Kod MIT lisansıyla · Code under the MIT license · Gökyüzüne teşekkürler ❄</sub></p>
