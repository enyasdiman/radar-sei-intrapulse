# Radar / EH Odaklı Darbe İçi SEI ve UMOP Analizi (`radar-sei-intrapulse`)

![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![MATLAB R2020b+](https://img.shields.io/badge/MATLAB-R2020b%2B-e16737.svg)
![Veri Standardı: SigMF](https://img.shields.io/badge/IQ%20Veri-SigMF%20cf32__le-009E73.svg)

Bu açık kaynak proje, **Elektronik Harp (EH / ESM / ELINT)** alıcılarında aynı üretici bandından çıkmış ve **nominal Darbe Tanımlama Kelimeleri (PDW: Taşıyıcı Frekans $f_c$, Darbe Genişliği $\tau_p = 4\,\mu\text{s}$, LFM Bant Genişliği $B = 10\,\text{MHz}$)** birebir aynı olan $K=6$ farklı X-Bant darbeli radar vericisini **Darbe İçi İstemsiz Modülasyon (UMOP - Unintentional Modulation on Pulse)** kusurlarından ayırt eden uçtan uca bir **Specific Emitter Identification (SEI)** sistemidir.

---

## 1. Problem Tanımı ve Fiziksel Donanım Kusurları

Klasik ESM sistemleri radarları PDW parametreleriyle (RF, PW, PRI, DOA) kümeleyerek *radar tipini* bulur; ancak aynı filodaki iki özdeş platformu (ör. iki ayrı savaş uçağı veya iki ayrı sahil gözetleme radarı) birbirinden ayıramaz. **SEI**, verici RF zincirindeki kaçınılmaz üretim toleranslarını parmak izi olarak kullanır:

1. **Modülatör Yükselme / Kapanma Geçici Rejimi (Turn-On/Off Transient):** Anahtarlama katının 2. derece sönüm oranı ($\zeta_k$) ve doğal açısal frekansı ($\omega_{n,k}$) darbe başında özgün aşım (*overshoot*) ve çınlama (*ringing*) oluşturur:
   $$a_{\text{rise}}(t) = 1 - \frac{e^{-\zeta_k \omega_{n,k} t}}{\sqrt{1-\zeta_k^2}} \sin\!\left(\omega_{d,k} t + \arccos\zeta_k\right)$$
2. **Güç Yükselteci (TWTA / GaN SSPA) Doğrusal Olmama (Saleh Modeli):** Genlik sıkışması (AM/AM) ve zarfa bağlı parazitik faz dönüşümü (AM/PM):
   $$A(r) = \frac{\alpha_a r}{1 + \beta_a r^2}, \qquad \Phi(r) = \frac{\alpha_\phi r^2}{1 + \beta_\phi r^2}$$
3. **Parazitik Frekans Çökmesi (Frequency Droop) ve LFM Eğim Sapması:** Yüksek güçlü darbe süresince kapasitif yük boşalması ve termal sürüklenme kaynaklı $\Delta f_{\text{UMOP}}(t)$ izi.
4. **LO Faz Gürültüsü ve I/Q Diklik Hatası:** Wiener faz yürüyüşü ve dairesel olmayan (*non-circular*) karmaşık eşlenik bağlaşımı.

![Darbe İçi UMOP Fiziksel Kusurları](figures/fig1_umop_transients.png)

---

## 2. Sinyal İşleme ve Bispektrum Öznitelik Mimarisi

```mermaid
flowchart LR
    A["Ham I/Q Radar Darbesi\n(SigMF cf32_le / Sentetik)"] --> B["Enerji Normalizasyonu\n(Mesafeden Bağımsızlık)"]
    B --> C["Turn-On Geçici Rejim\nAşım, Çınlama & FFT"]
    B --> D["Nominal LFM De-Chirp\nz_dc(t) = r(t) · s_ref*(t)"]
    D --> E["3. Derece Polinom Faz Kalıntısı\nDroop & Kuadratik Eğrilik"]
    D --> F["3. Derece Bispektrum |B(f1,f2)|\n(AWGN Gürültü Bastırma)"]
    C & E & F --> G["34-B Birleşik SEI Vektörü\nRandom Forest / SVM / LDA"]
```

> **Neden Bispektrum ($B(f_1, f_2) = \mathbb{E}[X(f_1)X(f_2)X^*(f_1+f_2)]$)?**
> Simetrik toplanır beyaz Gauss gürültüsünün (AWGN) üçüncü derece kümülanı teorik olarak sıfırdır ($\kappa_3 = 0$). Buna karşılık TWTA/SSPA doğrusal olmaması kuadratik faz bağlaşımı ürettiği için düşük SNR altında dahi ayırt edici yüksek dereceli imza korunur.

![Bispektrum İmzaları](figures/fig2_bispectrum_signatures.png)

---

## 3. Deneysel Sonuçlar (6 Nominal Özdeş Verici)

| Darbe İçi SNR | Tam UMOP + Bispektrum (Random Forest) | Tam UMOP + Bispektrum (RBF-SVM) | Yalnız Zarf Geçici Rejimi (Baseline) |
| :---: | :---: | :---: | :---: |
| **0 dB** | %22.08 | %19.17 | %16.81 |
| **5 dB** | %41.39 | %28.06 | %18.19 |
| **10 dB** | **%60.69** | %33.06 | %23.06 |
| **15 dB** | **%76.67** | %43.75 | %27.78 |
| **20 dB** | **%87.92** | %55.56 | %41.94 |
| **25 dB** | **%92.50** | %67.08 | %56.39 |

![SEI Başarım Eğrisi ve Karmaşıklık Matrisi](figures/fig3_sei_snr_performance.png)

### MATLAB Doğrulama Çıktısı (Toolbox-Bağımsız Mahalanobis/LDA)
![MATLAB SEI Özeti](figures/fig4_matlab_ew_sei_summary.png)

---

## 4. Kurulum ve Çalıştırma

### Python Hattı ve SigMF Veri Üretimi
```bash
pip install -r requirements.txt
python src/intrapulse_sei.py
```
Çalıştırıldığında `data/sample_sigmf/xband_umop_radar_pulses.sigmf-data` ve `.sigmf-meta` açık kaynak dosyaları otomatik üretilir, doğrulanır ve `figures/` altındaki grafikler güncellenir. Gerçek SDR / ADS-B 1090 MHz veya açık kaynak SigMF kayıtlarınızı `src/sigmf_pulse_io.py` içindeki `load_pulses_from_sigmf()` fonksiyonu ile doğrudan yükleyebilirsiniz.

### MATLAB Hattı
```matlab
run('matlab/radar_intrapulse_sei.m')
```

## Lisans
Bu proje **MIT Lisansı** altında tamamen açık kaynaklıdır (`LICENSE`).
