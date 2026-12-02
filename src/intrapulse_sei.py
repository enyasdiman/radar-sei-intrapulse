"""
Radar / EH Odaklı Darbe İçi SEI (Specific Emitter Identification) ve UMOP Analizi
=================================================================================
Aynı model ve aynı nominal PDW (Taşıyıcı Frekans, Darbe Genişliği, LFM Bant Genişliği)
parametrelerine sahip K = 6 farklı X-Bant radar vericisini darbe içi istemsiz modülasyon
(UMOP - Unintentional Modulation on Pulse) izlerinden ayırt eder:

1. Yükselme / Kapanma Geçici Rejim Zarfı (Turn-on/off Transient Overshoot & Ringing)
2. Güç Yükselteci (TWTA / GaN SSPA) Saleh AM/AM ve AM/PM Doğrusal Olmama Kusurları
3. Yük Çekmesi ve Termal Sürüklenme Kaynaklı Parazitik Frekans Çökmesi (Frequency Droop)
4. Yerel Osilatör (PLL/VCO) Faz Gürültüsü (Wiener Süreci)
5. I/Q Genlik ve Faz Dengesizliği
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy import signal, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

from sigmf_pulse_io import export_pulses_to_sigmf, load_pulses_from_sigmf


@dataclass(frozen=True)
class RadarEmitterProfile:
    """Nominal olarak aynı X-bant LFM darbeli radar ailesindeki tekil verici donanım izi."""
    name: str
    zeta: float               # Yükselme kenarı 2. derece sönüm oranı (küçükse daha fazla ringing)
    wn_mhz: float             # Yükselme kenarı doğal açısal frekansı [MHz]
    droop_khz: float          # Darbe boyunca parazitik frekans çökmesi / doğrusal olmayan kayma [kHz]
    chirp_quad_khz: float     # LFM eğimindeki parazitik 2. derece (kuadratik) sapma [kHz]
    saleh_alpha_a: float      # Saleh AM/AM kazanç katsayısı
    saleh_beta_a: float       # Saleh AM/AM doyma katsayısı
    saleh_alpha_phi: float    # Saleh AM/PM faz kayması katsayısı [rad]
    saleh_beta_phi: float     # Saleh AM/PM doyma katsayısı
    iq_gain_imb: float        # I/Q genlik dengesizliği
    iq_phase_deg: float       # I/Q diklik faz hatası [derece]
    phase_noise_std: float    # Örnek başına faz gürültüsü standart sapması [rad]


EMITTER_FLEET: List[RadarEmitterProfile] = [
    RadarEmitterProfile("TX-01 (GaN-SSPA #1)", 0.34, 14.5, -42.0,  18.0, 2.05, 0.95, 0.42, 0.85,  0.025,  1.4, 0.0045),
    RadarEmitterProfile("TX-02 (GaN-SSPA #2)", 0.52, 18.0, -18.0, -24.0, 2.12, 1.12, 0.58, 1.05, -0.030, -1.8, 0.0055),
    RadarEmitterProfile("TX-03 (TWTA #1)",     0.22, 11.2, -85.0,  45.0, 2.25, 1.38, 1.08, 1.25,  0.045,  2.8, 0.0080),
    RadarEmitterProfile("TX-04 (TWTA #2)",     0.28, 13.0, -64.0, -38.0, 2.18, 1.28, 0.92, 1.18, -0.040,  2.1, 0.0070),
    RadarEmitterProfile("TX-05 (Hibrit #1)",   0.42, 16.2,  32.0,  29.0, 2.08, 1.04, 0.68, 0.95,  0.018, -2.5, 0.0062),
    RadarEmitterProfile("TX-06 (Yıpranmış PA)",0.18,  9.8,-115.0,  62.0, 2.34, 1.52, 1.28, 1.40, -0.055, -3.4, 0.0105),
]

FS_HZ = 100e6         # 100 MS/s tabanbant örnekleme hızı
T_PULSE_S = 4.0e-6    # Nominal darbe genişliği: 4.0 us (400 örnek)
T_OBS_S = 5.12e-6     # Gözlem penceresi: 5.12 us (512 örnek: ön/arka geçici rejim dahil)
LFM_BW_HZ = 10e6      # Nominal LFM bant genişliği: 10 MHz (Hepsinde AYNI!)


def step_response_underdamped(t: np.ndarray, zeta: float, wn_rad: float) -> np.ndarray:
    """Modülatör anahtarlama katının 2. derece sönümlü basamak yanıtı (overshoot & ringing)."""
    out = np.zeros_like(t)
    pos = t >= 0.0
    tp = t[pos]
    wd = wn_rad * np.sqrt(max(1e-6, 1.0 - zeta ** 2))
    phi = np.arccos(zeta)
    env = 1.0 - (np.exp(-zeta * wn_rad * tp) / np.sqrt(1.0 - zeta ** 2)) * np.sin(wd * tp + phi)
    out[pos] = np.clip(env, 0.0, None)
    return out


def synthesize_radar_pulse(
    profile: RadarEmitterProfile,
    snr_db: float,
    rng: np.random.Generator,
    jitter_tol: float = 0.015,
) -> np.ndarray:
    """
    Tek bir radar darbesini (512 karmaşık I/Q örneği) fizik tabanlı UMOP kusurları,
    darbeden darbeye küçük termal dalgalanmalar ve AWGN gürültüsü ile üretir.
    """
    n_total = int(round(T_OBS_S * FS_HZ))
    t = np.arange(n_total) / FS_HZ
    t_on = 0.36e-6
    t_off = t_on + T_PULSE_S

    # Darbeden darbeye küçük rastgele termal jitter (ezberlemeyi önler, gerçekçilik katar)
    zeta = profile.zeta * (1.0 + rng.normal(0.0, jitter_tol))
    wn = 2.0 * np.pi * (profile.wn_mhz * 1e6) * (1.0 + rng.normal(0.0, jitter_tol))

    # 1) Yükselme (turn-on) geçici rejimi + kapanma (turn-off) üstel sönümü
    rise_env = step_response_underdamped(t - t_on, np.clip(zeta, 0.10, 0.90), wn)
    fall_mask = np.where(t <= t_off, 1.0, np.exp(-(t - t_off) / (0.14e-6 * (1.0 + 0.5 * zeta))))
    a_mod = rise_env * fall_mask

    # 2) Nominal LFM Chirp + Vericiye özgü parazitik frekans çökmesi (droop) & kuadratik eğrilik
    tau = (t - (t_on + 0.5 * T_PULSE_S)) / T_PULSE_S  # [-0.5, 0.5] darbe içi normalize zaman
    k_nom = LFM_BW_HZ / T_PULSE_S
    phi_nom = np.pi * k_nom * ((t - (t_on + 0.5 * T_PULSE_S)) ** 2)

    droop_hz = (profile.droop_khz * 1e3) * (1.0 + rng.normal(0.0, jitter_tol))
    quad_hz = (profile.chirp_quad_khz * 1e3) * (1.0 + rng.normal(0.0, jitter_tol))
    # Parazitik anlık frekansın integrali -> faz sapması
    f_umop = droop_hz * (tau + 0.5) + quad_hz * (tau ** 2 - 1.0 / 12.0)
    phi_umop = 2.0 * np.pi * np.cumsum(f_umop) / FS_HZ

    # 3) LO Faz Gürültüsü (Wiener yürüyüşü) + rastgele başlangıç fazı (alıcıda bilinmez!)
    phi_pn = np.cumsum(rng.normal(0.0, profile.phase_noise_std, size=n_total))
    phi_0 = rng.uniform(-np.pi, np.pi)

    x_in = a_mod * np.exp(1j * (phi_nom + phi_umop + phi_pn + phi_0))

    # 4) I/Q Dengesizliği (Modülatör katı)
    eps = profile.iq_gain_imb
    dphi = np.deg2rad(profile.iq_phase_deg)
    i_ch = (1.0 + eps) * np.real(x_in) * np.cos(dphi / 2.0) - np.imag(x_in) * np.sin(dphi / 2.0)
    q_ch = (1.0 - eps) * np.imag(x_in) * np.cos(dphi / 2.0) - np.real(x_in) * np.sin(dphi / 2.0)
    x_iq = i_ch + 1j * q_ch

    # 5) Saleh Güç Yükselteci (TWTA / SSPA AM-AM ve AM-PM doğrusal olmama modeli)
    r = np.abs(x_iq)
    psi = np.angle(x_iq)
    am_am = (profile.saleh_alpha_a * r) / (1.0 + profile.saleh_beta_a * (r ** 2))
    am_pm = (profile.saleh_alpha_phi * (r ** 2)) / (1.0 + profile.saleh_beta_phi * (r ** 2))
    s_tx = am_am * np.exp(1j * (psi + am_pm))

    # Darbe enerjisini normalize et (EH almacında mesafe bilgisinden bağımsız SEI!)
    active_power = np.mean(np.abs(s_tx[(t >= t_on) & (t <= t_off)]) ** 2)
    s_tx = s_tx / np.sqrt(max(active_power, 1e-12))

    # 6) AWGN Kanalı
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_std = np.sqrt(1.0 / (2.0 * snr_lin))
    noise = rng.normal(0.0, noise_std, size=n_total) + 1j * rng.normal(0.0, noise_std, size=n_total)
    return (s_tx + noise).astype(np.complex64)


def compute_bispectrum_diagonal(x: np.ndarray, nfft: int = 128) -> np.ndarray:
    """
    Doğrudan FFT yöntemiyle 3. derece spektrum (Bispektrum) B(f1, f2) hesaplar
    ve simetrik köşegen / ana eksen kesitini döndürür:
        B(k, m) = E[ X(k) X(m) X*(k + m) ]
    Teorik avantaj: Simetrik AWGN gürültüsünün 3. derece kümülanı sıfıra yakınsar,
    ancak PA doğrusal olmaması ve geçici rejim faz bağlaşımı (quadratic phase coupling) korunur!
    """
    seg_len = nfft
    hop = nfft // 2
    n_segs = max(1, (len(x) - seg_len) // hop + 1)
    win = np.hanning(seg_len)

    bisp_diag = np.zeros(nfft // 4, dtype=np.complex128)
    bisp_sub = np.zeros(nfft // 4, dtype=np.complex128)

    for s in range(n_segs):
        chunk = x[s * hop : s * hop + seg_len]
        if len(chunk) < seg_len:
            chunk = np.pad(chunk, (0, seg_len - len(chunk)))
        X = np.fft.fft((chunk - np.mean(chunk)) * win, n=nfft)
        ks = np.arange(1, nfft // 4 + 1)
        # Köşegen kesit B(k, k) = X(k)*X(k)*conj(X(2k))
        bisp_diag += X[ks] * X[ks] * np.conj(X[2 * ks])
        # Yan kesit B(k, 2k) = X(k)*X(2k)*conj(X(3k))
        ks2 = np.arange(1, nfft // 4 + 1)
        idx3 = (3 * ks2) % nfft
        bisp_sub += X[ks2] * X[(2 * ks2) % nfft] * np.conj(X[idx3])

    bisp_diag /= n_segs
    bisp_sub /= n_segs
    mag_diag = np.abs(bisp_diag)
    mag_sub = np.abs(bisp_sub)
    norm = np.linalg.norm(mag_diag) + 1e-12
    return np.concatenate([mag_diag / norm, mag_sub / (np.linalg.norm(mag_sub) + 1e-12)])


def compute_2d_bispectrum_grid(x: np.ndarray, nfft: int = 128) -> np.ndarray:
    """Görselleştirme için 2B Bispektrum genlik düzlemi |B(f1, f2)| üretir."""
    seg_len = nfft
    hop = nfft // 4
    win = np.hanning(seg_len)
    half = nfft // 2
    B = np.zeros((half, half), dtype=np.complex128)
    count = 0
    for start in range(0, len(x) - seg_len + 1, hop):
        X = np.fft.fft((x[start : start + seg_len] - np.mean(x[start : start + seg_len])) * win, n=nfft)
        X_half = X[:half]
        idx_sum = (np.arange(half)[:, None] + np.arange(half)[None, :]) % nfft
        B += np.outer(X_half, X_half) * np.conj(X[idx_sum])
        count += 1
    return np.abs(B / max(count, 1))


def extract_sei_features(pulse_iq: np.ndarray) -> np.ndarray:
    """
    Tek bir karmaşık radar darbesinden (512 örnek) 34 boyutlu fiziksel UMOP + HOS (Yüksek
    Dereceli İstatistik) + Bispektrum + Çok Ölçekli Geçici Rejim öznitelik vektörü çıkarır.
    """
    n_total = len(pulse_iq)
    t = np.arange(n_total) / FS_HZ
    t_on = 0.36e-6
    n_on = int(round(t_on * FS_HZ))
    n_pulse = int(round(T_PULSE_S * FS_HZ))

    # Nominal LFM referansıyla de-chirp (tabanbant faz kalıntısını açığa çıkarır!)
    tau_vec = t - (t_on + 0.5 * T_PULSE_S)
    ref_dechirp = np.exp(-1j * np.pi * (LFM_BW_HZ / T_PULSE_S) * (tau_vec ** 2))
    z_dechirp = pulse_iq * ref_dechirp

    env = np.abs(pulse_iq)
    steady_slice = slice(n_on + 60, n_on + n_pulse - 40)
    steady_mean = float(np.mean(env[steady_slice])) + 1e-9
    env_norm = env / steady_mean

    # 1) Turn-On Geçici Rejim (Transient) Öznitelikleri (ilk 45 örnek ~ 450 ns)
    tr_win = env_norm[n_on : n_on + 48]
    overshoot_peak = float(np.max(tr_win) - 1.0)
    overshoot_idx = float(np.argmax(tr_win)) / 48.0
    ringing_std = float(np.std(tr_win[8:40] - 1.0))
    rise_slope = float(np.mean(np.diff(tr_win[:10])))
    fall_win = env_norm[n_on + n_pulse - 5 : n_on + n_pulse + 30]
    fall_energy = float(np.mean(fall_win ** 2))

    # Geçici rejim salınım spektrumu (ringing frekansı izi)
    tr_zero = tr_win - np.mean(tr_win)
    tr_fft = np.abs(np.fft.rfft(tr_zero, n=64))
    tr_fft_norm = tr_fft[1:9] / (np.linalg.norm(tr_fft[1:9]) + 1e-9)

    # 2) De-chirped Anlık Faz & Anlık Frekans Sapması (Droop + Chirp Doğrusalsızlığı)
    z_steady = z_dechirp[steady_slice]
    inst_phase = np.unwrap(np.angle(z_steady))
    t_st = np.linspace(-0.5, 0.5, len(inst_phase))
    # 3. derece polinom uydurma: c0 (başlangıç fazı - atılır!), c1 (CFO/ortalama kayma),
    # c2 (droop / doğrusal frekans eğimi), c3 (kuadratik frekans eğriliği)
    poly_coeffs = np.polyfit(t_st, inst_phase, deg=3)
    phase_residual = inst_phase - np.polyval(poly_coeffs, t_st)
    phase_res_std = float(np.std(phase_residual))
    inst_freq_est = np.diff(inst_phase) * FS_HZ / (2.0 * np.pi * 1e3)  # kHz
    if_mean = float(np.mean(inst_freq_est)) / 100.0
    if_slope = float(poly_coeffs[1])   # 2. derece faz = doğrusal frekans droop
    if_quad = float(poly_coeffs[0])    # 3. derece faz = kuadratik frekans sapması

    # 3) I/Q Dengesizliği ve PA Doğrusal Olmama İstatistikleri (Dairesellik Katsayısı & Kümülanlar)
    # Dairesel olmayan (non-circular) bağlaşım I/Q dengesizliğini yakalar: |E[z^2]| / E[|z|^2]
    non_circ = float(np.abs(np.mean(z_steady ** 2)) / (np.mean(np.abs(z_steady) ** 2) + 1e-9))
    env_kurt = float(stats.kurtosis(env_norm[steady_slice]))
    env_skew = float(stats.skew(env_norm[steady_slice]))

    # Spektral Yan Lob / Regrowth Oranı (De-chirp sonrası merkez bant dışı enerji)
    Z_spec = np.abs(np.fft.fftshift(np.fft.fft(z_dechirp[n_on : n_on + n_pulse], n=512))) ** 2
    center_e = float(np.sum(Z_spec[256 - 20 : 256 + 20])) + 1e-9
    regrowth_ratio = float(np.log10((np.sum(Z_spec[256 - 90 : 256 - 20]) + np.sum(Z_spec[256 + 20 : 256 + 90]) + 1e-9) / center_e))

    # 4) Bispektrum Kesiti (De-chirped darbe üzerinde — Gauss gürültüsüne dayanıklı!)
    bisp_vec = compute_bispectrum_diagonal(z_dechirp[n_on : n_on + n_pulse], nfft=64)  # 32 uzunluk -> 12 özet

    scalar_feats = np.array(
        [
            overshoot_peak,
            overshoot_idx,
            ringing_std,
            rise_slope,
            fall_energy,
            if_mean,
            if_slope,
            if_quad,
            phase_res_std,
            non_circ,
            env_kurt,
            env_skew,
            regrowth_ratio,
        ],
        dtype=np.float64,
    )
    return np.concatenate([scalar_feats, tr_fft_norm, bisp_vec[:13]])


def build_dataset(
    n_per_emitter: int,
    snr_list: List[float],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Verilen SNR listesi üzerinden dengeli darbe veri kümesi ve öznitelik matrisi üretir."""
    rng = np.random.default_rng(seed)
    pulses = []
    feats = []
    labels = []
    snrs = []

    for e_idx, profile in enumerate(EMITTER_FLEET):
        for i in range(n_per_emitter):
            snr_db = float(snr_list[i % len(snr_list)])
            p = synthesize_radar_pulse(profile, snr_db=snr_db, rng=rng)
            pulses.append(p)
            feats.append(extract_sei_features(p))
            labels.append(e_idx)
            snrs.append(snr_db)

    return (
        np.stack(pulses, axis=0),
        np.stack(feats, axis=0),
        np.array(labels, dtype=np.int64),
        np.array(snrs, dtype=np.float64),
    )


def run_full_sei_pipeline(repo_root: Path) -> Dict[str, float]:
    """Veri üretimi, SigMF doğrulama, SEI model eğitimi, SNR taraması ve yüksek çözünürlüklü grafikler."""
    fig_dir = repo_root / "figures"
    sigmf_dir = repo_root / "data" / "sample_sigmf"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sigmf_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 160,
    })

    # 1. SigMF Açık Kaynak Örnek Veri Seti Üret & Geri Oku (Uyumluluk Testi)
    demo_pulses, _, demo_labels, _ = build_dataset(n_per_emitter=12, snr_list=[20.0], seed=101)
    sigmf_stem = sigmf_dir / "xband_umop_radar_pulses"
    export_pulses_to_sigmf(
        sigmf_stem,
        demo_pulses,
        demo_labels,
        [e.name for e in EMITTER_FLEET],
        fs_hz=FS_HZ,
    )
    loaded_pulses, loaded_labels, loaded_meta = load_pulses_from_sigmf(sigmf_stem)
    assert loaded_pulses.shape == demo_pulses.shape and np.array_equal(loaded_labels, demo_labels)
    print(f"[OK] SigMF açık kaynak veri doğrulandı: {loaded_pulses.shape}, örnekleme={loaded_meta['global']['core:sample_rate']/1e6:.0f} MS/s")

    # 2. Çoklu SNR Eğitim Kümesi (-5 dB ... +25 dB)
    train_snrs = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    _, X_train, y_train, _ = build_dataset(n_per_emitter=280, snr_list=train_snrs, seed=2026)

    # Sınıflandırıcı 1: Tam UMOP + Bispektrum + Geçici Rejim Random Forest
    clf_full = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=260, max_depth=18, random_state=42, n_jobs=-1),
    )
    clf_full.fit(X_train, y_train)

    # Sınıflandırıcı 2: RBF-SVM (Tam Öznitelik Uzayı)
    clf_svm = make_pipeline(StandardScaler(), SVC(C=6.0, gamma="scale", random_state=42))
    clf_svm.fit(X_train, y_train)

    # Sınıflandırıcı 3: Sadece Zarf Geçici Rejimi (Envelope-Only Baseline: ilk 5 öznitelik)
    clf_env_only = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    )
    clf_env_only.fit(X_train[:, :5], y_train)

    # 3. SNR Taraması (-10 dB -> +30 dB)
    eval_snrs = [-10, -5, 0, 5, 10, 15, 20, 25, 30]
    acc_rf, acc_svm, acc_env = [], [], []
    cm_10db = None

    print("\n--- Radar Darbe İçi SEI Başarım Tablosu (6 Nominal Özdeş Verici) ---")
    print(f"{'SNR (dB)':>8} | {'UMOP+Bispektrum RF':>20} | {'UMOP+Bispektrum SVM':>20} | {'Yalnız Zarf (Baseline)':>22}")
    print("-" * 78)

    for snr in eval_snrs:
        _, X_te, y_te, _ = build_dataset(n_per_emitter=120, snr_list=[float(snr)], seed=5000 + snr)
        p_rf = clf_full.predict(X_te)
        p_svm = clf_svm.predict(X_te)
        p_env = clf_env_only.predict(X_te[:, :5])

        a_rf = accuracy_score(y_te, p_rf) * 100.0
        a_svm = accuracy_score(y_te, p_svm) * 100.0
        a_env = accuracy_score(y_te, p_env) * 100.0
        acc_rf.append(a_rf)
        acc_svm.append(a_svm)
        acc_env.append(a_env)
        if snr == 10:
            cm_10db = confusion_matrix(y_te, p_rf)
        print(f"{snr:8d} | {a_rf:19.2f}% | {a_svm:19.2f}% | {a_env:21.2f}%")

    # =========================================================================
    # ŞEKİL 1: Darbe İçi UMOP Fiziksel Kusurları (Geçici Rejim Zarfı, Anlık Frekans, AM/AM)
    # =========================================================================
    rng_vis = np.random.default_rng(77)
    t_us = (np.arange(int(round(T_OBS_S * FS_HZ))) / FS_HZ) * 1e6
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for idx, prof in enumerate(EMITTER_FLEET):
        p_clean = synthesize_radar_pulse(prof, snr_db=38.0, rng=rng_vis, jitter_tol=0.0)
        # Sol panel: Yükselme kenarı zoom (0.30 - 1.05 us)
        mask_tr = (t_us >= 0.30) & (t_us <= 1.05)
        axes[0].plot(t_us[mask_tr], np.abs(p_clean[mask_tr]), lw=1.8, color=colors[idx], label=prof.name)

        # Orta panel: De-chirp sonrası darbe içi anlık frekans sapması (UMOP Droop & Eğrilik)
        tau_vec = (t_us * 1e-6) - (0.36e-6 + 0.5 * T_PULSE_S)
        z_dc = p_clean * np.exp(-1j * np.pi * (LFM_BW_HZ / T_PULSE_S) * (tau_vec ** 2))
        st_idx = slice(int(0.55e-6 * FS_HZ), int(4.15e-6 * FS_HZ))
        inst_f_khz = np.diff(np.unwrap(np.angle(z_dc[st_idx]))) * FS_HZ / (2.0 * np.pi * 1e3)
        inst_f_smooth = signal.savgol_filter(inst_f_khz, 31, 3)
        axes[1].plot(t_us[st_idx][:-1], inst_f_smooth, lw=1.8, color=colors[idx], label=prof.name)

        # Sağ panel: Saleh PA AM/PM Karakteristiği
        r_grid = np.linspace(0, 1.35, 200)
        am_pm_deg = np.rad2deg((prof.saleh_alpha_phi * r_grid ** 2) / (1.0 + prof.saleh_beta_phi * r_grid ** 2))
        axes[2].plot(r_grid, am_pm_deg, lw=1.8, color=colors[idx], label=prof.name)

    axes[0].set_title("a) Yükselme Kenarı Geçici Rejim Zarfı (Turn-On)")
    axes[0].set_xlabel("Zaman [µs]")
    axes[0].set_ylabel("Normalize Zarf Genliği |s(t)|")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="lower right")

    axes[1].set_title("b) De-Chirp Sonrası Darbe İçi Anlık Frekans (UMOP)")
    axes[1].set_xlabel("Darbe İçi Zaman [µs]")
    axes[1].set_ylabel("Parazitik Frekans Sapması Δf(t) [kHz]")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("c) Güç Yükselteci (Saleh PA) AM/PM Faz Kayması")
    axes[2].set_xlabel("Normalize Giriş Genliği r")
    axes[2].set_ylabel("AM/PM Faz Dönüşümü Φ(r) [Derece]")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Aynı Nominal PDW'ye Sahip 6 X-Bant Radar Vericisinin Darbe İçi Donanım İzleri", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_umop_transients.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # ŞEKİL 2: 2B Bispektrum Düzlemleri |B(f1, f2)| (TX-01 GaN-SSPA vs TX-03 TWTA vs TX-06)
    # =========================================================================
    selected = [0, 2, 5]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))
    for k, e_id in enumerate(selected):
        prof = EMITTER_FLEET[e_id]
        p_sig = synthesize_radar_pulse(prof, snr_db=15.0, rng=np.random.default_rng(300 + e_id), jitter_tol=0.0)
        n_on = int(0.36e-6 * FS_HZ)
        n_p = int(T_PULSE_S * FS_HZ)
        tau_vec = (np.arange(len(p_sig)) / FS_HZ) - (0.36e-6 + 0.5 * T_PULSE_S)
        z_dc = p_sig * np.exp(-1j * np.pi * (LFM_BW_HZ / T_PULSE_S) * (tau_vec ** 2))
        B2d = compute_2d_bispectrum_grid(z_dc[n_on : n_on + n_p], nfft=128)
        B_db = 10.0 * np.log10(B2d / (np.max(B2d) + 1e-12) + 1e-5)
        f_axis = np.linspace(0, 0.5, B2d.shape[0])
        im = axes[k].contourf(f_axis, f_axis, B_db, levels=18, cmap="magma")
        axes[k].set_title(f"{prof.name}\nBispektrum |B(f1, f2)| [dB]")
        axes[k].set_xlabel("Normalize Frekans f1/fs")
        axes[k].set_ylabel("Normalize Frekans f2/fs")
        fig.colorbar(im, ax=axes[k], fraction=0.046, pad=0.04)

    fig.suptitle("De-Chirped Radar Darbelerinin 3. Derece Bispektrum Kontur İmzaları (SNR = 15 dB)", fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_bispectrum_signatures.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # ŞEKİL 3: SNR vs Doğruluk Eğrisi + 10 dB Karmaşıklık Matrisi (Confusion Matrix)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.0))
    ax1.plot(eval_snrs, acc_rf, "o-", lw=2.4, color="#0072B2", label="Tam UMOP + Bispektrum (Random Forest)")
    ax1.plot(eval_snrs, acc_svm, "s--", lw=2.0, color="#009E73", label="Tam UMOP + Bispektrum (RBF-SVM)")
    ax1.plot(eval_snrs, acc_env, "^:", lw=2.0, color="#D55E00", label="Yalnız Zarf Geçici Rejimi (Baseline)")
    ax1.axhline(100.0 / len(EMITTER_FLEET), color="gray", ls="-.", lw=1.2, label="Rastgele Tahmin (%16.7)")
    ax1.set_title("a) SNR Seviyesine Göre Radar SEI Tanıma Başarımı")
    ax1.set_xlabel("Darbe İçi SNR [dB]")
    ax1.set_ylabel("Doğru Emiter Tanıma Oranı [%]")
    ax1.set_ylim(10, 103)
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.8)

    short_labels = [f"TX-0{i+1}" for i in range(len(EMITTER_FLEET))]
    cm_pct = cm_10db.astype(float) / cm_10db.sum(axis=1, keepdims=True) * 100.0
    im2 = ax2.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax2.set_xticks(range(len(short_labels)), short_labels)
    ax2.set_yticks(range(len(short_labels)), short_labels)
    ax2.set_xlabel("Tahmin Edilen Radar Vericisi")
    ax2.set_ylabel("Gerçek Radar Vericisi")
    ax2.set_title("b) Sınıflandırma Karmaşıklık Matrisi [%] (SNR = 10 dB)")
    for r in range(cm_pct.shape[0]):
        for c in range(cm_pct.shape[1]):
            val = cm_pct[r, c]
            ax2.text(c, r, f"{val:.0f}%", ha="center", va="center", color="white" if val > 55 else "#111827", fontsize=8.5, fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_sei_snr_performance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "acc_0db": acc_rf[eval_snrs.index(0)],
        "acc_10db": acc_rf[eval_snrs.index(10)],
        "acc_20db": acc_rf[eval_snrs.index(20)],
        "env_only_10db": acc_env[eval_snrs.index(10)],
    }


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    metrics = run_full_sei_pipeline(root)
    print("\n[ÖZET METRİKLER]", metrics)
