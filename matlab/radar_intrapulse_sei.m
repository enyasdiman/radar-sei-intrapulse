%% ========================================================================
%  RADAR / EH ODAKLI DARBE İÇİ SEI (SPECIFIC EMITTER IDENTIFICATION) VE UMOP
%  Açık Kaynak MATLAB Analiz Betiği (R2020b+ / R2025b Uyumlu)
%  Kapsam:
%    1) Nominal PDW'leri (f0, PW=4 us, LFM BW=10 MHz) tamamen özdeş 6 radar
%       vericisinin sönümlü yükselme zarfı, Saleh PA (AM/AM & AM/PM),
%       frekans çökmesi (droop) ve LO faz gürültüsü ile modellenmesi
%    2) De-Chirp anlık frekans ve 3. derece Bispektrum köşegen öznitelikleri
%    3) Çoklu SNR (-10 dB ... +25 dB) altında SEI sınıflandırma başarımı
% =========================================================================
clear; clc; close all;
rng(2026);

fs = 100e6;             % 100 MS/s tabanbant örnekleme frekansı
T_pulse = 4.0e-6;       % 4 us darbe genişliği
T_obs = 5.12e-6;        % 5.12 us gözlem penceresi (512 örnek)
BW_lfm = 10e6;          % 10 MHz nominal LFM bant genişliği
N = round(T_obs * fs);
t = (0:N-1) / fs;
t_on = 0.36e-6;

% 6 Verici Donanım Kusur Tablosu:
% [zeta, wn_MHz, droop_kHz, quad_kHz, alpha_a, beta_a, alpha_phi, beta_phi, iq_eps, pn_std]
emitters = [
    0.34, 14.5,  -42,  18, 2.05, 0.95, 0.42, 0.85,  0.025, 0.0045;
    0.52, 18.0,  -18, -24, 2.12, 1.12, 0.58, 1.05, -0.030, 0.0055;
    0.22, 11.2,  -85,  45, 2.25, 1.38, 1.08, 1.25,  0.045, 0.0080;
    0.28, 13.0,  -64, -38, 2.18, 1.28, 0.92, 1.18, -0.040, 0.0070;
    0.42, 16.2,   32,  29, 2.08, 1.04, 0.68, 0.95,  0.018, 0.0062;
    0.18,  9.8, -115,  62, 2.34, 1.52, 1.28, 1.40, -0.055, 0.0105
];
names = {'TX-01 GaN#1','TX-02 GaN#2','TX-03 TWTA#1','TX-04 TWTA#2','TX-05 Hibrit','TX-06 Yipranmis'};
K = size(emitters, 1);

% Referans şablon özniteliklerini (yüksek SNR eğitim kümesi ortalaması + kovaryans) çıkar
N_train_per_tx = 120;
train_snrs = [0, 5, 10, 15, 20, 25];
D_feat = 18;
X_train = zeros(K * N_train_per_tx, D_feat);
y_train = zeros(K * N_train_per_tx, 1);

row = 1;
for k = 1:K
    for m = 1:N_train_per_tx
        snr_val = train_snrs(mod(m-1, numel(train_snrs)) + 1);
        sig = synth_pulse(emitters(k,:), t, fs, t_on, T_pulse, BW_lfm, snr_val, 0.015);
        X_train(row, :) = extract_umop_feat(sig, t, fs, t_on, T_pulse, BW_lfm);
        y_train(row) = k;
        row = row + 1;
    end
end

mu_feat = mean(X_train, 1);
std_feat = std(X_train, 0, 1) + 1e-9;
Z_train = (X_train - mu_feat) ./ std_feat;

% Düzenlileştirilmiş (Regularized) Mahalanobis / LDA Sınıflandırıcı (Toolbox bağımsız!)
class_means = zeros(K, D_feat);
Sigma_pool = zeros(D_feat, D_feat);
for k = 1:K
    Zk = Z_train(y_train == k, :);
    class_means(k, :) = mean(Zk, 1);
    Zc = Zk - class_means(k, :);
    Sigma_pool = Sigma_pool + (Zc' * Zc) / size(Zk, 1);
end
Sigma_pool = Sigma_pool / K + 0.08 * eye(D_feat);
W_inv = inv(Sigma_pool);

% SNR Taraması
snr_grid = -10:5:25;
acc_curve = zeros(size(snr_grid));
N_test = 80;

fprintf('==============================================================\n');
fprintf(' MATLAB RADAR DARBE İÇİ SEI SONUÇLARI (6 VERİCİ - LDA/MAHAL.)\n');
fprintf('==============================================================\n');
for s_idx = 1:numel(snr_grid)
    snr_db = snr_grid(s_idx);
    correct = 0;
    total = K * N_test;
    for k = 1:K
        for m = 1:N_test
            sig = synth_pulse(emitters(k,:), t, fs, t_on, T_pulse, BW_lfm, snr_db, 0.015);
            z = (extract_umop_feat(sig, t, fs, t_on, T_pulse, BW_lfm) - mu_feat) ./ std_feat;
            % Mahalanobis mesafesi en küçük olan emiteri seç
            dists = zeros(K, 1);
            for c = 1:K
                diff_v = z - class_means(c, :);
                dists(c) = diff_v * W_inv * diff_v';
            end
            [~, pred] = min(dists);
            if pred == k
                correct = correct + 1;
            end
        end
    end
    acc_curve(s_idx) = 100 * correct / total;
    fprintf(' SNR = %3d dB  -->  Doğru Emiter Tanıma = %6.2f %%\n', snr_db, acc_curve(s_idx));
end

% Görselleştirme
fig = figure('Color', 'w', 'Position', [100, 100, 1280, 440], 'Visible', 'off');
subplot(1, 2, 1); hold on; grid on;
cols = lines(K);
t_us = t * 1e6;
mask = (t_us >= 0.30) & (t_us <= 1.05);
for k = 1:K
    s_clean = synth_pulse(emitters(k,:), t, fs, t_on, T_pulse, BW_lfm, 40, 0.0);
    plot(t_us(mask), abs(s_clean(mask)), 'LineWidth', 1.8, 'Color', cols(k,:), 'DisplayName', names{k});
end
xlabel('Zaman [\mus]'); ylabel('Normalize Zarf |s(t)|');
title('MATLAB: Darbe Yükselme Kenarı (Turn-On UMOP)');
legend('Location', 'southeast', 'FontSize', 8);

subplot(1, 2, 2); hold on; grid on;
plot(snr_grid, acc_curve, '-o', 'LineWidth', 2.2, 'Color', [0.0, 0.45, 0.74], 'MarkerFaceColor', [0.0, 0.45, 0.74]);
yline(100/K, '--r', 'Rastgele Tahmin (%16.7)', 'LineWidth', 1.2);
ylim([10, 103]);
xlabel('Darbe İçi SNR [dB]'); ylabel('Doğru Emiter Tanıma Oranı [%]');
title('MATLAB: Toolbox-Bağımsız Mahalanobis/HOS SEI Başarımı');

out_dir = fullfile(fileparts(mfilename('fullpath')), '..', 'figures');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
exportgraphics(fig, fullfile(out_dir, 'fig4_matlab_ew_sei_summary.png'), 'Resolution', 180);
fprintf('\n[OK] MATLAB grafiği kaydedildi: figures/fig4_matlab_ew_sei_summary.png\n');

%% --- YARDIMCI FONKSİYONLAR ---
function y = synth_pulse(p, t, fs, t_on, T_p, BW, snr_db, j_tol)
    zeta = min(max(p(1) * (1 + j_tol*randn()), 0.10), 0.90);
    wn = 2*pi*(p(2)*1e6) * (1 + j_tol*randn());
    t_off = t_on + T_p;

    % 2. derece basamak yanıtı
    env = zeros(size(t));
    idx = t >= t_on;
    tp = t(idx) - t_on;
    wd = wn * sqrt(1 - zeta^2);
    phi = acos(zeta);
    env(idx) = max(0, 1 - (exp(-zeta*wn*tp)/sqrt(1-zeta^2)) .* sin(wd*tp + phi));
    fall_m = ones(size(t));
    idx_f = t > t_off;
    fall_m(idx_f) = exp(-(t(idx_f) - t_off) / (0.14e-6 * (1 + 0.5*zeta)));
    a_mod = env .* fall_m;

    tau = (t - (t_on + 0.5*T_p)) / T_p;
    phi_nom = pi * (BW / T_p) * ((t - (t_on + 0.5*T_p)).^2);
    f_umop = (p(3)*1e3)*(1 + j_tol*randn())*(tau + 0.5) + (p(4)*1e3)*(1 + j_tol*randn())*(tau.^2 - 1/12);
    phi_umop = 2*pi * cumsum(f_umop) / fs;
    phi_pn = cumsum(p(10) * randn(size(t)));
    phi_0 = -pi + 2*pi*rand();

    x_in = a_mod .* exp(1j * (phi_nom + phi_umop + phi_pn + phi_0));
    eps_iq = p(9);
    x_iq = (1 + eps_iq)*real(x_in) + 1j*(1 - eps_iq)*imag(x_in);

    r = abs(x_iq); psi = angle(x_iq);
    am_am = (p(5) .* r) ./ (1 + p(6) .* (r.^2));
    am_pm = (p(7) .* (r.^2)) ./ (1 + p(8) .* (r.^2));
    s_tx = am_am .* exp(1j * (psi + am_pm));

    act = (t >= t_on) & (t <= t_off);
    s_tx = s_tx / sqrt(mean(abs(s_tx(act)).^2) + 1e-12);

    snr_lin = 10^(snr_db / 10);
    n_std = sqrt(1 / (2 * snr_lin));
    y = s_tx + n_std * (randn(size(t)) + 1j*randn(size(t)));
end

function feat = extract_umop_feat(y, t, fs, t_on, T_p, BW)
    n_on = round(t_on * fs) + 1;
    n_p = round(T_p * fs);
    ref = exp(-1j * pi * (BW / T_p) * ((t - (t_on + 0.5*T_p)).^2));
    z_dc = y .* ref;

    env = abs(y);
    st_idx = (n_on + 60):(n_on + n_p - 40);
    env_n = env / (mean(env(st_idx)) + 1e-9);

    tr = env_n(n_on : n_on + 47);
    [pk, pk_i] = max(tr);
    overshoot = pk - 1.0;
    ring_std = std(tr(9:40) - 1.0);
    rise_slp = mean(diff(tr(1:10)));

    ph = unwrap(angle(z_dc(st_idx)));
    t_st = linspace(-0.5, 0.5, numel(ph));
    pc = polyfit(t_st, ph, 3);
    ph_res = std(ph - polyval(pc, t_st));

    z_st = z_dc(st_idx);
    non_circ = abs(mean(z_st.^2)) / (mean(abs(z_st).^2) + 1e-9);

    % Bispektrum köşegen kesiti (64-FFT)
    seg = z_dc(n_on : n_on + n_p - 1);
    nfft = 64; hop = 32;
    win = hann(nfft).';
    b_diag = zeros(1, 10);
    cnt = 0;
    for s = 1:hop:(numel(seg) - nfft + 1)
        ch = seg(s:s+nfft-1);
        X = fft((ch - mean(ch)) .* win, nfft);
        ks = 2:11;
        b_diag = b_diag + X(ks) .* X(ks) .* conj(X(2*ks - 1));
        cnt = cnt + 1;
    end
    b_mag = abs(b_diag / max(cnt, 1));
    b_mag = b_mag / (norm(b_mag) + 1e-9);

    feat = [overshoot, pk_i/48, ring_std, rise_slp, pc(3)/100, pc(2), pc(1), ph_res, non_circ, b_mag(1:9)];
end
