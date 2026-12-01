# Forbedret Adaptiv ROF — Matematiske utvidelser & Parallell 8-støy-motor

Utvidet, ren NumPy-implementasjon av **Rudin–Osher–Fatemi (ROF)** som implementerer de matematiske forbedringene for å løse svakhetene til klassisk $L^2$-ROF, med blind automatisk regime-gjenkjenning, parallell flerkjerne-kjøring på 8 støytyper og interaktiv GUI med bildeopplasting og grafer.

## Implementerte matematiske forbedringer (`rof_improved.py`)
1. **Kurtosis-kalibrert MAD-estimator (`estimate_noise_std_calibrated`):** Bruker robust kvantil-forhold ($Q_{90}/Q_{50}$) på Immerkaer-Laplacian for å forhindre Morozov $\lambda$-eksplosjon på platykurtisk støy (**Uniform**) og under-glatting på leptokurtisk støy (**Laplace**).
2. **Bregman-iterasjon med Morozov-stopp (`bregman_rof_denoise`):** Osher–Burger–Goldfarb–Xu–Yin-iterasjon som eliminerer ROF-kontrasttap på skarpe former og flater.
3. **Chambolle–Pock Primal-Dual TV–$L^1$ + Switch-Median (`tv_l1_denoise`, `impulse_tv_l1_denoise`):** Optimal for impulsstøy (**Salt & Pepper**), uten at friske piksler berøres.
4. **Automatisk 2D FFT Spektralt Notch-filter (`spectral_notch_prefilter`):** Detekterer smale spektraltopper med integralbilde-bakgrunn ($O(1)$ per piksel) og fjerner **periodisk sinusstøy** før Bregman-ROF.
5. **Homomorfisk Log-ROF (`homomorphic_rof_denoise`):** Stabiliserer multiplikativ **Speckle**-støy i log-domenet med middelverdibevarande tilbake-transformasjon.
6. **Anscombe VST + Mäkitalo–Foi invers (`poisson_anscombe_rof_denoise`):** Estimerer fotonforsterkning blindt og stabiliserer signalavhengig **Poisson**-støy.
7. **2. ordens Total Generalized Variation (`tgv2_denoise`):** Primal-dual $\mathrm{TGV}^2_{\alpha_1,\alpha_0}$-løser som fjerner trappeeffekt (*staircasing*) på glatte ramper/gradienter.
8. **Blind adaptiv velger (`adaptive_rof_denoise`):** Gjenkjenner støyregimet automatisk ut fra bildets statistikk (uten å kjenne støytypen) og velger riktig matematisk løser.

## Filer
- `rof_denoise.py` — Optimalisert FISTA-ROF (`float32` SIMD, null-allokering, log-sekant auto-tuning).
- `rof_improved.py` — Alle de matematiske forbedringene og den blinde adaptive velgeren.
- `noise_models.py` — De 8 støygeneratorene.
- `parallel_runner.py` — Parallell kjøring av alle 8 støytypene (`ProcessPoolExecutor` / `ThreadPoolExecutor`).
- `app_gui.py` — GUI med bildeopplasting, 3-veis bildevisning (*Noisy | Klassisk ROF | Forbedret ROF*) og 2×2-grafdashboard.
- `test_rof_improved.py` — Komplett testpakke (29 tester).

## Kjøring
```bash
# Start GUI med bildeopplasting, bilder og grafer:
python app_gui.py

# Åpne et spesifikt bilde direkte:
python app_gui.py --image mitt_bilde.png

# Kjør uten GUI (lagrer bilder + grafer til PNG):
python app_gui.py --no-gui --image mitt_bilde.png

# Kjør alle 29 tester:
python -m unittest test_rof_improved.py -v
```

## Eksempler / Resultater

### Low noise

<img width="959" height="559" alt="image" src="https://github.com/user-attachments/assets/f6d8941b-6cad-477b-968f-41cc85c64e43" />
<img width="958" height="551" alt="image" src="https://github.com/user-attachments/assets/104608c3-eb33-485b-9ba8-d1d6544b90f7" />

### Higher noise

<img width="959" height="531" alt="image" src="https://github.com/user-attachments/assets/20664e59-c764-41a0-8445-7d36a521a368" />
<img width="959" height="530" alt="image" src="https://github.com/user-attachments/assets/df7e5694-7aa4-4739-9c32-6033e379b078" />

