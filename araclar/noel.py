# ==== noel.py — prosedürel Noel gecesi sahnesi + "Jingle Bells" sentezi (yalnızca numpy) ====
# Hem Colab notebook'u hem yerel Kar Stüdyosu bu kodu kullanır.
# Müzik: "Jingle Bells" (J. L. Pierpont, 1857) — beste kamu malıdır; ses burada sıfırdan sentezlenir (kayıt kullanılmaz).
import numpy as np


# ---------------------------------------------------------------- yardımcılar
def box_blur(img, r, axis):
    if r < 1: return img
    pad = [(0, 0)] * img.ndim; pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(img, pad, mode='edge'), axis=axis, dtype=np.float64)
    n = img.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def gblur(img, sigma):
    """3 geçişli kutu bulanıklığı ≈ Gauss (σ piksel). img: (H,W) veya (H,W,C)."""
    if sigma < 0.5: return img.astype(np.float32)
    r = max(1, int(round(np.sqrt(12 * sigma ** 2 / 3 + 1) / 2)))
    out = img.astype(np.float32)
    for _ in range(3):
        out = box_blur(box_blur(out, r, 0), r, 1)
    return out


def _poly_mask(H, W, pts):
    """Dışbükey çokgen maskesi (yarım düzlemler), pts: [(x,y),...] saat yönünde ya da tersi."""
    pts = np.asarray(pts, np.float32)
    x0, y0 = np.floor(pts.min(0)).astype(int); x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    m = np.zeros((H, W), np.float32)
    if x1 <= x0 or y1 <= y0: return m
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
    area = 0.0
    for i in range(len(pts)):
        (ax, ay), (bx, by) = pts[i], pts[(i + 1) % len(pts)]
        area += ax * by - bx * ay
    sgn = 1.0 if area > 0 else -1.0
    inside = np.ones_like(xx)
    for i in range(len(pts)):
        (ax, ay), (bx, by) = pts[i], pts[(i + 1) % len(pts)]
        ex, ey = bx - ax, by - ay
        d = sgn * (ex * (yy - ay) - ey * (xx - ax)) / (np.hypot(ex, ey) + 1e-6)
        inside = np.minimum(inside, np.clip(d + 0.5, 0, 1))
    m[y0:y1, x0:x1] = inside
    return m


def _paint(img, mask, col):
    img *= (1 - mask[..., None]); img += mask[..., None] * np.asarray(col, np.float32)


def bokeh_disc(R):
    """Mercek bokehi: kenarı hafif parlak, yumuşak kenarlı disk (toplam ≈ π R²)."""
    n = int(np.ceil(R)) + 2
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    r = np.hypot(xx, yy) / R
    edge = np.clip((1 - r) * R / 1.2 + 0.5, 0, 1)
    return (edge * (0.8 + 0.35 * np.clip(r, 0, 1) ** 6)).astype(np.float32)


def _stamp(layer, spr, x, y, col):
    H, W = layer.shape[:2]; n = spr.shape[0] // 2
    xi, yi = int(round(x)), int(round(y))
    xa, ya, xb, yb = max(xi - n, 0), max(yi - n, 0), min(xi + n + 1, W), min(yi + n + 1, H)
    if xa >= xb or ya >= yb: return
    layer[ya:yb, xa:xb] += spr[ya - yi + n:yb - yi + n, xa - xi + n:xb - xi + n, None] * np.asarray(col, np.float32)


# ---------------------------------------------------------------- sahne
LIGHT_COLS = np.array([[1.0, 0.78, 0.45], [1.0, 0.18, 0.10], [1.0, 0.62, 0.16], [0.25, 1.0, 0.35],
                       [0.30, 0.45, 1.0], [1.0, 0.85, 0.60]], np.float32)


def noel_sahnesi(W, H, seed=7, horizon=0.60, bokeh=1.0):
    """Sığ alan derinliğiyle (odak yakındaki kar tanelerinde) çekilmiş bir Noel gecesi.
    Dönüş: base (H,W,3) doğrusal HDR, layers: 4 yanıp sönme grubu (H,W,3), illum: tanelere düşen ışık (H,W,3)."""
    rng = np.random.default_rng(seed)
    yy = (np.arange(H, dtype=np.float32) / H)[:, None]
    xx = (np.arange(W, dtype=np.float32) / W)[None, :]
    img = np.zeros((H, W, 3), np.float32)
    top, hor = np.array([0.002, 0.004, 0.013]), np.array([0.016, 0.023, 0.048])
    t = np.clip(yy / horizon, 0, 1)[..., None]
    img[:] = top * (1 - t) + hor * t
    img += np.array([0.055, 0.030, 0.012], np.float32) * np.exp(-((yy - horizon) / 0.07) ** 2)[..., None]
    emit = np.zeros_like(img)
    # ay
    mx, my, mr = 0.13 * W, 0.14 * H, 0.03 * H
    md = np.hypot(xx * W - mx, yy * H - my)
    emit += (np.clip(mr - md + 0.5, 0, 1) * 1.6)[..., None] * np.array([0.85, 0.9, 1.0], np.float32)
    emit += (0.05 * np.exp(-md / (0.16 * H)))[..., None] * np.array([0.5, 0.6, 0.9], np.float32)
    # uzak tepeler + orman
    xs = np.arange(W) / W
    hill = horizon + 0.035 * np.sin(xs * 5.1 + 1.3) + 0.02 * np.sin(xs * 13.7 + 0.4) - 0.01
    hy = hill * H
    hm = (np.arange(H)[:, None] > hy[None, :]).astype(np.float32)
    _paint(img, hm, (0.020, 0.027, 0.048))
    snowcap = hm * np.exp(-(np.arange(H)[:, None] - hy[None, :]) / (0.012 * H))
    img += snowcap[..., None] * np.array([0.04, 0.05, 0.07], np.float32)
    for _ in range(int(55 * W / 1280)):
        u = rng.uniform(0, 1); base_y = np.interp(u, xs, hy) + rng.uniform(0, 0.03 * H)
        th = rng.uniform(0.05, 0.11) * H; tw = th * rng.uniform(0.35, 0.5)
        _paint(img, _poly_mask(H, W, [(u * W, base_y - th), (u * W + tw / 2, base_y), (u * W - tw / 2, base_y)]),
               (0.010, 0.020, 0.028))
    # zemin (karla kaplı)
    gy = 0.74
    gm = np.clip((yy - gy) * H + 0.5, 0, 1) * np.ones((1, W), np.float32)
    gcol = np.array([0.035, 0.043, 0.072], np.float32) + np.clip((yy - gy) / (1 - gy), 0, 1)[..., None] * np.array([0.025, 0.028, 0.040], np.float32)
    img = img * (1 - gm[..., None]) + gm[..., None] * gcol
    lights = []                          # (x, y, renk, R çarpanı, parlaklık)
    # evler
    for hx, hw_, hh_, wall in [(0.04, 0.13, 0.10, (0.040, 0.026, 0.024)), (0.20, 0.11, 0.085, (0.030, 0.030, 0.038)),
                               (0.34, 0.12, 0.11, (0.045, 0.030, 0.026)), (0.47, 0.09, 0.075, (0.032, 0.028, 0.034))]:
        x0, x1 = hx * W, (hx + hw_) * W; yb = (gy + 0.01) * H; yt = yb - hh_ * H
        _paint(img, _poly_mask(H, W, [(x0, yt), (x1, yt), (x1, yb), (x0, yb)]), wall)
        rh = 0.55 * hh_ * H
        _paint(img, _poly_mask(H, W, [(x0 - 0.01 * W, yt), ((x0 + x1) / 2, yt - rh), (x1 + 0.01 * W, yt)]), (0.20, 0.22, 0.28))
        _paint(img, _poly_mask(H, W, [(x0 - 0.008 * W, yt + 0.004 * H), (x1 + 0.008 * W, yt + 0.004 * H),
                                      ((x0 + x1) / 2, yt - rh + 0.012 * H)]), (0.06, 0.05, 0.06))
        nwin = 2 if hw_ < 0.12 else 3
        for k in range(nwin):
            wx = x0 + (k + 0.5) / nwin * (x1 - x0); wy = yt + 0.35 * hh_ * H; ww, wh = 0.018 * W, 0.028 * H
            col = np.array([1.0, 0.62, 0.26]) * rng.uniform(1.6, 2.6)
            _paint(emit, _poly_mask(H, W, [(wx - ww / 2, wy - wh / 2), (wx + ww / 2, wy - wh / 2), (wx + ww / 2, wy + wh / 2), (wx - ww / 2, wy + wh / 2)]), col)
        # saçak ışıkları
        for k in range(9):
            s = k / 8; lx = x0 + s * (x1 - x0); ly = yt + 0.012 * H + 0.006 * H * np.sin(np.pi * s)
            lights.append((lx, ly, LIGHT_COLS[rng.integers(0, 6)], 0.55, 0.7))
    # sokak lambası
    lx, ly = 0.585 * W, 0.50 * H
    _paint(img, _poly_mask(H, W, [(lx - 2, ly), (lx + 2, ly), (lx + 2, (gy + 0.01) * H), (lx - 2, (gy + 0.01) * H)]), (0.01, 0.01, 0.012))
    lights.append((lx, ly, np.array([1.0, 0.72, 0.38]), 1.5, 3.0))
    # büyük Noel ağacı
    cx, top_y, base_y, bw = 0.77 * W, 0.24 * H, 0.90 * H, 0.30 * W
    for k in range(6):
        f0, f1 = k / 6, (k + 1.25) / 6
        ya_, yb_ = top_y + f0 * (base_y - top_y), top_y + min(f1, 1) * (base_y - top_y)
        w_ = bw * (0.25 + 0.75 * min(f1, 1)) / 2
        _paint(img, _poly_mask(H, W, [(cx, ya_), (cx + w_, yb_), (cx - w_, yb_)]), (0.008, 0.032, 0.020))
        img += (_poly_mask(H, W, [(cx - w_, yb_ - 0.01 * H), (cx + w_, yb_ - 0.01 * H), (cx + w_ * 0.9, yb_), (cx - w_ * 0.9, yb_)]) * 0.10)[..., None] * np.array([0.6, 0.65, 0.8], np.float32)
    _paint(img, _poly_mask(H, W, [(cx - 0.012 * W, base_y), (cx + 0.012 * W, base_y), (cx + 0.012 * W, base_y + 0.04 * H), (cx - 0.012 * W, base_y + 0.04 * H)]), (0.03, 0.015, 0.01))
    for _ in range(230):               # spiral girland: önde parlak, arkada sönük
        v = rng.uniform(0.03, 0.97) ** 0.85
        th = 2 * np.pi * 5.0 * v + rng.normal(0, 0.35)
        yv = top_y + v * (base_y - top_y) + rng.normal(0, 0.006 * H); half = bw / 2 * (0.06 + 0.94 * v) * 0.92
        front = np.cos(th)
        if front < -0.2: continue
        lights.append((cx + half * np.sin(th), yv, LIGHT_COLS[rng.integers(0, 6)], 0.75, 0.45 + 0.75 * max(front, 0)))
    lights.append((cx, top_y - 0.01 * H, np.array([1.0, 0.75, 0.3]), 1.9, 3.5))   # tepe yıldızı
    # ön planda sarkan ışık zinciri (en büyük bokeh)
    for k in range(13):
        s_ = (k + rng.uniform(0.2, 0.8)) / 13; lx = s_ * W; ly = 0.04 * H + 0.09 * H * (1 - (2 * s_ - 1) ** 2)
        lights.append((lx, ly, LIGHT_COLS[[0, 1, 2, 5, 3][k % 5]], 2.2, 0.32))
    # --- alan derinliği: sahne bulanık, ışıklar bokeh diskleri ---
    sig = 0.006 * W * bokeh
    base = gblur(img, sig) + gblur(emit, sig) + 0.35 * gblur(emit, 6 * sig)
    layers = [np.zeros_like(base) for _ in range(4)]
    illum_pts = np.zeros_like(base)
    R0 = 0.0105 * W * bokeh
    cache = {}
    for i, (x, y, col, rmul, br) in enumerate(lights):
        R = R0 * rmul * rng.uniform(0.85, 1.15)
        key = round(R, 1)
        if key not in cache: cache[key] = bokeh_disc(key)
        spr = cache[key]
        e = col * br * 0.30 / (1 + 0.15 * rmul)
        _stamp(layers[i % 4], spr, x, y, e)
        _stamp(illum_pts, np.ones((1, 1), np.float32), x, y, col * br * (R * R) * 0.4)
    illum = gblur(illum_pts, 0.08 * W) * 40 + gblur(emit, 0.05 * W) * 2.0 + np.array([0.10, 0.13, 0.20], np.float32)
    illum = illum / max(float(illum.mean()), 1e-6) * 0.5
    return dict(base=base.astype(np.float32), layers=[l.astype(np.float32) for l in layers],
                illum=illum.astype(np.float32))


def sahne_karesi(S, t):
    """t anındaki arka plan: ışıklar dört grupta yavaşça yanıp söner."""
    out = S['base'].copy()
    for k, L in enumerate(S['layers']):
        w = 0.62 + 0.38 * np.sin(2 * np.pi * (0.23 + 0.07 * k) * t + 1.7 * k) ** 2
        out += w * L
    return out


# ---------------------------------------------------------------- müzik
def _midi(m): return 440.0 * 2 ** ((m - 69) / 12)

G4, A4, B4, C5, D5, E5, D4, E4, FS4 = 67, 69, 71, 72, 74, 76, 62, 64, 66
NAKARAT = [[(B4, 1), (B4, 1), (B4, 2)], [(B4, 1), (B4, 1), (B4, 2)], [(B4, 1), (D5, 1), (G4, 1.5), (A4, .5)], [(B4, 4)],
           [(C5, 1), (C5, 1), (C5, 1.5), (C5, .5)], [(C5, 1), (B4, 1), (B4, 1), (B4, .5), (B4, .5)],
           [(B4, 1), (A4, 1), (A4, 1), (B4, 1)], [(A4, 2), (D5, 2)],
           [(B4, 1), (B4, 1), (B4, 2)], [(B4, 1), (B4, 1), (B4, 2)], [(B4, 1), (D5, 1), (G4, 1.5), (A4, .5)], [(B4, 4)],
           [(C5, 1), (C5, 1), (C5, 1.5), (C5, .5)], [(C5, 1), (B4, 1), (B4, 1), (B4, .5), (B4, .5)],
           [(D5, 1), (D5, 1), (C5, 1), (A4, 1)], [(G4, 4)]]
NAKARAT_AK = 'G G G G C G A D G G G G C G D G'.split()
KITA = [[(D4, 1), (B4, 1), (A4, 1), (G4, 1)], [(D4, 3), (D4, .5), (D4, .5)], [(D4, 1), (B4, 1), (A4, 1), (G4, 1)], [(E4, 4)],
        [(E4, 1), (C5, 1), (B4, 1), (A4, 1)], [(FS4, 4)], [(D5, 1), (D5, 1), (C5, 1), (A4, 1)], [(B4, 4)],
        [(D4, 1), (B4, 1), (A4, 1), (G4, 1)], [(D4, 3), (D4, 1)], [(D4, 1), (B4, 1), (A4, 1), (G4, 1)], [(E4, 3), (E4, 1)],
        [(E4, 1), (C5, 1), (B4, 1), (A4, 1)], [(D5, 1), (D5, 1), (D5, 1), (D5, 1)], [(E5, 1), (D5, 1), (C5, 1), (A4, 1)], [(G4, 2), (D5, 2)]]
KITA_AK = 'G G G C C D D G G G G C C D D G'.split()
AKOR = {'G': [43, 55, 59, 62], 'C': [48, 55, 60, 64], 'D': [50, 54, 57, 60], 'A': [45, 55, 61, 64]}   # D7, A7


def jingle_bells(seconds, sr=44100, bpm=132, seed=1, sadece_nakarat=True):
    """Stereo float32 (n,2). Zil (FM çan), kızak çıngırakları, bas, piyano akorları, oda yankısı."""
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    n = int(seconds * sr)
    L = np.zeros(n + 4 * sr, np.float32)
    mel = np.zeros_like(L); bells = np.zeros_like(L); bass = np.zeros_like(L); pad = np.zeros_like(L)

    def add(buf, t0, sig):
        i = int(t0 * sr)
        if i >= len(buf): return
        k = min(len(sig), len(buf) - i); buf[i:i + k] += sig[:k]

    def fm_bell(f, dur):
        tt = np.arange(int(min(dur + 1.2, 3.0) * sr)) / sr
        idx = 2.2 * np.exp(-tt / 0.18)
        env = np.minimum(tt / 0.004, 1) * np.exp(-tt / 0.75)
        return (np.sin(2 * np.pi * f * tt + idx * np.sin(2 * np.pi * 3.5 * f * tt)) * env
                + 0.25 * np.sin(2 * np.pi * 2 * f * tt) * np.exp(-tt / 0.3)).astype(np.float32)

    def piano(f, dur):
        tt = np.arange(int((dur + 0.6) * sr)) / sr
        env = np.minimum(tt / 0.006, 1) * np.exp(-tt / 0.9) * np.clip((dur + 0.6 - tt) / 0.3, 0, 1)
        s = sum(np.sin(2 * np.pi * f * h * tt) * a for h, a in [(1, 1), (2, .45), (3, .2), (4, .1)])
        return (s * env).astype(np.float32)

    def basso(f):
        tt = np.arange(int(1.1 * sr)) / sr
        env = np.minimum(tt / 0.01, 1) * np.exp(-tt / 0.45)
        return ((np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * env).astype(np.float32)

    jfreq = rng.uniform(5200, 9800, 8)
    def jingle(amp):
        tt = np.arange(int(0.22 * sr)) / sr
        s = np.zeros_like(tt)
        for f in jfreq:
            d = rng.uniform(0, 0.02)
            s += np.sin(2 * np.pi * f * rng.uniform(0.97, 1.03) * tt) * np.exp(-np.maximum(tt - d, 0) / 0.05) * (tt > d)
        s += rng.normal(0, 0.6, len(tt)) * np.exp(-tt / 0.03)
        return (s * amp / 8).astype(np.float32)

    # şarkı planı
    plan = [('intro', None, None)]
    while len(plan) * 16 * 4 * beat < seconds + 8:
        plan.append(('nakarat', NAKARAT, NAKARAT_AK))
        if not sadece_nakarat: plan.append(('kita', KITA, KITA_AK))
    t = 0.0
    for name, bars, chords in plan:
        nb = 2 if name == 'intro' else 16
        for b in range(nb):
            ch = 'G' if name == 'intro' else chords[b]
            for q in range(8):                                   # kızak çıngırakları: sekizlikler
                add(bells, t + q * beat / 2 + rng.normal(0, 0.004), jingle(1.0 if q % 2 == 0 else 0.55))
            for q in (0, 2):
                add(bass, t + q * beat, basso(_midi(AKOR[ch][0]) * (1 if q == 0 else 1.4983)))
            if name != 'intro':
                for q in (0, 2):
                    for m in AKOR[ch][1:]:
                        add(pad, t + q * beat + 0.01, piano(_midi(m), 1.7 * beat) * 0.35)
                tt_ = t
                for m, d in bars[b]:
                    add(mel, tt_, fm_bell(_midi(m + 12), d * beat))
                    add(mel, tt_ + 0.003, piano(_midi(m), d * beat) * 0.45)
                    tt_ += d * beat
            t += 4 * beat
            if t > seconds + 2: break
        if t > seconds + 2: break
    dry_l = 0.55 * mel + 0.18 * bells + 0.5 * bass + 0.30 * pad
    dry_r = 0.55 * mel + 0.24 * np.roll(bells, int(0.004 * sr)) + 0.5 * bass + 0.34 * pad
    # oda yankısı: üstel sönümlü gürültü dürtü yanıtı (FFT evrişimi)
    ir_n = int(1.9 * sr); ti = np.arange(ir_n) / sr
    out = []
    for dry, sd in ((dry_l, 3), (dry_r, 4)):
        ir = np.random.default_rng(sd).normal(0, 1, ir_n) * np.exp(-ti / 0.42); ir[0] = 0
        m = 1 << int(np.ceil(np.log2(len(dry) + ir_n)))
        wet = np.fft.irfft(np.fft.rfft(dry, m) * np.fft.rfft(ir, m), m)[:len(dry)]
        wet *= 0.22 * np.abs(dry).max() / (np.abs(wet).max() + 1e-9)
        out.append(dry + wet)
    st = np.stack(out, 1)[:n]
    st = np.tanh(1.3 * st / (np.abs(st).max() + 1e-9)) * 0.85
    fi, fo = int(0.3 * sr), int(min(2.5, seconds / 4) * sr)
    st[:fi] *= np.linspace(0, 1, fi)[:, None]; st[-fo:] *= np.linspace(1, 0, fo)[:, None]
    return st.astype(np.float32)


def wav_yaz(path, st, sr=44100):
    import wave
    pcm = (np.clip(st, -1, 1) * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())
# ==== /noel.py ====
