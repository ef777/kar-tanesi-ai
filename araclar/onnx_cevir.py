"""Colab'da eğitilen kar_tanesi_ema.pt -> kar_model.onnx + kar_meta.json (yerel Kar Stüdyosu için).
Kullanım:  python onnx_cevir.py <kar_tanesi_ema.pt> <cikis_klasoru>
Not: Colab notebook'u yeni sürümde ONNX'i kendisi üretir; bu betik eski zip'ler içindir."""
import sys, os, json, math
import torch, torch.nn as nn, torch.nn.functional as F


def hex_dist(n):
    c = n // 2
    r = (torch.arange(n).view(n, 1) - c).expand(n, n)
    q = (torch.arange(n).view(1, n) - c).expand(n, n)
    return torch.maximum(torch.maximum(q.abs(), r.abs()), (q + r).abs())


class SinEmb(nn.Module):
    def __init__(s, dim): super().__init__(); s.dim = dim
    def forward(s, t):
        half = s.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None] * 1000 * f[None]
        return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(s, cin, cout, edim, drop=0.05):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(32, cin), nn.Conv2d(cin, cout, 3, padding=1)
        s.e = nn.Linear(edim, 2 * cout)
        s.n2, s.drop, s.c2 = nn.GroupNorm(32, cout), nn.Dropout(drop), nn.Conv2d(cout, cout, 3, padding=1)
        s.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x, e):
        h = s.c1(F.silu(s.n1(x)))
        sc, sh = s.e(F.silu(e))[:, :, None, None].chunk(2, 1)
        h = s.n2(h) * (1 + sc) + sh
        return s.c2(s.drop(F.silu(h))) + s.skip(x)


class Attn(nn.Module):
    def __init__(s, ch, heads=4):
        super().__init__()
        s.n, s.qkv, s.o, s.h = nn.GroupNorm(32, ch), nn.Conv2d(ch, 3 * ch, 1), nn.Conv2d(ch, ch, 1), heads
    def forward(s, x):
        B, C, H, W = x.shape
        q, k, v = s.qkv(s.n(x)).reshape(B, 3, s.h, C // s.h, H * W).permute(1, 0, 2, 4, 3)
        # açık softmax dikkat (ONNX/DirectML uyumlu)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(C // s.h), -1)
        y = (a @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + s.o(y)


class Down(nn.Module):
    def __init__(s, ch): super().__init__(); s.c = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
    def forward(s, x): return s.c(x)


class Up(nn.Module):
    def __init__(s, ch): super().__init__(); s.c = nn.Conv2d(ch, ch, 3, padding=1)
    def forward(s, x): return s.c(F.interpolate(x, scale_factor=2.0, mode='nearest'))


class HexUNet(nn.Module):
    def __init__(s, in_ch=3, base=64, mults=(1, 2, 3, 4), attn_res=(32, 16), img=128, nres=2, cdim=2, hex_r=63):
        super().__init__()
        edim = base * 4
        s.temb = nn.Sequential(SinEmb(base), nn.Linear(base, edim), nn.SiLU(), nn.Linear(edim, edim))
        s.cemb = nn.Sequential(nn.Linear(cdim, edim), nn.SiLU(), nn.Linear(edim, edim))
        s.null = nn.Parameter(torch.zeros(edim))
        s.inc = nn.Conv2d(in_ch, base, 3, padding=1)
        s.down, chs, ch, res = nn.ModuleList(), [base], base, img
        for i, m in enumerate(mults):
            for _ in range(nres):
                blk = nn.ModuleList([ResBlock(ch, base * m, edim)]); ch = base * m
                if res in attn_res: blk.append(Attn(ch))
                s.down.append(blk); chs.append(ch)
            if i < len(mults) - 1:
                s.down.append(nn.ModuleList([Down(ch)])); chs.append(ch); res //= 2
        s.mid = nn.ModuleList([ResBlock(ch, ch, edim), Attn(ch), ResBlock(ch, ch, edim)])
        s.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(nres + 1):
                blk = nn.ModuleList([ResBlock(ch + chs.pop(), base * m, edim)]); ch = base * m
                if res in attn_res: blk.append(Attn(ch))
                s.up.append(blk)
            if i > 0:
                s.up.append(nn.ModuleList([Up(ch)])); res *= 2
        s.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))
        hd = hex_dist(img)
        s.register_buffer('hexmask', (hd <= hex_r).float().view(1, 1, img, img), persistent=False)
        s.register_buffer('rnorm', (hd.float() / hex_r).clamp(max=1.2).view(1, 1, img, img), persistent=False)

    @staticmethod
    def _run(blk, h, e):
        for l in blk: h = l(h, e) if isinstance(l, ResBlock) else l(h)
        return h

    def forward(s, xt, t, cond, drop):
        B = xt.shape[0]
        x = torch.cat([xt, s.hexmask.expand(B, -1, -1, -1), s.rnorm.expand(B, -1, -1, -1)], 1)
        ce = s.cemb(cond)
        ce = drop[:, None] * s.null[None] + (1 - drop[:, None]) * ce
        e = s.temb(t) + ce
        h = s.inc(x); hs = [h]
        for blk in s.down:
            h = s._run(blk, h, e); hs.append(h)
        h = s._run(s.mid, h, e)
        for blk in s.up:
            if isinstance(blk[0], Up): h = blk[0](h); continue
            h = s._run(blk, torch.cat([h, hs.pop()], 1), e)
        return s.out(h)


class Guided(nn.Module):
    """Tek çağrıda sınıflandırıcısız rehberlik: v = v_ø + w (v_c − v_ø)."""
    def __init__(s, net): super().__init__(); s.net = net
    def forward(s, x, t, cond, w):
        B = x.shape[0]
        drop = torch.cat([torch.zeros(B), torch.ones(B)]).to(x.dtype)
        vv = s.net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([cond, cond]), drop)
        vc, vu = vv[:B], vv[B:]
        return vu + w.view(-1, 1, 1, 1) * (vc - vu)


# (φ, D_f) morfoloji eğrisi: eğitim verisinin saçılım grafiğinden (plaka → eğrelti) — eski zip'lerde veri tablosu yok
DEFAULT_CURVE = [[1.00, 0.975], [0.90, 0.985], [0.80, 1.00], [0.70, 1.04], [0.60, 1.08], [0.50, 1.11],
                 [0.40, 1.17], [0.30, 1.25], [0.20, 1.33], [0.12, 1.36]]


def export(ck_path, out_dir, cond_table=None):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    C = ck['CFG']
    net = HexUNet(base=C['BASE_CH'], mults=tuple(C['MULTS']), attn_res=tuple(C['ATTN_RES']), img=C['N'], hex_r=C['HEX_R'])
    missing, unexpected = net.load_state_dict({k: v.float() for k, v in ck['ema'].items()}, strict=False)
    assert not unexpected and not [m for m in missing if m not in ('hexmask', 'rnorm')], (missing, unexpected)
    net.eval()
    g = Guided(net).eval()
    N = C['N']
    x = torch.randn(2, 1, N, N); t = torch.full((2,), 0.5); cond = torch.zeros(2, 2); w = torch.full((2,), 2.0)
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, 'kar_model.onnx')
    torch.onnx.export(g, (x, t, cond, w), onnx_path, input_names=['x', 't', 'cond', 'w'], output_names=['v'],
                      dynamic_axes={'x': {0: 'B'}, 't': {0: 'B'}, 'cond': {0: 'B'}, 'w': {0: 'B'}, 'v': {0: 'B'}},
                      opset_version=17, dynamo=False)
    meta = dict(N=N, HEX_R=C['HEX_R'], C_SCALE=float(ck['C_SCALE']),
                COND_MU=[float(v) for v in ck['COND_MU']], COND_SD=[float(v) for v in ck['COND_SD']],
                CURVE=DEFAULT_CURVE, COND_TABLE=cond_table, SAMPLE_STEPS=C.get('SAMPLE_STEPS', 80),
                CFG_SCALE=C.get('CFG_SCALE', 2.0))
    with open(os.path.join(out_dir, 'kar_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    with torch.no_grad():
        ref = g(x, t, cond, w).numpy()
    return onnx_path, ref, (x, t, cond, w)


if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else 'kar_tanesi_ema.pt'
    out = sys.argv[2] if len(sys.argv) > 2 else 'model'
    p, ref, inp = export(src, out)
    import onnxruntime as ort
    s = ort.InferenceSession(p, providers=['CPUExecutionProvider'])
    o = s.run(None, {'x': inp[0].numpy(), 't': inp[1].numpy(), 'cond': inp[2].numpy(), 'w': inp[3].numpy()})[0]
    print('ONNX ->', p, f'{os.path.getsize(p)/2**20:.0f} MB', ' maks fark torch↔onnx:', float(abs(o - ref).max()))


def export_net(ck_path, out_path):
    """Ham ağ (rehberlik uygulamada): girdi x(B,1,N,N), t(B), cond(B,2), drop(B) 0/1 -> v(B,1,N,N)."""
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    C = ck['CFG']
    net = HexUNet(base=C['BASE_CH'], mults=tuple(C['MULTS']), attn_res=tuple(C['ATTN_RES']), img=C['N'], hex_r=C['HEX_R'])
    net.load_state_dict({k: v.float() for k, v in ck['ema'].items()}, strict=False)
    net.eval()
    N = C['N']
    inp = (torch.randn(2, 1, N, N), torch.full((2,), 0.5), torch.zeros(2, 2), torch.tensor([0., 1.]))
    torch.onnx.export(net, inp, out_path, input_names=['x', 't', 'cond', 'drop'], output_names=['v'],
                      dynamic_axes={k: {0: 'B'} for k in ['x', 't', 'cond', 'drop', 'v']}, opset_version=17, dynamo=False)
    return out_path
