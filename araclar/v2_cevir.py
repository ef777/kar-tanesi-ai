# Colab v2 modelini (kar_tanesi_ema.pt) telefon için ONNX'e çevirir; morfoloji eğrisini v2 veri setinden hesaplar.
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_cevir import export_net, HexUNet
ema_p, veri_p, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
onnx_p = export_net(ema_p, os.path.join(out, 'kar_net.onnx'))
ck = torch.load(ema_p, map_location='cpu', weights_only=False)
C = ck['CFG']
M = torch.load(veri_p, map_location='cpu', weights_only=False)['morph'].float()
curve = []
for g in [1.00, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.12]:
    sel = (M[:, 0] - g).abs() < 0.05
    if int(sel.sum()) >= 5: curve.append([g, round(float(M[sel, 1].median()), 4)])
meta = dict(N=C['N'], HEX_R=C['HEX_R'], C_SCALE=float(ck['C_SCALE']),
            COND_MU=[float(v) for v in ck['COND_MU']], COND_SD=[float(v) for v in ck['COND_SD']],
            CURVE=curve, COND_TABLE=None, SAMPLE_STEPS=C.get('SAMPLE_STEPS', 80), CFG_SCALE=C.get('CFG_SCALE', 2.0))
json.dump(meta, open(os.path.join(out, 'kar_meta.json'), 'w', encoding='utf-8'), indent=1)
# doğrulama: torch ↔ onnx (CPU, tek ileri geçiş)
net = HexUNet(base=C['BASE_CH'], mults=tuple(C['MULTS']), attn_res=tuple(C['ATTN_RES']), img=C['N'], hex_r=C['HEX_R'])
net.load_state_dict({k: v.float() for k, v in ck['ema'].items()}, strict=False); net.eval()
torch.manual_seed(0)
x = torch.randn(2, 1, C['N'], C['N']); t = torch.full((2,), 0.5); c = torch.zeros(2, 2); d = torch.tensor([0., 1.])
with torch.no_grad(): ref = net(x, t, c, d).numpy()
import onnxruntime as ort
o = ort.InferenceSession(onnx_p, providers=['CPUExecutionProvider']).run(None, {'x': x.numpy(), 't': t.numpy(), 'cond': c.numpy(), 'drop': d.numpy()})[0]
print('ONNX', f'{os.path.getsize(onnx_p)/2**20:.1f} MB', 'maks fark:', float(abs(o - ref).max()), 'CURVE:', curve, 'MU', meta['COND_MU'])
