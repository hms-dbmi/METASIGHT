import numpy as np
from itertools import combinations_with_replacement
from typing import Dict, List
_EPS = 1e-6
def _logit(p):
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))
def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))
def _idxmap(spec_order, fm_names):
    pos = {n: i for i, n in enumerate(list(fm_names))}
    return [pos.get(n, i) for i, n in enumerate(list(spec_order))]

def _sim_m1(P):
    with np.errstate(invalid="ignore"):
        return np.clip(np.nanmean(P, axis=0), 0.0, 1.0)
def _logitmean_m1(P):
    ok = np.isfinite(P); lg = np.where(ok, _logit(P), np.nan)
    with np.errstate(invalid="ignore"):
        return np.clip(_sig(np.nanmean(lg, axis=0)), 0.0, 1.0)
def _wmean_m1(P, w):
    w = np.asarray(w, float)[:, None]; ok = np.isfinite(P)
    num = np.nansum(np.where(ok, P, 0.0) * np.where(ok, w, 0.0), axis=0)
    den = np.nansum(np.where(ok, w, 0.0), axis=0)
    return np.clip(np.where(den > 0, num / den, np.nan), 0.0, 1.0)
def _bestfm_m1(P, i, fb):
    p = P[i]
    return np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), fb)
def _lr_m1(P, coef, b):
    K, N = P.shape
    X = _logit(np.where(np.isfinite(P), np.clip(P, _EPS, 1 - _EPS), 0.5))
    z = np.asarray(coef, float) @ X + float(b)
    return np.clip(_sig(z), 0.0, 1.0)

def _logits_NK(P):
    return _logit(np.where(np.isfinite(P), np.clip(P, _EPS, 1 - _EPS), 0.5)).T
def _poly_feats(L, degree):
    N, K = L.shape; cols = []
    for d in range(1, int(degree) + 1):
        for combo in combinations_with_replacement(range(K), d):
            v = np.ones(N)
            for k in combo:
                v = v * L[:, k]
            cols.append(v)
    return np.column_stack(cols)
def _poly_m1(P, node):
    X = _poly_feats(_logits_NK(P), node["degree"])
    return np.clip(_sig(X @ np.asarray(node["coef"], float) + float(node["b"])), 0.0, 1.0)
def _rff_m1(P, node):
    L = _logits_NK(P); Ls = (L - np.asarray(node["mean"], float)) / np.asarray(node["std"], float)
    X = np.cos(Ls @ np.asarray(node["W"], float).T + np.asarray(node["b"], float))
    return np.clip(_sig(X @ np.asarray(node["coef"], float) + float(node["int"])), 0.0, 1.0)

def _rankmean_m1(P):
    K, N = P.shape; R = np.full((K, N), np.nan)
    for i in range(K):
        v = P[i]; ok = np.isfinite(v); m = int(ok.sum())
        if m == 0:
            continue
        ranks = np.argsort(np.argsort(v[ok]))
        R[i, ok] = ranks / (m - 1) if m > 1 else 0.5
    with np.errstate(invalid="ignore"):
        return np.clip(np.nanmean(R, axis=0), 0.0, 1.0)


def _base_m1(node, P, ct):
    t = node["t"]
    if t == "sim": return _sim_m1(P)
    if t == "rankmean": return _rankmean_m1(P)
    if t == "poly": return _poly_m1(P, node)
    if t == "rff": return _rff_m1(P, node)
    if t == "protect":
        out = np.asarray(_base_m1(node["base"], P, ct), float).copy(); sim = _sim_m1(P)
        for cancer, idx in node["overrides"].items():
            m = (ct == cancer)
            if m.any():
                out[m] = _bestfm_m1(P[:, m], int(idx), sim[m])
        return out
    if t == "logitmean": return _logitmean_m1(P)
    if t == "wmean": return _wmean_m1(P, node["w"])
    if t == "bestfm": return _bestfm_m1(P, int(node["idx"]), _sim_m1(P))
    if t == "blend":
        sim = _sim_m1(P); bf = _bestfm_m1(P, int(node["idx"]), sim)
        l = float(node["lam"]); return l * bf + (1 - l) * sim
    if t == "lr": return _lr_m1(P, node["coef"], node["b"])
    if t == "mix":
        g = float(node["g"]); return g * _base_m1(node["a"], P, ct) + (1 - g) * _base_m1(node["b"], P, ct)
    if t == "routed":
        out = _base_m1(node.get("default", {"t": "sim"}), P, ct)
        ctv = np.asarray(ct, dtype=object)
        for cancer, sub in node["cells"].items():
            m = (ctv == cancer)
            if m.any():
                out = out.copy(); out[m] = _base_m1(sub, P[:, m], ctv[m])
        return out
    raise ValueError("bad node " + str(t))

def _renorm3(M):
    s = np.nansum(M, axis=1, keepdims=True)
    return np.where(s > 0, M / s, np.nan)
def _sim_m2(P):
    with np.errstate(invalid="ignore"):
        m = np.nanmean(P, axis=0)
    return _renorm3(m)
def _bestfm_m2(P, i):
    p = P[i].copy(); sim = _sim_m2(P)
    bad = ~np.isfinite(p).all(axis=1)
    p[bad] = sim[bad]; return _renorm3(p)
def _wmean3(P, w):
    w = np.asarray(w, float)[:, None, None]; ok = np.isfinite(P)
    num = np.nansum(np.where(ok, P, 0.0) * np.where(ok, w, 0.0), axis=0)
    den = np.nansum(np.where(ok, w, 0.0), axis=0)
    return _renorm3(np.where(den > 0, num / den, np.nan))
def _lr3_m2(P, coef, b):
    K, N, _ = P.shape; out = np.zeros((N, 3))
    for c in range(3):
        Xc = _logit(np.where(np.isfinite(P[:, :, c]), np.clip(P[:, :, c], _EPS, 1 - _EPS), 0.5))
        out[:, c] = _sig(np.asarray(coef[c], float) @ Xc + float(b[c]))
    return _renorm3(out)

def _poly3_m2(P, node):
    K, N, _ = P.shape; out = np.zeros((N, 3)); deg = node["degree"]
    for c in range(3):
        L = _logit(np.where(np.isfinite(P[:, :, c]), np.clip(P[:, :, c], _EPS, 1 - _EPS), 0.5)).T
        X = _poly_feats(L, deg)
        out[:, c] = _sig(X @ np.asarray(node["coef"][c], float) + float(node["b"][c]))
    return _renorm3(out)
def _rff3_m2(P, node):
    K, N, _ = P.shape; out = np.zeros((N, 3))
    for c in range(3):
        L = _logit(np.where(np.isfinite(P[:, :, c]), np.clip(P[:, :, c], _EPS, 1 - _EPS), 0.5)).T
        Ls = (L - np.asarray(node["mean"][c], float)) / np.asarray(node["std"][c], float)
        X = np.cos(Ls @ np.asarray(node["W"][c], float).T + np.asarray(node["b"][c], float))
        out[:, c] = _sig(X @ np.asarray(node["coef"][c], float) + float(node["int"][c]))
    return _renorm3(out)

def _rankmean3_m2(P):
    K, N, _ = P.shape; out = np.zeros((N, 3))
    for c in range(3):
        R = np.full((K, N), np.nan)
        for i in range(K):
            v = P[i, :, c]; ok = np.isfinite(v); m = int(ok.sum())
            if m == 0:
                continue
            R[i, ok] = np.argsort(np.argsort(v[ok])) / (m - 1) if m > 1 else 0.5
        with np.errstate(invalid="ignore"):
            out[:, c] = np.nanmean(R, axis=0)
    return _renorm3(out)


def _base_m2(node, P, ct):
    t = node["t"]
    if t == "sim": return _sim_m2(P)
    if t == "rankmean3": return _rankmean3_m2(P)
    if t == "wmean3": return _wmean3(P, node["w"])
    if t == "poly3": return _poly3_m2(P, node)
    if t == "rff3": return _rff3_m2(P, node)
    if t == "protect":
        out = np.asarray(_base_m2(node["base"], P, ct), float).copy()
        for cancer, idx in node["overrides"].items():
            m = (ct == cancer)
            if m.any():
                out[m] = _bestfm_m2(P[:, m], int(idx))
        return _renorm3(out)
    if t == "bestfm": return _bestfm_m2(P, int(node["idx"]))
    if t == "blend":
        sim = _sim_m2(P); bf = _bestfm_m2(P, int(node["idx"])); l = float(node["lam"])
        return _renorm3(l * bf + (1 - l) * sim)
    if t == "lr3": return _lr3_m2(P, node["coef"], node["b"])
    if t == "mix":
        g = float(node["g"]); return _renorm3(g * _base_m2(node["a"], P, ct) + (1 - g) * _base_m2(node["b"], P, ct))
    if t == "routed":
        out = _base_m2(node.get("default", {"t": "sim"}), P, ct)
        ctv = np.asarray(ct, dtype=object)
        for cancer, sub in node["cells"].items():
            m = (ctv == cancer)
            if m.any():
                out = out.copy(); out[m] = _base_m2(sub, P[:, m], ctv[m])
        return out
    raise ValueError("bad node " + str(t))

def _cal1(p, tb):
    return _sig(float(tb[0]) * _logit(np.clip(p, _EPS, 1 - _EPS)) + float(tb[1]))
def _apply_cal_m1(p, cal, ct):
    if cal is None:
        return p
    if isinstance(cal, dict):
        out = np.asarray(p, float).copy(); seen = np.zeros(len(p), bool)
        for c, tb in cal.get("by_cancer", {}).items():
            m = (ct == c); out[m] = _cal1(p[m], tb); seen |= m
        dft = cal.get("default")
        if dft is not None and (~seen).any():
            out[~seen] = _cal1(p[~seen], dft)
        return np.clip(out, 0.0, 1.0)
    return np.clip(_cal1(p, cal), 0.0, 1.0)
def _apply_cal_m2(M, cal, ct):
    if cal is None:
        return M
    out = np.asarray(M, float).copy()
    if isinstance(cal, dict):
        seen = np.zeros(len(M), bool)
        for c, tbs in cal.get("by_cancer", {}).items():
            m = (ct == c)
            for k in range(3):
                out[m, k] = _cal1(M[m, k], tbs[k])
            seen |= m
        dft = cal.get("default")
        if dft is not None and (~seen).any():
            for k in range(3):
                out[~seen, k] = _cal1(M[~seen, k], dft[k])
    else:
        for k in range(3):
            out[:, k] = _cal1(M[:, k], cal[k])
    return out

def run_blend(SPEC, fm_probs, fm_names, cancer_types, context=None):
    P = np.asarray(fm_probs, float)
    order = _idxmap(SPEC.get("fm_order", fm_names), fm_names)
    P = P[order]
    ct = np.asarray(cancer_types, dtype=object)
    if SPEC["model"] == "Model_1":
        p = _base_m1(SPEC["base"], P, ct)
        return _apply_cal_m1(p, SPEC.get("calib"), ct)
    else:
        M = _base_m2(SPEC["base"], P, ct)
        M = _apply_cal_m2(M, SPEC.get("calib"), ct)
        if SPEC.get("renorm", True):
            M = _renorm3(M)
        return M

SPEC = {'model': 'Model_2', 'fm_order': ['CHIEF', 'GIGAPATH', 'KEEP', 'MUSK'], 'base': {'t': 'routed', 'cells': {'ACC': {'t': 'lr3', 'coef': [[-0.044377245953406724, 0.1822446801446326, 0.09969048011213447, 0.10595091249003542], [-0.0004953924115152209, 0.20254939663614574, 0.082809129910508, -0.028629861971519188], [0.0864996532878612, 0.11376502023286322, -0.019629894014624977, 0.033998571990384585]], 'b': [-0.6450390830497696, 0.434062925609333, -1.1472361151409944]}, 'BLCA': {'t': 'lr3', 'coef': [[0.05309726836453173, -0.0072629012296155804, 0.012716344366375757, 0.006394009546277121], [0.02856372775988149, -0.06956625463549071, -0.03557517620193668, 0.089720638533537], [0.09752143345898327, -0.0001479044458862448, 0.032011587175569525, -0.02626382757106086]], 'b': [0.10526345867496813, -0.8673144620694194, -1.283429768745105]}, 'BRCA': {'t': 'lr3', 'coef': [[-0.1850992264473301, 0.12146391488213601, 0.06315650579060944, 0.35276088255185073], [-0.30486195898451063, 0.025717939599977147, 0.1284539562671746, 0.5396597046058733], [0.008229519482956337, 0.28443257077783857, -0.11550380383448615, 0.21015774480980387]], 'b': [2.579772731227893, -2.8356861336826715, -2.972689595140547]}, 'CESC': {'t': 'lr3', 'coef': [[0.02419731742101457, 0.0634647023944578, 0.16787550334359724, 0.012470325324032706], [0.11126550179292255, -0.026199311868347706, 0.21042478702021225, 0.05361601510252097], [-0.03853704720851499, 0.06965474364282442, 0.08550010267254943, 0.07687366952559141]], 'b': [0.7793241094801847, -0.9255597619547243, -1.7258914991329575]}, 'CHOL': {'t': 'mix', 'a': {'t': 'lr3', 'coef': [[0.26916384440872904, 0.1168258935821935, -0.023436934972637415, 0.08178535797885456], [-0.06856601549058614, 0.16908093176692657, 0.16490539824954578, -0.215806551799289], [0.38184299483273226, -0.11508992619820065, 0.16656043580694138, 0.16967608019874295]], 'b': [-0.6122480727633538, -1.990937345448319, 1.1857593005440805]}, 'b': {'t': 'bestfm', 'idx': 2}, 'g': 0.9600000000000006}, 'ESCA': {'t': 'mix', 'a': {'t': 'lr3', 'coef': [[-0.029680311140980856, 0.05494554156391631, 0.11315253910749115, -0.012961924225654462], [-0.0827644928366758, 0.10412816440686228, -0.11271625877136415, -0.24155197836440057], [0.054865861254707646, -0.028483089385724632, 0.05558591086378381, -0.11718290804077697]], 'b': [-1.1521581177225908, 0.07281664366593457, -1.3102505190996891]}, 'b': {'t': 'bestfm', 'idx': 2}, 'g': 0.7200000000000004}, 'HNSC': {'t': 'lr3', 'coef': [[0.09019646517132801, 0.10603103873894452, 0.08194414288527273, 0.1482073088576768], [0.21122056558445, -0.0009738025989758448, 0.20006509261047564, 0.08448722526923276], [0.015574023513578714, 0.13109983747952064, 0.07668261099637827, 0.15086882881155844]], 'b': [-0.1461099533101564, -0.8125992285824681, 0.08004385813691971]}, 'LIHC': {'t': 'lr3', 'coef': [[0.018576806902086976, 0.05400439033603004, 0.057489399680172054, 0.007905514115953477], [-0.01448959533158155, -0.1093882401718373, 0.08238319911612695, 0.2627975100796242], [-0.001465005982284956, 0.1089531093827125, 0.0819196553848704, -0.021284027861735652]], 'b': [-0.1458216311345941, -1.968452038542932, 0.01390403213261365]}, 'LUAD': {'t': 'lr3', 'coef': [[0.06517114911611424, 0.08263574514970784, 0.09922889814299687, 0.14173179287912288], [0.0471800557198729, 0.11231117916626855, 0.07746186541512316, 0.12864202040117764], [0.06802841934689091, 0.08564038467749717, 0.11308065650846864, 0.08074762311912277]], 'b': [0.01697276183881363, -0.33336348149630185, -0.6972595437707391]}, 'LUSC': {'t': 'blend', 'idx': 2, 'lam': 0.3}, 'MESO': {'t': 'lr3', 'coef': [[-0.09481960243268982, 0.0964670718330452, 0.19689865417931401, 0.09458388240189758], [0.046613297799164406, 0.015165385420274962, 0.17484766813665295, -0.10471726880876765], [-0.03847806114340223, 0.13002579877331402, 0.060843013380642394, 0.001985310828065199]], 'b': [-2.2372769248603364, -1.3038587030110527, 1.1753023456815666]}, 'PAAD': {'t': 'lr3', 'coef': [[0.12271409691388983, 0.020434739620625877, 0.11037728497916803, 0.03744107249144067], [-0.030242126094498195, 0.0609535201042745, -0.014662907530549973, 0.05449854948019696], [-0.19637480560974055, 0.04650779958441527, -0.03882263317079432, 0.0985665468830857]], 'b': [-1.1760711717118104, 0.5646470246901467, -1.4742765832829663]}, 'PRAD': {'t': 'lr3', 'coef': [[0.022023458732205854, 0.08871267376895038, 0.014627565414808613, 0.05895659949839226], [-0.1499409891682214, 0.37419650264110144, 0.12796051960055907, -0.07117361471069449], [0.01649330450159112, 0.09111082168062792, 0.02390305343185546, 0.05278125339018003]], 'b': [0.4278550966047383, -3.811587052298885, -0.3673172147230731]}, 'SKCM': {'t': 'lr3', 'coef': [[0.012527564313785024, -0.007469082840649336, -0.017415581690084236, 0.007628731134142889], [0.008794922173304106, -0.008498156339151052, 0.009236843636338428, 0.01873753078411186], [-0.02056235473736309, 0.028481386224334496, -0.03561449654043615, 0.029697911388652208]], 'b': [0.14679636203282398, -1.0577897946469472, -1.2655881154054411]}, 'STAD': {'t': 'lr3', 'coef': [[0.11706746920572764, -0.04436844388043006, 0.07603680582930644, 0.04238344361238245], [0.1295727566355093, -0.08638327023072345, 0.04563715121886523, 0.023383615369903025], [-0.08234255874272776, 0.054199921947449985, 0.319780623201342, 0.04063402440280093]], 'b': [-0.31541135763154476, -0.4495439786361943, -0.5928467272748025]}, 'TGCT': {'t': 'mix', 'a': {'t': 'lr3', 'coef': [[-0.10940221525403504, 0.038034312143900566, 0.07521797146600827, -0.05102637956886665], [0.04322228575316843, 0.2963385471962551, -0.12777678203370813, -0.0006516568465294396], [-0.08668570314347052, -0.011025796856274948, 0.09514885919926656, -0.05936414101082357]], 'b': [0.891981231381816, -2.825525524350388, -1.1861200166912818]}, 'b': {'t': 'bestfm', 'idx': 1}, 'g': 0.8900000000000006}, 'THCA': {'t': 'lr3', 'coef': [[-0.0347915992011896, 0.08723765639294566, -0.05594054526257305, 0.14627627527102938], [-0.12350194166618837, 0.03934316903090041, -0.1006580852470611, 0.02546321472356475], [-0.001998825008313541, 0.19598177643972495, -0.06765489252977878, 0.10681212063703241]], 'b': [1.70143684986312, -4.405858544728606, -1.5769014336669223]}, 'UVM': {'t': 'lr3', 'coef': [[0.028355984108054965, 0.13167787847919607, 0.015620109825644395, -0.01666213166068718], [-0.037151633600377466, 0.13257557391068095, 0.13871506420694507, -0.12336366799619543], [0.0, 0.0, 0.0, 0.0]], 'b': [-0.9453627245856393, 1.2604247820192456, 0.0]}}, 'default': {'t': 'sim'}}, 'renorm': False, 'calib': {'by_cancer': {'ACC': [[1.15, 0.10000000000000009], [1.15, -0.09999999999999987], [0.7, -0.5]], 'BLCA': [[1.318, -0.09999999999999987], [1.15, 0.10000000000000009], [1.15, 0.30000000000000004]], 'BRCA': [[0.7, 0.7000000000000002], [0.7, -0.7], [0.7, -1.3]], 'CESC': [[0.85, 0.10000000000000009], [0.85, -0.09999999999999987], [0.7, -0.7]], 'CHOL': [[1.15, -0.09999999999999987], [1.15, 0.30000000000000004], [1.318, -0.09999999999999987]], 'ESCA': [[1.318, 0.30000000000000004], [1.655, -0.09999999999999987], [2.495, 1.5]], 'HNSC': [[1.15, -0.09999999999999987], [0.85, -0.09999999999999987], [1.0, 0.10000000000000009]], 'LIHC': [[0.85, -0.09999999999999987], [1.823, 1.5], [1.15, -0.09999999999999987]], 'LUAD': [[0.85, 0.10000000000000009], [0.7, -0.5], [1.0, -0.09999999999999987]], 'LUSC': [[0.55, 0.7000000000000002], [0.4, -1.1], [1.0, -0.09999999999999987]], 'MESO': [[0.85, -0.2999999999999998], [2.159, 1.5], [0.85, 0.10000000000000009]], 'PAAD': [[1.486, 0.9000000000000004], [1.0, -0.09999999999999987], [1.486, 0.7000000000000002]], 'PRAD': [[0.85, 0.10000000000000009], [0.7, -1.3], [0.85, -0.09999999999999987]], 'SKCM': [[0.4, 0.10000000000000009], [1.823, 0.9000000000000004], [1.486, 0.7000000000000002]], 'STAD': [[1.0, -0.09999999999999987], [0.85, -0.09999999999999987], [1.318, 0.30000000000000004]], 'TGCT': [[1.486, -0.2999999999999998], [0.7, -0.8999999999999999], [0.85, -0.09999999999999987]], 'THCA': [[1.15, -0.2999999999999998], [0.85, -0.5], [1.0, 0.10000000000000009]], 'UVM': [[1.15, 0.9000000000000004], [1.486, 1.1], [1.0, -0.09999999999999987]]}, 'default': [[1.0, 0.10000000000000009], [1.0, -0.09999999999999987], [1.0, -0.09999999999999987]]}}

def get_ensemble_function():
    def ensemble_blend(fm_probs, fm_names, cancer_types, context=None):
        return run_blend(SPEC, fm_probs, fm_names, cancer_types, context)
    return ensemble_blend
