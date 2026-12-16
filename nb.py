"""Inti perhitungan Naive Bayes + Laplace Smoothing (Persamaan 1-4 pada paper)."""
import re
import pandas as pd

# Konfigurasi baku paper (dataset Hardiani dkk., 2021)
PAPER_KRITERIA = {
    "C1_Jenis_Kelamin": ("Jenis Kelamin (X1)", ["Laki-laki", "Perempuan"]),
    "C2_Umur_Bulan": ("Umur Balita (X2)", ["0 - 12 Bulan", "13 - 24 Bulan"]),
    "C3_Berat_Badan": ("Berat Badan (X3)", ["Gemuk", "Normal", "Kurus", "Sangat Kurus"]),
    "C4_Tinggi_Badan": ("Tinggi Badan (X4)", ["Normal", "Pendek", "Sangat Pendek"]),
}
PAPER_KELAS = ["Gizi Baik", "Gizi Kurang"]
PAPER_TARGET, PAPER_KODE = "Status_Gizi_Aktual", "Kode_Sampel_Balita"


def fmt(v, n=4):
    """Angka berformat desimal koma seperti pada paper."""
    return "-" if v != v else f"{v:.{n}f}".replace(".", ",")


class Config:
    def __init__(
        self,
        kriteria: dict[str, tuple[str, list[str]]],
        kelas: list[str],
        target: str,
        kode: str,
        positif: str,
        paper: bool = False,
    ):
        self.kriteria, self.kelas, self.target = kriteria, kelas, target
        self.kode, self.positif, self.paper = kode, positif, paper
        self.negatif = [c for c in kelas if c != positif][0]
        self.kolom = list(kriteria)
        self.dibuang = 0


def tebak_kolom(df):
    """Tebakan awal pemetaan kolom untuk file CSV apa pun."""
    cols = list(df.columns)
    if PAPER_TARGET in cols and PAPER_KODE in cols and all(k in cols for k in PAPER_KRITERIA):
        return PAPER_KODE, PAPER_TARGET, list(PAPER_KRITERIA)
    target = next((c for c in cols if re.search(r"status|gizi|kelas|label|class|target", c, re.I)), cols[-1])
    kode = next((c for c in cols if re.search(r"^(kode|id|nama)", c, re.I)), None)
    buang = {target, kode}
    fitur = [c for c in cols if c not in buang and not re.search(r"^(no|nomor|peran|sumber)", c, re.I)
             and df[c].nunique() <= 15]
    return kode, target, fitur


def siapkan(df, kode, target, fitur, positif: str | None = None):
    """Validasi data & susun konfigurasi. Melempar ValueError berisi pesan yang jelas."""
    if not fitur:
        raise ValueError("Pilih minimal satu kolom kriteria.")
    if target in fitur or target == kode:
        raise ValueError("Kolom target tidak boleh sama dengan kolom kriteria atau kode.")
    d = df[([kode] if kode else []) + fitur + [target]].copy()
    n0 = len(d)
    d = d.dropna().reset_index(drop=True)
    for c in fitur + [target]:
        d[c] = d[c].astype(str).str.strip()
    if kode is None:
        kode = "Kode"; d.insert(0, kode, ["B%d" % (i + 1) for i in range(len(d))])
    kelas = sorted(d[target].unique())
    if len(kelas) != 2:
        raise ValueError(f"Kolom target harus berisi tepat 2 kelas, ditemukan {len(kelas)}: {kelas[:6]}")
    for c in fitur:
        if d[c].nunique() > 15:
            raise ValueError(f"Kolom '{c}' memiliki {d[c].nunique()} nilai berbeda. Naive Bayes kategorik "
                             "memerlukan kategori (mis. Kurus/Normal). Kategorikan dulu nilai numeriknya.")
    paper = (set(fitur) == set(PAPER_KRITERIA) and target == PAPER_TARGET and set(kelas) == set(PAPER_KELAS)
             and all(set(d[k]) <= set(PAPER_KRITERIA[k][1]) for k in PAPER_KRITERIA))
    if paper:
        kriteria = dict(PAPER_KRITERIA); kelas = list(PAPER_KELAS)
    else:
        kriteria = {c: (c, sorted(d[c].unique())) for c in fitur}
    if positif is None or positif not in kelas:
        positif = "Gizi Kurang" if "Gizi Kurang" in kelas else kelas[1]
    cfg = Config(kriteria, kelas, target, kode, positif, paper)
    cfg.dibuang = n0 - len(d)
    return cfg, d


class Model:
    def __init__(self, train: pd.DataFrame, alpha: int, cfg: Config):
        self.cfg, self.alpha, self.N = cfg, alpha, len(train)
        t = cfg.target
        self.n_kelas = {c: int((train[t] == c).sum()) for c in cfg.kelas}
        self.prior = {c: self.n_kelas[c] / self.N for c in cfg.kelas}                  # Pers. (1)
        self.count = {(k, v, c): int(((train[k] == v) & (train[t] == c)).sum())
                      for k, (_, cats) in cfg.kriteria.items() for v in cats for c in cfg.kelas}

    def likelihood(self, k, v, c):                                                     # Pers. (2)
        den = self.n_kelas[c] + self.alpha * len(self.cfg.kriteria[k][1])
        return (self.count[(k, v, c)] + self.alpha) / den if den else 0.0

    def posterior(self, x):                                                            # Pers. (3)
        skor = {}
        for c in self.cfg.kelas:
            s = self.prior[c]
            for k in self.cfg.kolom:
                s *= self.likelihood(k, x[k], c)
            skor[c] = s
        z = sum(skor.values())
        return skor, {c: (skor[c] / z if z > 0 else float("nan")) for c in self.cfg.kelas}

    def prediksi(self, x):
        _, p = self.posterior(x)
        if any(pd.isna(v) for v in p.values()):
            raise ValueError("Semua skor bernilai nol. Pilih α = 1 untuk menghitung prediksi.")
        return max(self.cfg.kelas, key=p.__getitem__)

    def tabel_likelihood(self):
        K = self.cfg.kelas; rows = []
        for k, (lab, cats) in self.cfg.kriteria.items():
            for v in cats:
                row = {"Kriteria": lab, "Kategori": v, "Vj": len(cats)}
                for c in K: row[f"Frek. {c}"] = self.count[(k, v, c)]
                for c in K: row[f"Likelihood {c}"] = self.likelihood(k, v, c)
                for c in K: row[f"Hitung {c}"] = (f"({self.count[(k, v, c)]}+{self.alpha}) / "
                                                  f"({self.n_kelas[c]}+{self.alpha}×{len(cats)})")
                rows.append(row)
        return pd.DataFrame(rows)

    def rincian(self, x: dict[str, str]) -> pd.DataFrame:
        """Tabel sumber angka: tiap faktor beserta rumus dan substitusi nilainya (Pers. 1-3)."""
        cfg, K = self.cfg, self.cfg.kelas
        rows = [{"Faktor": "Prior P(Ck)  [Pers. 1]", **{c: f"{self.n_kelas[c]}/{self.N} = {fmt(self.prior[c])}" for c in K}}]
        for k in cfg.kolom:
            lab, cats = cfg.kriteria[k]
            rows.append({"Faktor": f"{lab} = {x[k]}  [Pers. 2]",
                         **{c: f"({self.count[(k, x[k], c)]}+{self.alpha}) / ({self.n_kelas[c]}+{self.alpha}×{len(cats)}) = "
                               f"{fmt(self.likelihood(k, x[k], c))}" for c in K}})
        skor, post = self.posterior(x); z = sum(skor.values())
        rows.append({"Faktor": "Skor = prior × semua likelihood",
                     **{c: " × ".join(fmt(f) for f in [self.prior[c]] + [self.likelihood(k, x[k], c) for k in cfg.kolom])
                           + f" = {fmt(skor[c], 6)}" for c in K}})
        rows.append({"Faktor": "Posterior = skor / jumlah skor  [Pers. 3]",
                     **{c: (f"{fmt(skor[c], 6)} / {fmt(z, 6)} = {fmt(post[c])}" if z > 0 else "semua skor 0") for c in K}})
        return pd.DataFrame(rows)


def evaluasi(model, test):
    """Peringkat prioritas + confusion matrix (kelas positif), Pers. (4)."""
    cfg = model.cfg; pos, neg = cfg.positif, cfg.negatif; rows = []
    for _, r in test.iterrows():
        x = {k: r[k] for k in cfg.kolom}
        _, p = model.posterior(x)
        rows.append({"Kode": r[cfg.kode], **{cfg.kriteria[k][0]: r[k] for k in cfg.kolom},
                     "Status Aktual": r[cfg.target], f"P({pos}|X)": p[pos], f"P({neg}|X)": p[neg],
                     "Prediksi": model.prediksi(x)})
    df = pd.DataFrame(rows).sort_values(f"P({pos}|X)", ascending=False, kind="stable").reset_index(drop=True)
    df.insert(0, "Peringkat", df.index + 1)
    a, q = df["Status Aktual"], df["Prediksi"]
    tp = int(((a == pos) & (q == pos)).sum()); fn = int(((a == pos) & (q == neg)).sum())
    fp = int(((a == neg) & (q == pos)).sum()); tn = int(((a == neg) & (q == neg)).sum())
    div = lambda x, y: x / y if y else float("nan")
    return df, dict(TP=tp, FN=fn, FP=fp, TN=tn, akurasi=div(tp + tn, tp + tn + fp + fn),
                    recall=div(tp, tp + fn), precision=div(tp, tp + fp), specificity=div(tn, tn + fp))


def bagi(d, cfg, mode, rasio=0.7, seed=42):
    """Pembagian data latih/uji. mode 'paper' = A1-A35 latih dan A36-A50 uji."""
    if mode == "paper":
        if not cfg.paper:
            raise ValueError("Mode paper hanya tersedia untuk dataset paper.")
        expected = {f"A{i}" for i in range(1, 51)}
        codes = d[cfg.kode].astype(str)
        if len(codes) != 50 or set(codes) != expected or codes.duplicated().any():
            raise ValueError("Dataset paper harus memuat tepat satu baris untuk kode A1 sampai A50.")
        train_codes = {f"A{i}" for i in range(1, 36)}
        train = d[codes.isin(train_codes)].reset_index(drop=True)
        test = d[~codes.isin(train_codes)].reset_index(drop=True)
        return train, test

    d = d.sample(frac=1, random_state=seed).reset_index(drop=True)
    n = max(1, min(len(d) - 1, round(rasio * len(d))))
    return d.iloc[:n].reset_index(drop=True), d.iloc[n:].reset_index(drop=True)
