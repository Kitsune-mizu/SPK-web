import pandas as pd
import streamlit as st
from pathlib import Path
from nb import Model, evaluasi, tebak_kolom, siapkan, bagi, fmt

HERE = Path(__file__).parent
LEBAR_GAMBAR = 860  # semua gambar pada tab panduan memakai lebar yang sama

st.set_page_config(
    page_title="SPK Status Gizi Balita",
    page_icon=":material/health_and_safety:",
    layout="wide",
)

st.markdown("""
<style>
.block-container {
    padding-top: 3.6rem;
    padding-bottom: 3rem;
    max-width: 1260px;
}
h1 {
    margin-bottom: 0.2rem;
    font-size: 1.85rem;
    color: #2E211B;
}
h2, h3 {
    margin-top: 0.5rem;
    margin-bottom: 0.45rem;
    color: #5C4033;
}
h4 {
    margin-top: 0.4rem;
    margin-bottom: 0.45rem;
    color: #5E7260;
}
[data-testid="stCaptionContainer"] {
    color: #78675C;
}
section[data-testid="stSidebar"] {
    border-right: 1px solid #E2D5C5;
}
button[data-baseweb="tab"] {
    padding: 0.65rem 1rem;
    font-weight: 500;
    color: #78675C;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #2E211B;
    background: rgba(140, 98, 57, 0.08);
    border-radius: 8px 8px 0 0;
}
div[data-testid="stMetric"] {
    background: #F6EFE6;
    border: 1px solid #E2D5C5;
    border-top: 3px solid #5E7260;
    border-radius: 10px;
    padding: 0.85rem 1rem;
}
[data-testid="stMetricLabel"] {
    color: #78675C;
}
[data-testid="stMetricValue"] {
    color: #6E4726;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFDF9;
    border-color: #E2D5C5 !important;
    border-radius: 12px;
    padding: 0.65rem 0.85rem;
}
div[data-testid="stElementContainer"]:has([data-testid="stImage"]),
div[data-testid="stImage"],
div[data-testid="stImage"] img {
    display: block;
    max-width: 100%;
    margin-left: auto !important;
    margin-right: auto !important;
    align-self: center !important;
}
div[data-testid="stImageCaption"] {
    text-align: center;
    color: #78675C;
}
</style>
""", unsafe_allow_html=True)

with st.container(border=True):
    st.title(":material/health_and_safety: SPK Status Gizi dan Prioritas Intervensi Balita")
    st.caption("Metode Naive Bayes dengan Laplace Smoothing. Urutan tab mengikuti alur sistem pada Gambar 3 di paper.")


def tex(v, n=4):
    return fmt(v, n).replace(",", "{,}")


def pct(v):
    return fmt(v * 100, 2) + "%"


# ================= sidebar =================
with st.sidebar:
    st.header(":material/database: 1. Data")
    up = st.file_uploader(
        "Unggah dataset CSV (opsional)",
        type="csv",
        help="Kosongkan untuk memakai dataset paper (50 balita, Dinas Kesehatan Kab. Simalungun).",
    )
    st.caption("Tanpa unggahan, aplikasi memakai dataset bawaan paper.")

try:
    data = pd.read_csv(up) if up is not None else pd.read_csv(HERE / "Dataset_SPK_Naive_Bayes_Gizi_Balita.csv")
except Exception as e:
    st.error(f"CSV tidak dapat dibaca: {e}", icon=":material/error:")
    st.stop()

kode0, target0, fitur0 = tebak_kolom(data)
with st.sidebar:
    with st.expander(":material/view_column: Pemetaan kolom (otomatis)", expanded=up is not None):
        cols = list(data.columns)
        target = st.selectbox("Kolom target (kelas)", cols, index=cols.index(target0))
        kode = st.selectbox("Kolom kode/ID", ["(buat otomatis)"] + cols, index=(cols.index(kode0) + 1) if kode0 else 0)
        fitur = st.multiselect("Kolom kriteria", [c for c in cols if c != target], default=[c for c in fitur0 if c != target])
    kode = None if kode == "(buat otomatis)" else kode
    try:
        cfg, d = siapkan(data, kode, target, fitur)
    except ValueError as e:
        st.error(str(e), icon=":material/error:")
        st.stop()
    if cfg.dibuang:
        st.warning(f"{cfg.dibuang} baris dengan nilai kosong dibuang.", icon=":material/warning:")
    with st.expander(":material/call_split: Pembagian data latih dan uji", expanded=True):
        opsi = ["Acak (rasio dapat diatur)"] + (["Sesuai paper (A1-A35 latih, A36-A50 uji)"] if cfg.paper else [])
        mode = "paper" if cfg.paper and st.radio("Mode", opsi, index=len(opsi) - 1).startswith("Sesuai") else "acak"
        if mode == "acak":
            rasio = st.slider("Proporsi data latih", 0.5, 0.9, 0.7, 0.05)
            seed = st.number_input("Seed acak", 0, 9999, 42, help="Angka yang sama menghasilkan pembagian yang sama.")
        else:
            rasio, seed = 0.7, 42
    if not cfg.paper:
        cfg.positif = st.selectbox("Kelas yang diprioritaskan (positif)", cfg.kelas, index=cfg.kelas.index(cfg.positif))
        cfg.negatif = [c for c in cfg.kelas if c != cfg.positif][0]
    st.divider()
    st.header(":material/tune: 2. Parameter")
    alpha = st.radio(
        "Laplace Smoothing (α)",
        [1, 0],
        format_func=lambda a: "α = 1 (disarankan)" if a == 1 else "α = 0 (tanpa smoothing)",
        help="α = 1 menambah 1 pada setiap hitungan agar tidak ada likelihood nol.",
    )

try:
    latih0, uji = bagi(d, cfg, mode, rasio, seed)
except ValueError as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
sig = (up.name if up else None, target, tuple(fitur), kode, mode, rasio, seed)
if st.session_state.get("sig") != sig:
    st.session_state.sig = sig
    st.session_state.latih = latih0
    st.session_state.pop("editor", None)
if min(len(latih0), len(uji)) == 0:
    st.error("Data latih atau data uji kosong. Ubah proporsi pembagian.", icon=":material/error:")
    st.stop()
pos, neg = cfg.positif, cfg.negatif

tabs = st.tabs([
    ":material/menu_book: Panduan & alur",
    ":material/edit_note: 1. Data latih",
    ":material/model_training: 2. Model",
    ":material/child_care: 3. Balita baru",
    ":material/calculate: 4. Perhitungan",
    ":material/leaderboard: 5. Peringkat",
    ":material/fact_check: 6. Evaluasi",
])

# ---------- Panduan & alur
with tabs[0]:
    with st.container(border=True):
        st.subheader(":material/checklist: Cara menggunakan aplikasi")
        st.markdown(
            "1. **Data** (sidebar): pakai dataset paper atau unggah CSV Anda sendiri.\n"
            "2. **Parameter** (sidebar): biarkan α = 1, atau coba α = 0 untuk melihat masalah *zero frequency*.\n"
            "3. **Tab 1**: lihat atau ubah data latih. Semua hasil langsung ikut berubah.\n"
            "4. **Tab 2**: lihat probabilitas prior dan likelihood yang dipelajari model.\n"
            "5. **Tab 3**: pilih kategori seorang balita untuk diklasifikasikan.\n"
            "6. **Tab 4**: lihat dari mana angka hasilnya berasal, langkah demi langkah.\n"
            "7. **Tab 5 dan 6**: lihat peringkat prioritas dan seberapa akurat model pada data uji."
        )
    st.subheader(":material/account_tree: Diagram alur sistem")
    for nama, cap in [
        ("Gambar3_Alur_Sistem.png", "Gambar 3. Alur kerja sistem web SPK status gizi balita"),
        ("Gambar2_Use_Case.png", "Gambar 2. Use case diagram sistem pendukung keputusan status gizi balita"),
        ("Gambar1_Alur_Penelitian.png", "Gambar 1. Alur penelitian"),
    ]:
        with st.container(border=True):
            st.image(str(HERE / "gambar" / nama), caption=cap, width=LEBAR_GAMBAR)

# ---------- 1. data latih
with tabs[1]:
    st.subheader(":material/edit_note: 1. Kelola data latih")
    st.caption(
        "Data latih dipakai model untuk belajar. Anda bisa mengubah isi sel, menambah baris di bagian bawah tabel, "
        "atau menghapus baris. Perubahan langsung memengaruhi tab 2 sampai 6."
    )
    cf = {k: st.column_config.SelectboxColumn(lab, options=cats, required=True) for k, (lab, cats) in cfg.kriteria.items()}
    cf[cfg.target] = st.column_config.SelectboxColumn(
        "Status Gizi Aktual" if cfg.paper else cfg.target, options=cfg.kelas, required=True
    )
    kol = [cfg.kode] + cfg.kolom + [cfg.target]
    edit = st.data_editor(st.session_state.latih[kol], column_config=cf, num_rows="dynamic", key="editor", height=420)
    edit = edit.dropna(subset=cfg.kolom + [cfg.target]).reset_index(drop=True)
    if edit.empty:
        st.error("Data latih kosong.", icon=":material/error:")
        st.stop()
    c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1])
    c1.metric("Jumlah data latih", len(edit))
    c2.metric("Jumlah data uji", len(uji))
    c3.metric(
        "Komposisi kelas latih",
        " / ".join(str(int((edit[cfg.target] == c).sum())) for c in cfg.kelas),
        help=" / ".join(cfg.kelas),
    )
    with c4:
        st.write("")
        if st.button("Kembalikan ke awal", icon=":material/restart_alt:", use_container_width=True):
            st.session_state.latih = latih0
            st.session_state.pop("editor", None)
            st.rerun()
    if edit[cfg.target].nunique() < 2:
        st.error("Data latih harus memuat kedua kelas.", icon=":material/error:")
        st.stop()

model = Model(edit, alpha, cfg)

# ---------- 2. model
with tabs[2]:
    st.subheader(":material/model_training: 2. Model yang dipelajari dari data latih")
    with st.container(border=True):
        st.markdown("#### :material/pie_chart: Probabilitas prior (Persamaan 1)")
        col_rumus, col_tabel = st.columns([1, 1.6])
        with col_rumus:
            st.caption("Mengukur seberapa sering masing-masing kelas muncul pada data latih.")
            st.latex(r"P(C_k)=\frac{N(C_k)}{N}")
        with col_tabel:
            st.dataframe(
                pd.DataFrame({
                    "Kelas": cfg.kelas,
                    "N(Ck)": [model.n_kelas[c] for c in cfg.kelas],
                    "N": model.N,
                    "Perhitungan": [f"{model.n_kelas[c]}/{model.N}" for c in cfg.kelas],
                    "P(Ck)": [fmt(model.prior[c]) for c in cfg.kelas],
                }),
                hide_index=True,
                use_container_width=True,
            )

    with st.container(border=True):
        st.markdown(f"#### :material/functions: Likelihood dengan Laplace Smoothing, α = {alpha} (Persamaan 2)")
        st.latex(r"P(X_j\mid C_k)=\frac{N(X_j,C_k)+\alpha}{N(C_k)+\alpha\cdot V_j}")
        st.caption(
            "N(Xj,Ck) = jumlah data kategori itu pada kelas Ck, N(Ck) = jumlah data kelas Ck, "
            "Vj = jumlah kategori pada kriteria tersebut. Kolom 'Hitung' menunjukkan angka yang dimasukkan ke rumus."
        )
        tl = model.tabel_likelihood()
        lk = [c for c in tl.columns if c.startswith("Likelihood")]
        if (tl[lk] == 0).any().any():
            st.warning(
                "Ada kategori dengan likelihood nol (zero frequency). Skor kelas itu menjadi 0 pada semua balita "
                "yang memiliki kategori tersebut. Pilih α = 1 di sidebar untuk mengatasinya.",
                icon=":material/warning:",
            )
        tab_kelas = st.tabs([f"Kelas {c}" for c in cfg.kelas])
        for tk, c in zip(tab_kelas, cfg.kelas):
            with tk:
                sub = tl[["Kriteria", "Kategori", "Vj", f"Frek. {c}", f"Hitung {c}", f"Likelihood {c}"]].rename(
                    columns={f"Frek. {c}": "N(Xj,Ck)", f"Hitung {c}": "Hitung", f"Likelihood {c}": "P(Xj|Ck)"}
                )
                st.dataframe(sub.style.format({"P(Xj|Ck)": lambda v: fmt(v)}), hide_index=True, width="stretch")

# ---------- 3. balita baru
with tabs[3]:
    st.subheader(":material/child_care: 3. Klasifikasi balita baru")
    st.caption("Pilih kategori balita, hasil muncul di bawah. Rincian angkanya ada di tab 4.")
    with st.container(border=True):
        st.markdown("**Parameter kriteria balita**")
        cl = st.columns(len(cfg.kolom))
        x = {}
        for c, k in zip(cl, cfg.kolom):
            x[k] = c.selectbox(cfg.kriteria[k][0], cfg.kriteria[k][1], key="in_" + k)
    skor, post = model.posterior(x)
    if pd.isna(post[pos]):
        st.error("Semua skor kelas bernilai nol. Pilih α = 1 di sidebar.", icon=":material/error:")
    else:
        with st.container(border=True):
            st.markdown("**Hasil klasifikasi**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Status gizi (prediksi)", model.prediksi(x))
            m2.metric(f"P({pos}|X)", fmt(post[pos]))
            m3.metric(f"P({neg}|X)", fmt(post[neg]))

# ---------- 4. perhitungan
with tabs[4]:
    st.subheader(":material/calculate: 4. Rincian perhitungan posterior")
    with st.container(border=True):
        st.markdown("#### :material/person_search: Pilih sumber data balita")
        sumber = st.radio("Balita yang dihitung", ["Balita baru (dari tab 3)", "Balita pada data uji"], horizontal=True)
        xs = x
        if sumber.startswith("Balita pada"):
            kd = st.selectbox("Pilih kode balita", uji[cfg.kode])
            r = uji[uji[cfg.kode] == kd].iloc[0]
            xs = {k: r[k] for k in cfg.kolom}
    with st.container(border=True):
        st.markdown("#### :material/functions: Rumus dan substitusi angka")
        st.latex(r"P(C_k\mid X)=\frac{P(C_k)\prod_{j} P(X_j\mid C_k)}{\sum_i P(C_i)\prod_{j} P(X_j\mid C_i)}")
        st.caption("Setiap sel pada tabel memuat bentuk substitusi rumus beserta hasil akhirnya.")
        st.dataframe(model.rincian(xs).set_index("Faktor"), width="stretch")
    skor, post = model.posterior(xs)
    if pd.isna(post[pos]):
        st.error("Semua skor bernilai nol, sehingga posterior tidak dapat dihitung. Pilih α = 1.", icon=":material/error:")
    else:
        st.success(
            f"Kelas terpilih = kelas dengan posterior tertinggi: **{model.prediksi(xs)}** "
            f"({pos}: {fmt(post[pos])}, {neg}: {fmt(post[neg])})",
            icon=":material/check_circle:",
        )

# ---------- 5. peringkat
try:
    hasil, cm = evaluasi(model, uji)
except ValueError as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
with tabs[5]:
    st.subheader(f":material/leaderboard: 5. Peringkat prioritas intervensi ({len(uji)} data uji)")
    st.caption(
        f"Balita diurutkan dari P({pos}|X) tertinggi. Peringkat 1 paling perlu ditangani lebih dulu. "
        "Kolom 'Sesuai' menunjukkan apakah prediksi sama dengan status aktual."
    )
    tampil = hasil.copy()
    tampil.insert(len(tampil.columns), "Sesuai", ["Ya" if a == b else "Tidak" for a, b in zip(hasil["Status Aktual"], hasil["Prediksi"])])
    awal = [c for c in ["Peringkat", "Kode", f"P({pos}|X)", f"P({neg}|X)", "Prediksi", "Status Aktual", "Sesuai"] if c in tampil.columns]
    tampil = tampil[awal + [c for c in tampil.columns if c not in awal]]
    st.dataframe(
        tampil.style.format({f"P({pos}|X)": lambda v: fmt(v), f"P({neg}|X)": lambda v: fmt(v)}),
        hide_index=True,
        width="stretch",
    )
    with st.container(border=True):
        st.markdown(f"#### :material/bar_chart: Grafik P({pos}|X) per balita")
        st.bar_chart(hasil.set_index("Kode")[f"P({pos}|X)"], height=320, color="#8C6239")

# ---------- 6. evaluasi
with tabs[6]:
    st.subheader(":material/fact_check: 6. Evaluasi model pada data uji")
    TP, FN, FP, TN = cm["TP"], cm["FN"], cm["FP"], cm["TN"]
    n = TP + FN + FP + TN
    st.caption(
        f"Kelas positif = {pos}. TP = {pos} diprediksi benar, TN = {neg} diprediksi benar, "
        f"FP = {neg} salah diprediksi {pos}, FN = {pos} salah diprediksi {neg}."
    )
    a, b, c, e = st.columns(4)
    a.metric("Akurasi", pct(cm["akurasi"]))
    b.metric("Recall", pct(cm["recall"]))
    c.metric("Precision", pct(cm["precision"]))
    e.metric("Specificity", pct(cm["specificity"]))

    col_cm, col_eq = st.columns([1, 1.35])
    with col_cm:
        with st.container(border=True):
            st.markdown("#### :material/grid_on: Confusion matrix")
            st.dataframe(
                pd.DataFrame(
                    {f"Prediksi {pos}": [TP, FP], f"Prediksi {neg}": [FN, TN]},
                    index=[f"Aktual {pos}", f"Aktual {neg}"],
                ),
                use_container_width=True,
            )
    with col_eq:
        with st.container(border=True):
            st.markdown("#### :material/functions: Rincian metrik (Persamaan 4)")
            st.latex(rf"\text{{Akurasi}}=\frac{{TP+TN}}{{TP+TN+FP+FN}}=\frac{{{TP}+{TN}}}{{{n}}}={tex(cm['akurasi']*100,2)}\%")
            st.latex(rf"\text{{Recall}}=\frac{{TP}}{{TP+FN}}=\frac{{{TP}}}{{{TP}+{FN}}}={tex(cm['recall']*100,2)}\%")
            st.latex(rf"\text{{Precision}}=\frac{{TP}}{{TP+FP}}=\frac{{{TP}}}{{{TP}+{FP}}}={tex(cm['precision']*100,2)}\%")
            st.latex(rf"\text{{Specificity}}=\frac{{TN}}{{TN+FP}}=\frac{{{TN}}}{{{TN}+{FP}}}={tex(cm['specificity']*100,2)}\%")

    if cfg.paper and mode == "paper":
        st.info(
            "Pembanding: Hardiani dkk. (2021) melaporkan akurasi 87% dengan data uji yang masih berada di dalam data latih.",
            icon=":material/info:",
        )