# =====================================================================
# app.py - Aplikasi web prediksi bertema New York (Streamlit)
# Jalankan dengan:  streamlit run app.py
# =====================================================================
import base64
import html
import io
import json
import random
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw



def buat_ikon():
    """Ikon aplikasi: gedung malam dan taksi kuning, digambar langsung dari kode."""
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, 255, 255), 56, fill="#17234a", outline="#ffcc33", width=8)
    d.ellipse((180, 28, 220, 68), fill="#fff4c2")
    for x0, atas, x1 in [(34, 86, 84), (96, 40, 156), (168, 100, 222)]:  # gedung
        d.rectangle((x0, atas, x1, 180), fill="#050914")
        for wx in range(x0 + 10, x1 - 10, 18):
            for wy in range(atas + 12, 140, 22):
                d.rectangle((wx, wy, wx + 8, wy + 10), fill="#ffcc33")
    d.rounded_rectangle((90, 142, 166, 180), 14, fill="#ffcc33")  # atap taksi
    d.rectangle((102, 152, 124, 170), fill="#17234a")
    d.rectangle((132, 152, 154, 170), fill="#17234a")
    d.rounded_rectangle((54, 170, 202, 212), 14, fill="#ffcc33")  # badan taksi
    for x in (70, 158):
        d.ellipse((x, 196, x + 30, 226), fill="#050914", outline="#ffffff", width=5)
    return img


IKON = buat_ikon()
_buffer = io.BytesIO()
IKON.save(_buffer, format="PNG")
IKON_B64 = base64.b64encode(_buffer.getvalue()).decode()

st.set_page_config(page_title="NYC Airbnb Predictor", page_icon=IKON, layout="centered")

FOLDER = Path(__file__).parent


@st.cache_resource
def muat_berkas():
    model = joblib.load(FOLDER / "model_regresi.joblib")
    with open(FOLDER / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


# ------------------------- Latar belakang ----------------------------
def buat_skyline():
    """Menggambar siluet gedung dengan jendela menyala dalam bentuk SVG."""
    acak = random.Random(14)  # seed tetap agar gambarnya tidak berubah-ubah
    bagian = []
    x = 0
    while x < 1200:
        lebar = acak.randint(50, 100)
        tinggi = acak.randint(80, 270)
        atas = 300 - tinggi
        bagian.append(f'<rect x="{x}" y="{atas}" width="{lebar}" height="{tinggi}" fill="#050914"/>')
        if tinggi > 200:  # antena pada gedung tinggi
            bagian.append(f'<rect x="{x + lebar // 2}" y="{atas - 28}" width="3" height="28" fill="#050914"/>')
        for wx in range(x + 8, x + lebar - 10, 14):
            for wy in range(atas + 10, 290, 18):
                if acak.random() < 0.3:
                    bagian.append(f'<rect x="{wx}" y="{wy}" width="6" height="8" fill="#ffcc33" opacity="0.75"/>')
        x += lebar + 4
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 300" '
        'preserveAspectRatio="xMidYMax slice">' + "".join(bagian) + "</svg>"
    )
    return base64.b64encode(svg.encode()).decode()


def pasang_gaya():
    css = """
    <style>
    .stApp {
        background-color: #0b1226;
        background-image:
            url("data:image/svg+xml;base64,__SKYLINE__"),
            radial-gradient(circle at 85% 12%, #fff4c2 0 26px, rgba(255,244,194,.18) 27px 55px, transparent 56px),
            radial-gradient(rgba(255,255,255,.55) 1px, transparent 1.5px),
            linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px),
            linear-gradient(180deg, #070b1a 0%, #17234a 60%, #4a2f5e 100%);
        background-size: 100% 300px, 100% 100%, 90px 90px, 40px 40px, 40px 40px, 100% 100%;
        background-position: bottom, top, 0 0, 0 0, 0 0, top;
        background-repeat: no-repeat, no-repeat, repeat, repeat, repeat, no-repeat;
        background-attachment: fixed;
    }
    [data-testid="stForm"] label p, [data-testid="stForm"] h3,
    [data-testid="stExpander"] summary p, [data-testid="stCaptionContainer"] p { color: #e8ecff; }
    [data-testid="stAlert"] { background: #fff4c2; border-radius: 12px; }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stCaptionContainer"] { background: #0d142a; padding: .6rem .8rem; border-radius: 10px; opacity: 1; }
    .block-container { padding-bottom: 320px; }

    .hero { text-align: center; padding: 1.5rem 1rem; }
    .hero h1 { color: #ffcc33; text-shadow: 0 0 18px rgba(255,204,51,.55); }
    .hero p { color: #e8ecff; }
    .taksi {
        height: 14px; border-radius: 4px; margin-bottom: 1rem;
        background: repeating-linear-gradient(90deg, #ffcc33 0 14px, #111 14px 28px);
        animation: jalan 1.5s linear infinite;
    }
    @keyframes jalan { to { background-position: 28px 0; } }

    [data-testid="stForm"], [data-testid="stExpander"] {
        background: rgba(13,20,42,.9);
        border: 1px solid rgba(255,204,51,.4);
        border-radius: 16px;
    }
    [data-testid="stFormSubmitButton"] button {
        width: 100%; background: #ffcc33 !important; border: none;
        transition: transform .2s, box-shadow .2s;
    }
    [data-testid="stFormSubmitButton"] button p { color: #111; font-weight: 700; }
    [data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-3px); box-shadow: 0 8px 22px rgba(255,204,51,.45);
    }
    .hasil {
        text-align: center; padding: 1.4rem; border-radius: 16px; margin: 1rem 0;
        background: #0d5c3a; border: 3px solid #fff; color: #fff;
        animation: muncul .6s ease-out;
    }
    .hasil b { display: block; font-size: 2.2rem; }
    @keyframes muncul { from { opacity: 0; transform: translateY(20px); } }

    .hero img { width: 96px; filter: drop-shadow(0 0 14px rgba(255,204,51,.5)); }

    [data-testid="stSidebar"] {
        background: repeating-linear-gradient(0deg, transparent 0 23px, rgba(255,255,255,.06) 23px 24px),
                    repeating-linear-gradient(90deg, transparent 0 47px, rgba(255,255,255,.06) 47px 48px),
                    #111827;
        border-right: 6px solid #ffcc33;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] button { color: #e8ecff; }
    [data-testid="stSidebar"] a { color: #ffcc33; }
    .papan {
        background: #000; border-top: 3px solid #fff; padding: .8rem; margin-bottom: 1rem;
        display: flex; align-items: center; gap: .7rem; color: #fff; font-weight: 700;
    }
    .papan img { width: 52px; }
    .stasiun {
        display: flex; align-items: center; gap: .8rem; padding: .7rem;
        margin-bottom: .6rem; background: #000; border-radius: 12px;
        transition: transform .2s;
    }
    .stasiun:hover { transform: translateX(6px); }
    .stasiun i {
        flex: 0 0 40px; height: 40px; border-radius: 50%; display: grid; place-items: center;
        font-style: normal; font-weight: 800; color: #fff;
    }
    .stasiun small { display: block; color: #aab3d1; }
    .stasiun b { color: #fff; font-size: 1.2rem; }

    [data-testid="stExpander"] summary { background: #0d142a !important; border-radius: 14px; }
    [data-testid="stExpander"] summary p, [data-testid="stExpander"] summary svg { color: #ffcc33 !important; }

    .tabel-nyc { width: 100%; border-collapse: collapse; margin-bottom: 1rem; color: #e8ecff; }
    .tabel-nyc th, .tabel-nyc td { padding: .6rem .9rem; border: none !important; text-align: left; }
    .tabel-nyc thead th { background: #ffcc33; color: #111; }
    .tabel-nyc tbody tr { background: #111a35; }
    .tabel-nyc tbody tr:nth-child(even) { background: #1b2750; }
    .tabel-nyc tbody th { font-weight: 500; }
    .tabel-nyc td { text-align: right !important; color: #ffcc33; font-weight: 700; }
    .tabel-nyc tbody tr:hover { background: #3a2f63; }

    [data-testid="stDownloadButton"] button {
        width: 100%; background: #0d142a !important; border: 2px solid #ffcc33;
    }
    [data-testid="stDownloadButton"] button p { color: #ffcc33; font-weight: 700; }
    [data-testid="stDownloadButton"] button:hover { background: #3a2f63 !important; }
    </style>
    """
    st.markdown(css.replace("__SKYLINE__", buat_skyline()), unsafe_allow_html=True)


model, meta = muat_berkas()
pasang_gaya()
satuan = meta["satuan_target"]


def label(nama):
    """Nama kolom yang ramah dibaca; jatuh ke nama aslinya bila tak ada."""
    return meta.get("label_kolom", {}).get(nama, nama)


st.markdown(
    f"""
    <div class="hero">
        <img src="data:image/png;base64,{IKON_B64}" alt="ikon">
        <h1>{meta['judul_aplikasi']}</h1>
        <p>Perkirakan <b>{meta['label_target']}</b> ({satuan}) di kota yang tak pernah tidur.</p>
    </div>
    <div class="taksi"></div>
    """,
    unsafe_allow_html=True,
)

# ------------------------- Formulir masukan --------------------------
with st.form("formulir_prediksi"):
    st.subheader("🚕 Masukkan data")
    masukan = {}
    kolom = st.columns(2)
    urutan = meta["kolom_numerik"] + meta["kolom_kategorik"]

    for i, nama in enumerate(urutan):
        with kolom[i % 2]:
            if nama in meta["kolom_kategorik"]:
                masukan[nama] = st.selectbox(label(nama), meta["kategori_opsi"][nama])
                continue
            batas = meta["rentang_numerik"][nama]
            if batas.get("bulat"):
                masukan[nama] = st.number_input(
                    label(nama),
                    min_value=int(batas["min"]),
                    max_value=int(batas["max"]),
                    value=int(batas["median"]),
                    step=1,
                )
            else:
                masukan[nama] = st.number_input(
                    label(nama),
                    min_value=float(batas["min"]),
                    max_value=float(batas["max"]),
                    value=float(batas["median"]),
                    step=0.1,
                    format="%.2f",
                )

    tombol = st.form_submit_button("🏙️ Hitung prediksi")

# ------------------------- Proses prediksi ---------------------------
if tombol:
    baris = pd.DataFrame([masukan])[urutan]
    hasil = float(model.predict(baris)[0])
    mae = meta["metrik_uji"]["mae"]

    if hasil < 0:
        st.warning(
            f"Model menghasilkan nilai negatif ({hasil:,.2f} {satuan}). "
            "Regresi Linear tidak memiliki batas bawah, sehingga kombinasi masukan "
            "yang ekstrem dapat keluar dari rentang yang masuk akal. Perlakukan "
            "hasil ini sebagai 'mendekati nilai terendah', bukan angka yang sahih."
        )
    else:
        st.markdown(
            f'<div class="hasil">Perkiraan {meta["label_target"]}'
            f"<b>{hasil:,.2f} {satuan}</b></div>",
            unsafe_allow_html=True,
        )
        st.balloons()

    st.caption(
        f"Rata-rata kesalahan model pada data uji adalah ±{mae:,.2f} {satuan} (MAE). "
        "Angka di atas adalah perkiraan, bukan kepastian, dan bukan nasihat keuangan."
    )

    # ------------------------- Ekspor hasil --------------------------
    ekspor = baris.assign(**{f"prediksi_{satuan}": round(hasil, 2)})
    kiri, kanan = st.columns(2)
    kiri.download_button(
        "⬇️ Unduh CSV (Excel)",
        # pemisah ';' dan desimal ',' untuk Excel berformat Indonesia
        data=ekspor.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
        file_name="prediksi_airbnb_nyc.csv",
        mime="text/csv",
        on_click="ignore",  # hasil prediksi tidak hilang setelah mengunduh
    )
    kanan.download_button(
        "⬇️ Unduh JSON",
        data=ekspor.to_json(orient="records", indent=2),
        file_name="prediksi_airbnb_nyc.json",
        mime="application/json",
        on_click="ignore",
    )

    with st.expander("Lihat data yang dikirim ke model"):
        isi = "".join(
            f"<tr><th>{html.escape(str(label(nama)))}</th>"
            f"<td>{html.escape(str(masukan[nama]))}</td></tr>"
            for nama in urutan
        )
        st.markdown(
            '<table class="tabel-nyc"><thead><tr><th>🚕 Fitur</th><th>Nilai</th></tr></thead>'
            f"<tbody>{isi}</tbody></table>",
            unsafe_allow_html=True,
        )

# ------------------------- Informasi model ---------------------------
def stasiun(huruf, warna, judul, nilai):
    st.markdown(
        f'<div class="stasiun"><i style="background:{warna}">{huruf}</i>'
        f"<div><small>{judul}</small><b>{nilai}</b></div></div>",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown(
        f'<div class="papan"><img src="data:image/png;base64,{IKON_B64}" alt="ikon">'
        "<span>Tentang model</span></div>",
        unsafe_allow_html=True,
    )
    metrik = meta["metrik_uji"]
    stasiun("R", "#0039a6", "R² pada data uji", f"{metrik['r2']:.4f}")
    stasiun("M", "#ee352e", "MAE", f"{metrik['mae']:,.2f} {satuan}")
    stasiun("E", "#00933c", "RMSE", f"{metrik['rmse']:,.2f} {satuan}")
    st.markdown(f"🗓️ Dilatih pada: {meta['tanggal_latih']}")
    st.markdown(f"⚙️ scikit-learn {meta['versi_sklearn']}")
    st.markdown(f"🔗 [Sumber dataset]({meta['sumber_dataset']})")
