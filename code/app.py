import hashlib

import numpy as np
import pandas as pd
import streamlit as st
from core.engine import DATA_ROOT, GALLERY, LABELS, RESULTS_ROOT, TEST, TYPES, analyze, load, read_json, sample

from core.desk import (
    barlist,
    choose,
    footer,
    gallery,
    inspect,
    mount,
    number,
    options,
    pct,
    photo_art,
    section,
    studycard,
)

st.set_page_config(page_title="TomatLab · Buku lapangan", page_icon="🍅", layout="wide")
page = mount(False)
stats = read_json(RESULTS_ROOT / "metrics/results.json")
refs = [(f"{r['image_id']:04d}", LABELS[r["label"]]) for r in TEST]
explain = {
    "M1": "Bobot dasar MobileNetV2 tetap. GAP merata-ratakan setiap peta fitur.",
    "M2": "Blok akhir MobileNetV2 dilatih ulang. GAP merata-ratakan setiap peta fitur.",
    "M3": "Blok akhir dilatih ulang. GeM mempelajari bobot relatif aktivasi yang kuat.",
}


@st.cache_resource(show_spinner=False, max_entries=1)
def bundle(key):
    return load(key)


@st.cache_data(show_spinner=False)
def test_results(key):
    with np.load(DATA_ROOT / f"assets/{key}_test.npz", allow_pickle=False) as data:
        return data["probs"], data["rank"], data["scores"]


def predict(key, entry):
    idx, ref, raw, rgb, via = entry
    if idx is not None:
        probs, ranks, scores = test_results(key)
        return probs[idx], [dict(GALLERY[i], cosine=float(v)) for i, v in zip(ranks[idx], scores[idx])]
    fp = hashlib.sha256(raw).hexdigest()
    if st.session_state.get("last_digest") != fp:
        st.session_state.last_digest = fp
        st.session_state.outputs = {}
    if key not in st.session_state.outputs:
        with st.spinner(f"Membaca foto dengan {key}…"):
            st.session_state.outputs[key] = analyze(bundle(key), raw, rgb, via)
    return st.session_state.outputs[key]


def plates(hits):
    return [(sample(r["image_id"]), LABELS[r["label"]], f"Kosinus {number(r['cosine'])}") for r in hits]


def specimen():
    return choose(refs, lambda i: sample(TEST[i]["image_id"]))


def outcome(prob, ref):
    best = LABELS[int(np.argmax(prob))]
    if ref is None:
        note = "Foto unggahan belum memiliki label pembanding."
    elif ref == best:
        note = "Sesuai dengan label foto uji."
    else:
        note = f'<span class="diff">Label foto uji berbeda · {ref}</span>'
    val = prob.max()
    st.html(
        f'<div class="outcome"><div><div class="mono">Prediksi kelas</div><h2>{best}</h2><div class="status">{note}</div></div><div class="score" style="--amount:{100 * val:.3f}%">{pct(val)}</div></div>'
    )


def main(compare):
    with st.container(key="work"):
        left, right = st.columns([1, 1.35], gap="medium")
        with left:
            entry = specimen()
        with right:
            with st.container(key="output"):
                if not entry:
                    section("Siapkan foto daun")
                    st.write(
                        "Gunakan satu daun yang terlihat utuh, dengan cahaya merata. Pilih Foto uji untuk mencoba koleksi contoh."
                    )
                    return
                idx, ref, raw, rgb, via = entry
                if compare:
                    section("Satu foto, tiga prediksi", "Skenario S1")
                    runs = {k: predict(k, entry) for k in TYPES}
                    for k, (prob, hits) in runs.items():
                        st.html(f'<div class="mini"><b>{k}</b> &nbsp; {TYPES[k]}</div>')
                        outcome(prob, ref)
                    st.caption(
                        "Persentase menunjukkan skor softmax untuk foto ini. Akurasi keseluruhan tersedia di halaman Penelitian."
                    )
                else:
                    st.html('<div class="slip"><b>Model pengenal</b><span>02 / ANALISIS</span></div>')
                    key = options(
                        "model",
                        "Model",
                        list(TYPES),
                        "M2",
                        lambda k: {"M1": "M1 · Beku", "M2": "M2 · GAP", "M3": "M3 · GeM"}[k],
                        True,
                    )
                    st.html(f'<p class="modelmemo">{explain[key]}</p>')
                    prob, hits = predict(key, entry)
                    outcome(prob, ref)
                    top = np.argsort(-prob)
                    barlist([(LABELS[i], prob[i]) for i in top[:3]])
                    with st.expander("Lihat skor 10 kelas"):
                        st.caption(
                            "Skor softmax menunjukkan pembagian probabilitas antar kelas pada satu foto."
                        )
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "Kelas": [LABELS[i] for i in top],
                                    "Softmax": [pct(prob[i]) for i in top],
                                }
                            ),
                            hide_index=True,
                            width="stretch",
                        )
    if compare:
        for key, (prob, hits) in runs.items():
            n = sum(LABELS[r["label"]] == ref for r in hits)
            section(f"{key} · {TYPES[key]}", f"{n} dari 5 sekelas" if ref else "Lima terdekat")
            gallery(plates(hits))
        st.caption(
            "Semua model mencari di galeri yang sama. Hasil diurutkan dari kemiripan kosinus tertinggi tanpa disaring berdasarkan kelas."
        )
        return
    section("Lima daun terdekat", f"{key}   /   700 foto galeri")
    items = plates(hits)
    gallery(items)
    msg = "Semakin dekat ke 1, semakin mirip fitur kedua foto. Nama di bawah foto adalah label galeri."
    if ref is not None:
        n = sum(LABELS[r["label"]] == ref for r in hits)
        msg = f"{n} dari 5 foto sekelas dengan foto uji (Precision@5 {n * 20}%). " + msg
    st.caption(msg)
    inspect(rgb, items)
    with st.expander("Rincian dan unduhan peringkat"):
        table = pd.DataFrame(
            [
                {
                    "Peringkat": i,
                    "ID": f"{r['image_id']:04d}",
                    "Kelas": LABELS[r["label"]],
                    "Kosinus": round(r["cosine"], 6),
                }
                for i, r in enumerate(hits, 1)
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button(
            "Unduh peringkat", table.to_csv(index=False).encode(), f"top5_{key}.csv", "text/csv"
        )


def research():
    with st.container(key="reading"):
        studycard()
        st.html(
            '<div class="statline"><div><b>700</b><span>latih dan galeri</span></div><div><b>150</b><span>validasi</span></div><div><b>150</b><span>uji</span></div></div>'
        )
        section("Dua tugas, dua cara menilai")
        st.write(
            "Prediksi yang benar memberi tahu kita apakah model mengenali kelas daun. Lima foto terdekat memperlihatkan apakah model menempatkan daun sekelas di urutan awal. Pada eksperimen ini, M1 unggul untuk klasifikasi dan M2 untuk pencarian."
        )
        which = options(
            "version", "Hasil eksperimen", ["Model website", "Artikel awal"], "Model website", pills=True
        )
        if which == "Artikel awal":
            st.caption(
                "Eksperimen pilot dalam artikel. Dari tiga skenario, S1 dipilih lewat skor gabungan macro F1 dan macro mAP@5 pada data validasi."
            )
            rows = [
                ("M1", "78,00%", "77,84%", "50,22%"),
                ("M2", "74,67%", "74,71%", "55,83%"),
                ("M3", "68,00%", "68,36%", "55,23%"),
            ]
        else:
            st.caption(
                "Hasil uji setelah pelatihan ulang skenario S1. Data dan pembagiannya sama dengan artikel. Bobot yang dihasilkan dapat berbeda."
            )
            rows = [
                (
                    k,
                    pct(v["test"]["accuracy"]),
                    pct(v["test"]["macro_f1"]),
                    pct(v["test"]["macro_map_at_5"]),
                )
                for k, v in stats.items()
            ]
        st.dataframe(
            pd.DataFrame(rows, columns=["Model", "Akurasi", "Macro F1", "Macro mAP@5"]),
            hide_index=True,
            width="stretch",
        )
        st.html(
            '<div class="note">Macro F1 menyeimbangkan presisi dan recall per kelas. Macro mAP@5 menilai urutan lima hasil teratas, lalu memberi bobot yang sama kepada setiap kelas.</div>'
        )
        with st.expander("Periksa hasil per kelas dari model website"):
            key = st.selectbox(
                "Varian model", list(TYPES), index=1, format_func=lambda k: k + " · " + TYPES[k]
            )
            preds = pd.read_csv(RESULTS_ROOT / f"metrics/{key}_predictions.csv")
            detail = []
            for name in LABELS:
                true = preds.class_name == name
                count = int(true.sum())
                match = int((true & (preds.prediction == name)).sum())
                detail.append([name, count, match, count - match, pct(match / count)])
            st.dataframe(
                pd.DataFrame(detail, columns=["Kelas", "Jumlah uji", "Benar", "Salah", "Recall"]),
                hide_index=True,
                width="stretch",
            )
            st.download_button(
                "Unduh prediksi 150 foto uji",
                preds.to_csv(index=False).encode(),
                f"{key}_predictions.csv",
                "text/csv",
            )
        with st.expander("Bagaimana model bekerja?"):
            st.write(
                "MobileNetV2 menerima foto RGB 224 × 224 piksel dengan nilai −1 sampai 1. S1 memakai praproses dasar tanpa augmentasi atau CLAHE. M1 mempertahankan bobot dasar ImageNet. M2 dan M3 menyesuaikan blok akhir melalui fine-tuning."
            )
            st.write(
                "M1 dan M2 memakai global average pooling (GAP). M3 memakai generalized mean pooling (GeM) dengan pangkat yang dipelajari. Vektor 1.280 fitur dinormalisasi dengan norma L2 lalu dibandingkan memakai kemiripan kosinus."
            )
            st.write(
                "M2 menjadi pilihan awal mengikuti demo notebook. Kueri uji tidak termasuk dalam galeri. Foto contoh menggunakan hasil inferensi tersimpan. Foto unggahan diproses langsung."
            )


titles = [
    (
        "Kenali daun",
        "tomat",
        "Amati foto daun, periksa prediksi model, lalu telusuri lima foto yang paling mirip.",
    ),
    (
        "Bandingkan",
        "model",
        "Uji M1, M2, dan M3 pada satu foto. Perhatikan perubahan kelas dan urutan hasil pencarian.",
    ),
    ("Catatan", "penelitian", "Apa yang berubah saat blok akhir MobileNetV2 ikut dilatih?"),
]
a, b, c = titles[page]
st.html(
    f'<div class="folio"><div class="copy"><div class="mono">Buku lapangan &nbsp; / &nbsp; MobileNetV2</div><h1>{a} <em>{b}.</em></h1><p>{c}</p></div><div class="plate"><img src="{photo_art("tomat.webp")}" alt=""><span>Solanum lycopersicum</span></div></div>'
)
if page == 2:
    research()
else:
    main(page == 1)
footer()
