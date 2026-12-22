"""Komponen antarmuka bersama. Berkas font dibaca lokal agar tidak bergantung CDN."""

import base64
import html
import io
import secrets
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

CODE_ROOT = Path(__file__).resolve().parent.parent
state = st.session_state


def pct(v, places=2):
    return f"{100 * float(v):.{places}f}%".replace(".", ",")


def number(v):
    return f"{float(v):.4f}".replace(".", ",")


def uri(raw, typ="image/jpeg"):
    return "data:" + typ + ";base64," + base64.b64encode(raw).decode("ascii")


@st.cache_data(show_spinner=False)
def sheet(theme):
    css = (CODE_ROOT / "base.css").read_text(encoding="utf8") + (CODE_ROOT / "style.css").read_text(
        encoding="utf8"
    )
    for f in (CODE_ROOT / "fonts").glob("*.woff2"):
        css = css.replace("@" + f.stem + "@", uri(f.read_bytes(), "font/woff2"))
    return css


def mount(citra):
    theme = "citra" if citra else "ml"
    st.html("<style>" + sheet(theme) + "</style>")
    title = "Jejak Daun" if citra else "TomatLab"
    nav = ["Pencarian" if citra else "Analisis", "Bandingkan", "Penelitian"]

    def keep_page():
        if state.get("page") in nav:
            state["last_page"] = state["page"]
        else:
            state["page"] = state.get("last_page", nav[0])

    with st.container(key="mast"):
        brand, menu = st.columns([1, 1.4], vertical_alignment="center", gap="small")
        with brand:
            st.html(f'<div class="brand"><span class="mark" aria-hidden="true"></span>{title}</div>')
        with menu:
            selected = (
                st.pills(
                    "Navigasi",
                    nav,
                    default=nav[0],
                    key="page",
                    on_change=keep_page,
                    label_visibility="collapsed",
                )
                or nav[0]
            )
    return nav.index(selected)


def photo_art(filename):
    return uri((CODE_ROOT / filename).read_bytes(), "image/webp")


def options(key, label, values, default, show=lambda i: i, pills=False):
    # Simpan pilihan di luar kunci widget agar tetap ada setelah pindah halaman.
    if state.get(key) not in values:
        state[key] = default

    def save():
        if state.get("_" + key) in values:
            state[key] = state["_" + key]
        else:
            state["_" + key] = state[key]

    kws = dict(key="_" + key, format_func=show, label_visibility="collapsed", on_change=save)
    if pills:
        v = st.segmented_control(label, values, default=state[key], width="stretch", **kws)
    else:
        v = st.selectbox(label, values, index=values.index(state[key]), **kws)
    return v if v in values else default


def choose(refs, get_photo, citra=False):
    # refs berisi pasangan (id, nama kelas) dalam urutan data uji.
    def shuffle():
        cur = state.get("example", 0)
        state.example = (cur + 1 + secrets.randbelow(len(refs) - 1)) % len(refs)
        state._example = state.example

    with st.container(key="specimen", gap="small"):
        st.html(
            '<div class="slip"><b>Foto acuan</b><span>RGB &nbsp;·&nbsp; 128²</span></div>'
            if citra
            else '<div class="slip"><b>Foto daun</b><span>01 / INPUT</span></div>'
        )
        mode = options("source", "Sumber foto", ["Foto uji", "Unggah foto"], "Foto uji", pills=True)
        if mode == "Foto uji":
            a, b = st.columns([5, 1], gap="small", vertical_alignment="center")
            with a:
                idx = options(
                    "example",
                    "Pilih foto dari data uji",
                    list(range(len(refs))),
                    0,
                    lambda i: f"#{refs[i][0]}  ·  {refs[i][1]}",
                )
            with b:
                st.button(
                    "",
                    icon=":material/shuffle:",
                    key="random",
                    help="Acak foto uji",
                    on_click=shuffle,
                    width="stretch",
                )
            raw = get_photo(idx)
            ref = refs[idx][1]
            note = f"Foto {refs[idx][0]}"
        else:
            idx = ref = None

            def save_upload():
                f = state.get("uploaded")
                if f is None:
                    state.pop("saved", None)
                else:
                    state.saved = (f.name, f.getvalue())

            new = st.file_uploader(
                "Unggah JPG, PNG, atau WebP",
                type=["jpg", "jpeg", "png", "webp"],
                key="uploaded",
                on_change=save_upload,
                label_visibility="collapsed",
            )
            if new is not None:
                state.saved = (new.name, new.getvalue())
            if not state.get("saved"):
                st.html(
                    '<div class="empty">Pilih satu foto daun.<br><small>JPG, PNG, atau WebP · Maks. 12 MB</small></div>'
                )
                return None
            name, raw = state.saved
            note = html.escape(name[:45])
            if new is None:
                if st.button("Hapus foto tersimpan", key="clear"):
                    state.pop("saved", None)
                    st.rerun()
        try:
            if len(raw) > 12 * 1024 * 1024:
                raise ValueError()
            with Image.open(io.BytesIO(raw)) as im:
                if (
                    im.format not in ("JPEG", "PNG", "WEBP")
                    or im.width * im.height > 18000000
                    or getattr(im, "is_animated", False)
                ):
                    raise ValueError()
                via = im.format == "WEBP" or im.getexif().get(274, 1) != 1
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        except (ValueError, Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError):
            st.error("Foto tidak dapat dibaca. Pilih gambar diam hingga 12 MB dan 18 megapiksel.")
            state.pop("saved", None)
            return None
        display = rgb.copy()
        display.thumbnail((860, 690))
        buf = io.BytesIO()
        display.save(buf, format="JPEG", quality=94)
        foot = ref or "Foto unggahan"
        st.html(
            f'<div class="mount"><img alt="Foto daun yang dianalisis" src="{uri(buf.getvalue())}"></div><div class="scribble">{foot}</div>'
        )
        st.html(
            f'<div class="photoinfo"><span>{note}</span><span>{rgb.width} × {rgb.height} px</span></div>'
        )
        return idx, ref, raw, rgb, via


def section(title, sub=""):
    st.html(f'<div class="section"><h2>{title}</h2><span>{sub}</span></div>')


def barlist(rows):
    bars = "".join(
        f'<div class="barrow"><div><span>{html.escape(k)}</span><b>{pct(v)}</b></div><div class="line"><i style="width:{100 * float(v):.4f}%"></i></div></div>'
        for k, v in rows
    )
    st.html('<div class="barlist">' + bars + "</div>")


def gallery(items, compact=False):
    # Kartu HTML memakai foto dari arsip lokal, bukan nama unggahan.
    parts = []
    for pos, item in enumerate(items, 1):
        photo, name, metric = item[:3]
        badge = f'<b class="match">{html.escape(item[3])}</b>' if len(item) > 3 and item[3] else ""
        parts.append(
            f'<figure class="print"><div class="frame"><img src="{uri(photo)}" alt="Peringkat {pos}, {html.escape(name)}"><span>{pos:02d}</span>{badge}</div><figcaption>{html.escape(name)}<small>{metric}</small></figcaption></figure>'
        )
    st.html('<div class="prints' + (" tiny" if compact else "") + '">' + "".join(parts) + "</div>")


def inspect(original, items):
    with st.expander("Perbesar dan bandingkan foto"):
        rank = st.select_slider(
            "Peringkat", list(range(1, len(items) + 1)), value=1, key="zoom" + str(len(items))
        )
        raw, name, value = items[rank - 1]
        left, right = st.columns(2)
        left.image(original, caption="Foto acuan", width="stretch")
        right.image(raw, caption=f"#{rank} · {name} · {value}", width="stretch")


def footer(citra=False):
    team = "Dino Ibnu Zein &nbsp; · &nbsp; Marcellio Maulana Cholik" + (
        " &nbsp; · &nbsp; Imam Prayuda" if citra else ""
    )
    course = "Temu Kembali Citra" if citra else "Pembelajaran Mesin"
    st.html(
        f'<footer class="authors"><div><b>{course}</b><div>{team}</div></div><div>Informatika<br>Universitas Muhammadiyah Malang</div></footer>'
    )


def studycard(citra=False):
    title = (
        "Temu Kembali Citra Penyakit Daun Tomat Berbasis Convolutional Neural Network dengan Perbandingan Empat Metrik Jarak"
        if citra
        else "Klasifikasi Penyakit Daun Tomat Berbasis Citra Menggunakan Convolutional Neural Network dengan Arsitektur MobileNetV2"
    )
    st.html(f'<div class="citation"><div class="mono">ARTIKEL KELOMPOK</div><h3>{title}</h3></div>')
    st.markdown(
        "Sumber foto · [Project AgML — Tomato Leaf Disease](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease) · 10 kelas"
    )
    st.caption(
        "Uji awal dengan satu seed dan lima epoch. Kinerja pada foto lapangan belum diuji. Gunakan sebagai demonstrasi pembelajaran."
    )
