"""
Coppie pre/post di Esri World Imagery Wayback per i casi studio (es. Ucraina).

Le release Wayback condividono la stessa griglia di tile Web Mercator, quindi pre e post
escono gia' allineate pixel per pixel (resta solo il piccolo errore di ortorettifica tra le date).

Uso (Git Bash, dalla cartella del repo, con la .venv attiva):

  # 1) elenca le release con immagini nuove in un punto della zona (lon lat)
  #    (oppure usa l'app https://livingatlas.arcgis.com/wayback/ con "Only updates")
  python wayback_pair.py releases --at 37.615 47.09

  # 2) scarica pre e post sullo stesso riquadro (lon_min lat_min lon_max lat_max, WGS84)
  python wayback_pair.py download --bbox 37.60 47.08 37.63 47.10 --zoom 18 \
      --pre 2021-06-30 --post 2023-01-11 --out dataset/casi_studio/mariupol

  # 3) taglia in tile 1024x1024 appaiate (nomi stile xBD) pronte per inference.py
  python wayback_pair.py tiles --pre dataset/casi_studio/mariupol/pre_disaster.png \
      --post dataset/casi_studio/mariupol/post_disaster.png --size 1024 \
      --out dataset/casi_studio/mariupol/tiles --prefix mariupol

  # 3b) (facoltativo) inferenza su tutte le tile
  python wayback_pair.py predict --ckpt lightning_logs/version_X/checkpoints/best.ckpt \
      --tiles dataset/casi_studio/mariupol/tiles

--pre/--post accettano l'id numerico della release o la sua data (YYYY-MM-DD, quella nel titolo).
Il comando "tiles" funziona anche con due export di Google Earth Pro della stessa vista.
Licenza: le immagini sono di Esri/Maxar ecc. (termini Esri): uso di studio/ricerca, citare la fonte.
"""
import argparse
import io
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
TILE_URL = ("https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/"
            "default028mm/MapServer/tile/{rel}/{z}/{y}/{x}")
R = 6378137.0
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
           "Referer": "https://livingatlas.arcgis.com/wayback/"}


# ---------------------------------------------------------------- release
def load_releases():
    cfg = requests.get(CONFIG_URL, headers=HEADERS, timeout=60).json()
    out = []
    for rel, v in cfg.items():
        title = v["itemTitle"]
        date = title.split("Wayback ")[-1].rstrip(")")
        out.append((date, int(rel)))
    return sorted(out)


def resolve_release(value, releases):
    if value.isdigit():
        return int(value)
    for date, rel in releases:
        if date == value:
            return rel
    raise SystemExit(f"Release '{value}' non trovata. Usa 'releases' per vedere le date disponibili.")


# ---------------------------------------------------------------- tile math (Web Mercator)
def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def tile_origin_m(x, y, z):
    """Angolo in alto a sinistra della tile (x, y) in metri EPSG:3857."""
    size = 2 * math.pi * R / 2 ** z
    return -math.pi * R + x * size, math.pi * R - y * size


TILEMAP_URL = ("https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/"
               "tilemap/{rel}/{z}/{y}/{x}")
ERRORS = []
SOURCES = set()


def source_release(rel, z, x, y):
    """Wayback salva una tile solo nella release in cui e' cambiata: il tilemap dice quale
    release contiene davvero la tile vista alla data 'rel' (campo 'select')."""
    try:
        r = requests.get(TILEMAP_URL.format(rel=rel, z=z, y=y, x=x), headers=HEADERS, timeout=30)
        d = r.json()
        if d.get("data", [1])[0] == 0:
            return None
        return int(d["select"][0]) if d.get("select") else rel
    except Exception:
        return rel


MAX_OVERZOOM = 3
OVERZOOM = {}


def fetch_tile(rel, z, x, y):
    """Tile (z, x, y) alla data 'rel'. Se a quello zoom la release non ha immagini (succede per
    le immagini piu' vecchie, a risoluzione minore) usa la tile dello zoom inferiore e la ingrandisce,
    come fa l'app Wayback."""
    for dz in range(MAX_OVERZOOM + 1):
        zz, xx, yy = z - dz, x >> dz, y >> dz
        src = source_release(rel, zz, xx, yy)
        if src is None:
            continue
        t = _download(src, zz, xx, yy)
        if t is None:
            return np.zeros((256, 256, 3), np.uint8)
        SOURCES.add(src)
        OVERZOOM[dz] = OVERZOOM.get(dz, 0) + 1
        if dz:
            sub = 256 >> dz
            ox, oy = (x - (xx << dz)) * sub, (y - (yy << dz)) * sub
            t = np.asarray(Image.fromarray(t[oy:oy + sub, ox:ox + sub]).resize((256, 256), Image.BICUBIC))
        return t
    ERRORS.append((TILEMAP_URL.format(rel=rel, z=z, y=y, x=x),
                   f"nessuna immagine in questa release fino allo zoom {z - MAX_OVERZOOM}"))
    return np.zeros((256, 256, 3), np.uint8)


def _download(rel, z, x, y, retries=3):
    url = TILE_URL.format(rel=rel, z=z, y=y, x=x)
    err = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200 and r.content:
                try:
                    return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
                except Exception as e:  # risposta non immagine
                    err = f"{type(e).__name__}: {r.headers.get('content-type')} {r.content[:120]!r}"
            else:
                err = f"HTTP {r.status_code} {r.text[:120]!r}"
                if r.status_code == 404:
                    break
        except requests.RequestException as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(2 ** i)
    ERRORS.append((url, err))
    return None


def mosaic(rel, bbox, z, workers=8):
    lon0, lat0, lon1, lat1 = bbox
    x0, y0 = (int(v) for v in lonlat_to_tile(lon0, lat1, z))   # alto-sinistra
    x1, y1 = (int(v) for v in lonlat_to_tile(lon1, lat0, z))   # basso-destra
    xs, ys = range(x0, x1 + 1), range(y0, y1 + 1)
    print(f"  release {rel}: {len(xs)}x{len(ys)} = {len(xs) * len(ys)} tile (zoom {z})")
    img = np.zeros((len(ys) * 256, len(xs) * 256, 3), np.uint8)
    jobs = [(i, j, x, y) for j, y in enumerate(ys) for i, x in enumerate(xs)]
    with ThreadPoolExecutor(workers) as ex:
        for (i, j, _, _), t in zip(jobs, ex.map(lambda a: fetch_tile(rel, z, a[2], a[3]), jobs)):
            img[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = t
    if ERRORS:
        print(f"  ATTENZIONE: {len(ERRORS)} tile su {len(jobs)} non scaricate. Primo errore:")
        print(f"    {ERRORS[0][0]}\n    {ERRORS[0][1]}")
        if len(ERRORS) == len(jobs):
            raise SystemExit("Nessuna tile scaricata: immagine tutta nera, mi fermo.")
        ERRORS.clear()
    return img, tile_origin_m(x0, y0, z)


def local_changes(lon, lat, z, releases):
    """Release in cui l'immagine nel punto (lon, lat) e' cambiata davvero."""
    x, y = (int(v) for v in lonlat_to_tile(lon, lat, z))
    by_rel = {rel: date for date, rel in releases}
    with ThreadPoolExecutor(8) as ex:
        srcs = set(ex.map(lambda r: source_release(r[1], z, x, y), releases))
    return sorted((by_rel.get(s, "?"), s) for s in srcs if s is not None)


def save_georef_png(img, origin, z, path):
    """PNG + world file (.pgw) + .prj in EPSG:3857: QGIS lo apre gia' georiferito."""
    Image.fromarray(img).save(path)
    px = 2 * math.pi * R / 2 ** z / 256
    ox, oy = origin
    with open(os.path.splitext(path)[0] + ".pgw", "w") as f:
        f.write(f"{px}\n0\n0\n{-px}\n{ox + px / 2}\n{oy - px / 2}\n")
    with open(os.path.splitext(path)[0] + ".prj", "w") as f:
        f.write('PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",'
                '6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
                'PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],'
                'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],'
                'AUTHORITY["EPSG","3857"]]')


def ground_res(z, lat):
    return 2 * math.pi * R / 2 ** z / 256 * math.cos(math.radians(lat))


# ---------------------------------------------------------------- tiles / predict
def cut_tiles(pre_path, post_path, size, out_dir, prefix, min_valid=0.5):
    pre = np.asarray(Image.open(pre_path).convert("RGB"))
    post = np.asarray(Image.open(post_path).convert("RGB"))
    if pre.shape != post.shape:
        raise SystemExit(f"pre {pre.shape} e post {post.shape} hanno dimensioni diverse: vanno allineate prima.")
    os.makedirs(out_dir, exist_ok=True)
    h, w = pre.shape[:2]
    n = 0
    for r in range(0, h - size + 1, size):
        for c in range(0, w - size + 1, size):
            a, b = pre[r:r + size, c:c + size], post[r:r + size, c:c + size]
            # salta tile con troppo nero (bordi, tile mancanti)
            if min((x.max(-1) > 10).mean() for x in (a, b)) < min_valid:
                continue
            Image.fromarray(a).save(os.path.join(out_dir, f"{prefix}_{n:05d}_pre_disaster.png"))
            Image.fromarray(b).save(os.path.join(out_dir, f"{prefix}_{n:05d}_post_disaster.png"))
            n += 1
    print(f"{n} coppie di tile {size}x{size} in {out_dir} (resti ai bordi scartati)")


def predict_all(ckpt, tiles_dir):
    from inference import colorize, load_model, predict  # dal repo Tirocinio
    model = load_model(ckpt)
    pres = sorted(f for f in os.listdir(tiles_dir) if f.endswith("_pre_disaster.png"))
    for f in pres:
        pre = os.path.join(tiles_dir, f)
        post = pre.replace("_pre_disaster", "_post_disaster")
        labels = predict(model, pre, post)
        pred = colorize(labels)
        pred.save(pre.replace("_pre_disaster.png", "_prediction.png"))
        # pannello: pre | post | post con la predizione sovrapposta (sfondo trasparente)
        a, b = Image.open(pre).convert("RGB"), Image.open(post).convert("RGB")
        mask = Image.fromarray(((labels > 0) * 110).astype(np.uint8))
        over = b.copy()
        over.paste(pred, (0, 0), mask)
        panel = Image.new("RGB", (a.width * 3, a.height))
        for i, im in enumerate((a, b, over)):
            panel.paste(im, (i * a.width, 0))
        panel.save(pre.replace("_pre_disaster.png", "_panel.png"))
        counts = np.bincount(labels.ravel(), minlength=5)
        print(f, "pixel per classe [bg, no-dmg, minor, major, destroyed]:", counts.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    rl = sub.add_parser("releases")
    rl.add_argument("--at", nargs=2, type=float, metavar=("LON", "LAT"),
                    help="mostra solo le release con immagini nuove in quel punto")
    rl.add_argument("--zoom", type=int, default=18)
    d = sub.add_parser("download")
    d.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    d.add_argument("--zoom", type=int, default=18, help="18 = ~0.4 m a 47N (simile a xBD), 19 = ~0.2 m")
    d.add_argument("--pre", required=True)
    d.add_argument("--post", required=True)
    d.add_argument("--out", required=True)
    t = sub.add_parser("tiles")
    t.add_argument("--pre", required=True)
    t.add_argument("--post", required=True)
    t.add_argument("--size", type=int, default=1024, help="multiplo di 32 (1024 come xBD, 256 come il training)")
    t.add_argument("--out", required=True)
    t.add_argument("--prefix", default="case")
    pr = sub.add_parser("predict")
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("--tiles", required=True)
    a = p.parse_args()

    if a.cmd == "releases":
        rels = load_releases()
        if a.at:
            for z in range(a.zoom, a.zoom - MAX_OVERZOOM - 1, -1):
                print(f"Release con immagini nuove nel punto {a.at}, zoom {z} "
                      f"(~{ground_res(z, a.at[1]):.2f} m/px):")
                for date, rel in local_changes(a.at[0], a.at[1], z, rels):
                    print(f"  {date}  {rel}")
        else:
            for date, rel in rels:
                print(f"{date}  {rel}")
    elif a.cmd == "download":
        rels = load_releases()
        os.makedirs(a.out, exist_ok=True)
        lat_c = (a.bbox[1] + a.bbox[3]) / 2
        print(f"Risoluzione a terra ~{ground_res(a.zoom, lat_c):.2f} m/px")
        for name, value in (("pre_disaster", a.pre), ("post_disaster", a.post)):
            rel = resolve_release(value, rels)
            SOURCES.clear()
            OVERZOOM.clear()
            img, origin = mosaic(rel, a.bbox, a.zoom)
            by_rel = {r: d for d, r in rels}
            print(f"  {name}: immagini dalle release " + ", ".join(f"{by_rel.get(s, s)}" for s in sorted(SOURCES)))
            for dz, n in sorted(OVERZOOM.items()):
                if dz:
                    print(f"  {name}: {n} tile prese dallo zoom {a.zoom - dz} e ingrandite x{2 ** dz} "
                          f"(risoluzione reale ~{ground_res(a.zoom - dz, lat_c):.2f} m/px)")
            save_georef_png(img, origin, a.zoom, os.path.join(a.out, f"{name}.png"))
        print(f"Salvati pre_disaster.png e post_disaster.png in {a.out}")
    elif a.cmd == "tiles":
        cut_tiles(a.pre, a.post, a.size, a.out, a.prefix)
    elif a.cmd == "predict":
        predict_all(a.ckpt, a.tiles)


if __name__ == "__main__":
    main()
