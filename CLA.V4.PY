# -*- coding: utf-8 -*-
"""
Pipeline de Classificacao V4: Random Forest + Features Espectrais + Altimetria
================================================================================
NOVO EM V4:
  - Inspect de rasters de entrada (MDS, MDT, Slope): CRS, nodata%, resolucao
  - Preenchimento de nodata em MDS/MDT/Slope com valores vizinhos (fill_nodata_nearest)
  - Versoes preenchidas salvas em PROCESS/ para auditoria
  - Garante que 100% dos pixels tenham altimetria valida (sem NaN nas features)
  - Suporte a classes comecando de 0 (0=solo, 1=palhada, 2=floresta, 3=daninhas, 4=outros)
================================================================================
Entrada obrigatoria:
  - 1 TIFF RGB (ou RGB+Alpha)
  - 2+ shapefiles de poligonos de treino

Entradas opcionais (altimetria):
  - MDS  : Modelo Digital de Superficie   (qualquer TIFF 1-banda, mesma grade)
  - MDT  : Modelo Digital de Terreno      (qualquer TIFF 1-banda, mesma grade)
  - SLOPE: Declividade pre-calculada      (qualquer TIFF 1-banda, mesma grade)

Modos CHM (usando enum ChmMode):
  OFF        = "off"        — sem altimetria, so RGB + features espectrais
  ONLYINPUT  = "onlyinput"  — usa MDS + Slope como features diretas (sem CHM)
  MDS_MDT    = "mds_mdt"    — CHM = max(0, MDS - MDT) com MDT fornecido
  AUTO_MDT   = "auto_mdt"   — gera MDT aproximado via solo de alta confianca

Classes geradas
  0 = solo       1 = palhada    2 = floresta    3 = daninhas    4 = outros
  (outros = pixels validos com baixa confianca nas classes acima)

Uso
  python CLA.V4.PY               # treina + prediz + vetoriza
  python CLA.V4.PY --retrain     # forca re-treino

Dependencias
  pip install rasterio fiona shapely pyproj scikit-learn scipy joblib numpy
"""

import os
import sys
import glob
import json
import warnings
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes as rio_shapes
from rasterio.windows import Window
from rasterio.transform import rowcol
import fiona
from pyproj import CRS, Transformer
from shapely.geometry import shape, mapping, Polygon, box
from shapely.ops import transform as shp_transform
from scipy.ndimage import (binary_opening, binary_closing, uniform_filter,
                           generic_filter, distance_transform_edt)
from scipy.interpolate import RBFInterpolator
from sklearn.ensemble import RandomForestClassifier
import joblib
from datetime import datetime
from enum import Enum

warnings.filterwarnings("ignore")


def timestamp():
    """Retorna string com horario atual no formato [HH:MM:SS]."""
    return datetime.now().strftime("[%H:%M:%S]")


_original_print = print


def print(*args, **kwargs):
    """print com timestamp automatico e flush padrao True."""
    if "flush" not in kwargs:
        kwargs["flush"] = True
    ts = timestamp()
    if args and isinstance(args[0], str):
        txt = args[0]
        if txt.startswith("\r"):
            args = (f"\r{ts} {txt[1:]}",)
            _original_print(*args, **kwargs)
            return
        if txt.startswith("["):
            _original_print(*args, **kwargs)
            return
    _original_print(ts, *args, **kwargs)


# ═════════════════════════════════════════════════════════════════════════════
#  ENUM PARA MODOS CHM
# ═════════════════════════════════════════════════════════════════════════════


class ChmMode(Enum):
    OFF = "off"
    ONLYINPUT = "onlyinput"
    MDS_MDT = "mds_mdt"
    AUTO_MDT = "auto_mdt"

    def __str__(self):
        return self.value


# ═════════════════════════════════════════════════════════════════════════════
#  CONFIGURACOES  <-  EDITE AQUI
# ═════════════════════════════════════════════════════════════════════════════

ROOT = os.path.abspath(".")
DATA_DIR = os.path.join(r"D:\teste\vision\dados5")
OUT_DIR = os.path.join(ROOT, "santamariaFILL")
PROCESS_DIR = os.path.join(OUT_DIR, "PROCESS")
BUFFER = 1.0  # metros para buffer de pontos

# ── CLASS_CONFIG: unifica shapefiles, nomes e limiares de confianca ──────────
CLASS_CONFIG = {
    0: {
        "shp": os.path.join(DATA_DIR, "solo.shp"),
        "name": "solo",
        "confidence": 0.65,
    },
    1: {
        "shp": os.path.join(DATA_DIR, "palhada.shp"),
        "name": "palhada",
        "confidence": 0.0,
    },
    2: {
        "shp": os.path.join(DATA_DIR, "floresta.shp"),
        "name": "floresta",
        "confidence": 0.0,
    },
    3: {
        "shp": os.path.join(DATA_DIR, "daninhas.shp"),
        "name": "daninhas",
        "confidence": 0.0,
    },
    4: {
        "shp": None,
        "name": "outros",
        "confidence": None,
    },
}

SHAPES = {cid: cfg["shp"] for cid, cfg in CLASS_CONFIG.items() if cfg["shp"]}
CLASS_NAMES = {cid: cfg["name"] for cid, cfg in CLASS_CONFIG.items()}
CLASS_CONFIDENCE = {cid: cfg["confidence"] for cid, cfg in CLASS_CONFIG.items()}
NUM_CLASSES_TRAIN = len(SHAPES)
FALLBACK_CLASS_ID = max(CLASS_NAMES.keys())

BUFFER_METROS = 1.0  # lado do quadrado (m) para buffer de pontos

# ── Arquivos auxiliares de altimetria ────────────────────────────────────────
MDS_PATH = os.path.join(DATA_DIR, "MDS.tif")
MDT_PATH = os.path.join(DATA_DIR, "MDT.tif")
SLOPE_PATH = os.path.join(DATA_DIR, "dec.tif")

# ── Modo CHM ─────────────────────────────────────────────────────────────────
CHM_MODE = ChmMode.MDS_MDT

# ── Preenchimento de nodata ──────────────────────────────────────────────────
FILL_NODATA = True   # preenche NaN em MDS/MDT/Slope com valores vizinhos mais proximos

# ── Treino ───────────────────────────────────────────────────────────────────
SAMPLES_PER_CLASS = 60_000
RF_N_TREES = 500
RF_JOBS = -1

# ── Predicao ─────────────────────────────────────────────────────────────────
TILE_SZ = 2048
SAVE_PROBA_TIFF = True

# ── CHM / auto_mdt ───────────────────────────────────────────────────────────
SOLO_CONF_THRESH = 0.75
MAX_SOLO_PTS_MDT = 10_000
MDT_SMOOTH_WIN = 31

# ── Interpolacao RBF (auto_mdt) ──────────────────────────────────────────────
RBF_KERNEL = "cubic"
RBF_SMOOTHING = 0.5
MDT_INTERP_BLOCK = 256

# ── CHM: faixas de altura por classe ─────────────────────────────────────────
CHM_INFO = {
    "solo/palhada": (0.0, 0.5),
    "daninhas": (0.2, 0.8),
    "arbustivo": (0.5, 3.0),
    "floresta": (3.0, 50.0),
}

# ── Vetorizacao ──────────────────────────────────────────────────────────────
MIN_AREA_M2 = 5.0
SMOOTH_ITER = 2
HOLE_AREA_M2 = 5.0

# ═════════════════════════════════════════════════════════════════════════════
#  CONSTANTES INTERNAS
# ═════════════════════════════════════════════════════════════════════════════

MODEL_PATH = os.path.join(OUT_DIR, "model_rf.joblib")
MDT_APX_PATH = os.path.join(OUT_DIR, "mdt_aproximado.tif")
CHM_PATH = os.path.join(OUT_DIR, "chm.tif")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PROCESS_DIR, exist_ok=True)

# ═════════════════════════════════════════════════════════════════════════════
#  UTILITARIOS
# ═════════════════════════════════════════════════════════════════════════════


def find_tiff():
    tiffs = glob.glob(os.path.join(DATA_DIR, "*.tif")) + glob.glob(
        os.path.join(DATA_DIR, "*.tiff")
    )
    exclude = {MDS_PATH, MDT_PATH, SLOPE_PATH}
    tiffs = [
        t
        for t in tiffs
        if os.path.abspath(t) not in {os.path.abspath(e) for e in exclude if e}
    ]
    if not tiffs:
        raise FileNotFoundError(f"Nenhum TIFF RGB encontrado em: {DATA_DIR}")
    return tiffs[0]


def tiff_info(path):
    with rasterio.open(path) as src:
        return src.meta.copy(), src.crs, src.transform, src.height, src.width


def reproject_geom(geom, src_crs, dst_crs):
    t = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return shp_transform(t.transform, geom)


def inspect_shapefile(shp_path):
    """Inspeciona shapefile: CRS, tipo geometria, numero de feicoes."""
    info = {"path": shp_path, "exists": os.path.exists(shp_path)}
    if not info["exists"]:
        return info
    try:
        with fiona.open(shp_path) as f:
            info["crs"] = str(CRS.from_user_input(f.crs))
            info["geom_type"] = f.schema.get("geometry", "Unknown")
            info["num_features"] = len(f)
    except Exception as e:
        info["error"] = str(e)
    return info


def inspect_raster(path, label):
    """
    Inspeciona um raster auxiliar e retorna dict com informacoes.
    Exibe CRS, dimensoes, resolucao, nodata%, stats.
    """
    info = {"path": path, "exists": file_exists(path), "label": label}
    if not info["exists"]:
        return info
    try:
        with rasterio.open(path) as src:
            info["crs"] = str(src.crs)
            info["width"] = src.width
            info["height"] = src.height
            info["count"] = src.count
            info["nodata"] = src.nodata
            info["dtype"] = src.dtypes[0] if src.dtypes else "unknown"
            res = abs(src.transform.a)
            info["res"] = res
            data = src.read(1).astype(np.float32)
            if src.nodata is not None:
                data[data == src.nodata] = np.nan
            n_total = data.size
            n_nan = int(np.isnan(data).sum())
            info["nodata_pct"] = 100 * n_nan / max(n_total, 1)
            info["nodata_px"] = n_nan
            if n_nan < n_total:
                valid = data[~np.isnan(data)]
                info["min"] = float(np.nanmin(data))
                info["max"] = float(np.nanmax(data))
                info["mean"] = float(np.nanmean(data))
                info["std"] = float(np.nanstd(data))
            else:
                info["min"] = info["max"] = info["mean"] = info["std"] = None
    except Exception as e:
        info["error"] = str(e)
    return info


def load_geoms(shp_path, tiff_crs):
    """Carrega geometrias, com buffer quadrado para Point."""
    geoms = []
    with fiona.open(shp_path) as f:
        shp_crs = CRS.from_user_input(f.crs)
        reproj = not shp_crs.equals(tiff_crs, ignore_axis_order=True)
        schema_geom = f.schema.get("geometry", "Polygon").upper()
        is_point = "POINT" in schema_geom

        for feat in f:
            raw = feat.get("geometry")
            if raw is None:
                continue
            try:
                g = shape(raw)
            except Exception:
                continue
            if g.is_empty or not g.is_valid:
                continue

            if is_point:
                half = BUFFER_METROS / 2.0
                g = box(g.x - half, g.y - half, g.x + half, g.y + half)
            else:
                g = g.buffer(0)

            if reproj:
                g = reproject_geom(g, shp_crs, tiff_crs)

            if g.is_empty or not g.is_valid:
                continue

            geoms.append(g)
    return geoms


def remove_small_holes(polygon, min_area_m2):
    if not hasattr(polygon, "interiors") or len(list(polygon.interiors)) == 0:
        return polygon
    large_holes = [h for h in polygon.interiors if Polygon(h).area >= min_area_m2]
    return Polygon(polygon.exterior, large_holes)


def file_exists(path):
    return path is not None and os.path.exists(path)


# ═════════════════════════════════════════════════════════════════════════════
#  NOVIDADE V4: PREENCHIMENTO DE NODATA
# ═════════════════════════════════════════════════════════════════════════════


def fill_nodata_nearest(arr):
    """
    Preenche pixels NaN em array 2D com o valor do pixel valido mais proximo
    usando distance_transform_edt com return_indices (OTIMO, O(n)).

    Args:
        arr: np.ndarray float32 [H, W] com possiveis NaN.

    Returns:
        arr_filled: np.ndarray float32 [H, W] sem NaN.
        n_filled: int numero de pixels preenchidos.
    """
    H, W = arr.shape
    nan_mask = np.isnan(arr)
    n_filled = int(nan_mask.sum())

    if n_filled == 0:
        return arr.copy(), 0

    if n_filled == H * W:
        print(f"  [AVISO] Todos os {n_filled:,} pixels sao NaN! Preenchendo com 0.")
        return np.zeros_like(arr, dtype=np.float32), n_filled

    # EDT: NaN=1 (obstaculo), valido=0 (alvo)
    # return_indices=True mapeia cada pixel ao seu vizinho valido mais proximo
    _, indices = distance_transform_edt(
        nan_mask.astype(np.float64),
        return_indices=True,
        sampling=(1, 1)
    )

    # indices[0]=linhas, indices[1]=colunas do vizinho mais proximo
    arr_filled = arr[indices[0], indices[1]].astype(np.float32)

    return arr_filled, n_filled


def read_aux_band(path, ref_transform, ref_shape, ref_crs):
    """
    Le TIFF auxiliar de 1 banda, reamostra para a grade do TIFF principal.
    """
    H, W = ref_shape
    out = np.full((H, W), np.nan, dtype=np.float32)
    with rasterio.open(path) as src:
        nodata = src.nodata
        data = src.read(1).astype(np.float32)
        if nodata is not None:
            data[data == nodata] = np.nan
        aux_transform = src.transform
        aux_H, aux_W = src.height, src.width

        cols = np.arange(W, dtype=np.float64)
        rows = np.arange(H, dtype=np.float64)
        xs = ref_transform.c + (cols + 0.5) * ref_transform.a
        ys = ref_transform.f + (rows + 0.5) * ref_transform.e

        inv_a = 1.0 / aux_transform.a
        inv_e = 1.0 / aux_transform.e
        aux_cols = ((xs - aux_transform.c) * inv_a - 0.5).astype(np.int32)
        aux_rows = ((ys - aux_transform.f) * inv_e - 0.5).astype(np.int32)

        aux_cols = np.clip(aux_cols, 0, aux_W - 1)
        aux_rows = np.clip(aux_rows, 0, aux_H - 1)

        r2d = aux_rows[:, np.newaxis]
        c2d = aux_cols[np.newaxis, :]
        out[:, :] = data[r2d, c2d]

    return out


def fill_and_save(arr, name, ref_meta, ref_transform, ref_crs):
    """
    Preenche nodata de arr e salva versao preenchida em PROCESS_DIR.
    Retorna array preenchido.
    """
    n_nan = int(np.isnan(arr).sum())
    if n_nan == 0:
        print(f"  [V4] {name}: sem pixels NaN, mantido original.")
        return arr

    print(f"  [V4] {name}: {n_nan:,} pixels NaN ({100*n_nan/arr.size:.2f}%) -> "
          f"preenchendo com valores vizinhos...")
    arr_filled, n_filled = fill_nodata_nearest(arr)
    print(f"  [V4] {name}: {n_filled:,} pixels preenchidos.")

    # Salva versao preenchida em PROCESS_DIR
    out_path = os.path.join(PROCESS_DIR, f"{name}_filled.tif")
    save_tiff_1band(arr_filled, out_path, ref_meta, ref_transform, ref_crs, nodata=-9999)

    return arr_filled


# ═════════════════════════════════════════════════════════════════════════════
#  FEATURES ESPECTRAIS
# ═════════════════════════════════════════════════════════════════════════════


def compute_spectral_features(rgb_tile):
    """Retorna stack [H, W, 15] de features espectrais."""
    R, G, B = rgb_tile[..., 0], rgb_tile[..., 1], rgb_tile[..., 2]
    eps = 1e-6

    ExG = 2 * G - R - B
    ExR = 1.4 * R - G
    denom = G + R - B
    VARI = np.where(np.abs(denom) > 0.02, (G - R) / (denom + eps), 0.0)
    NGRDI = np.where((G + R) > 0.02, (G - R) / (G + R + eps), 0.0)
    bri = (R + G + B) / 3.0 + eps
    r_r = R / bri
    r_g = G / bri
    Cmax = np.maximum.reduce([R, G, B])
    Cmin = np.minimum.reduce([R, G, B])
    S = np.where(Cmax > 0.02, (Cmax - Cmin) / (Cmax + eps), 0.0)

    def local_std(ch):
        m1 = uniform_filter(ch.astype(np.float32), size=5)
        m2 = uniform_filter(ch.astype(np.float32) ** 2, size=5)
        return np.sqrt(np.maximum(m2 - m1**2, 0.0))

    return np.stack(
        [R, G, B, ExG, ExR, VARI, bri - eps, r_r, r_g,
         S, Cmax, local_std(R), local_std(G), local_std(B), NGRDI],
        axis=-1,
    ).astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
#  FEATURES ALTIMETRICAS
# ═════════════════════════════════════════════════════════════════════════════


def compute_alti_features(mds_tile, slope_tile, chm_tile, chm_mode):
    """Retorna stack [H, W, N_alti] ou None."""
    if chm_mode == ChmMode.OFF:
        return None

    layers = []

    if chm_mode == ChmMode.ONLYINPUT:
        if mds_tile is not None:
            layers.append(mds_tile.astype(np.float32))
        if slope_tile is not None:
            layers.append(slope_tile.astype(np.float32))
        if not layers:
            return None
        return np.stack(layers, axis=-1)

    if mds_tile is not None:
        layers.append(np.where(np.isnan(mds_tile), 0.0, mds_tile).astype(np.float32))

    if slope_tile is not None:
        layers.append(np.where(np.isnan(slope_tile), 0.0, slope_tile).astype(np.float32))

    if chm_tile is not None:
        chm_clean = np.clip(
            np.where(np.isnan(chm_tile), 0.0, chm_tile), 0, None
        ).astype(np.float32)
        layers.append(chm_clean)
        layers.append(np.minimum(chm_clean**2, 2500).astype(np.float32))
        layers.append(np.log1p(chm_clean).astype(np.float32))

    if not layers:
        return None

    return np.stack(layers, axis=-1)


def alti_feature_names(chm_mode, has_mds, has_slope, has_chm):
    if chm_mode == ChmMode.OFF:
        return []
    if chm_mode == ChmMode.ONLYINPUT:
        names = []
        if has_mds:
            names.append("MDS")
        if has_slope:
            names.append("slope")
        return names
    names = []
    if has_mds:
        names.append("MDS")
    if has_slope:
        names.append("slope")
    if has_chm:
        names += ["CHM", "CHM2", "log(CHM+1)"]
    return names


# ═════════════════════════════════════════════════════════════════════════════
#  GERACAO DO CHM
# ═════════════════════════════════════════════════════════════════════════════


def build_chm_from_mds_mdt(mds_arr, mdt_arr):
    """CHM = max(0, MDS - MDT). Preenche NaN residual com 0."""
    chm = np.where(
        np.isnan(mds_arr) | np.isnan(mdt_arr),
        0.0,
        np.maximum(0.0, mds_arr - mdt_arr),
    ).astype(np.float32)
    return chm


# ═════════════════════════════════════════════════════════════════════════════
#  CLASSIFICACAO RAPIDA (para auto_mdt)
# ═════════════════════════════════════════════════════════════════════════════


def _quick_spectral_classify(
    image_path, ref_transform, ref_shape, ref_crs,
    n_trees=50, samples=20_000, tile_sz=2048,
):
    """Classificacao rapida RGB para deteccao de solo (usada apenas em AUTO_MDT)."""
    print("  [auto_mdt] Classificacao rapida inicial (solo de alta confianca)...")
    meta, tiff_crs, transform, H, W = tiff_info(image_path)

    with rasterio.open(image_path) as src:
        solo_mask = np.zeros((H, W), dtype=np.uint8)
        if file_exists(SHAPES.get(1)):
            geoms = load_geoms(SHAPES[1], tiff_crs)
            if geoms:
                burned = rasterize(
                    [(g, 1) for g in geoms],
                    out_shape=(H, W), transform=transform,
                    fill=0, dtype=np.uint8,
                )
                solo_mask = burned
                solo_mask_path = os.path.join(PROCESS_DIR, "solo_mask_quickclass.tif")
                save_tiff_1band(
                    solo_mask.astype(np.float32), solo_mask_path,
                    meta, transform, tiff_crs, nodata=0,
                )

        rng = np.random.default_rng(0)
        ys_s, xs_s = np.where(solo_mask == 1)
        n_solo = min(samples, len(ys_s))
        if n_solo < 100:
            print("  [auto_mdt] AVISO: poucos pixels de solo no shapefile.")
            return None, None
        idx = rng.choice(len(ys_s), n_solo, replace=False)
        ys_s, xs_s = ys_s[idx], xs_s[idx]

        valid_ys, valid_xs = np.where(solo_mask == 0)
        n_ns = min(samples, len(valid_ys))
        idx2 = rng.choice(len(valid_ys), n_ns, replace=False)
        ys_ns, xs_ns = valid_ys[idx2], valid_xs[idx2]

        def extract_feats(ys_arr, xs_arr):
            feats_list = []
            tile_y = ys_arr // tile_sz
            tile_x = xs_arr // tile_sz
            for ty in np.unique(tile_y):
                for tx in np.unique(tile_x[tile_y == ty]):
                    sel = (tile_y == ty) & (tile_x == tx)
                    y0 = int(ty * tile_sz)
                    x0 = int(tx * tile_sz)
                    h = min(tile_sz, H - y0)
                    w = min(tile_sz, W - x0)
                    win = Window(x0, y0, w, h)
                    raw = src.read([1, 2, 3], window=win).astype(np.float32) / 255.0
                    rgb = np.moveaxis(raw, 0, -1)
                    ft = compute_spectral_features(rgb)
                    ly = np.clip(ys_arr[sel] - y0, 0, h - 1)
                    lx = np.clip(xs_arr[sel] - x0, 0, w - 1)
                    feats_list.append(ft[ly, lx])
            return np.vstack(feats_list) if feats_list else np.empty((0, 15))

        X_solo = extract_feats(ys_s, xs_s)
        X_ns = extract_feats(ys_ns, xs_ns)

    if len(X_solo) == 0:
        return None, None

    X_q = np.vstack([X_solo, X_ns])
    y_q = np.concatenate([np.ones(len(X_solo)), np.zeros(len(X_ns))]).astype(np.int32)

    clf_q = RandomForestClassifier(
        n_estimators=n_trees, max_features="sqrt",
        n_jobs=RF_JOBS, random_state=0,
        class_weight="balanced", min_samples_leaf=5,
    )
    clf_q.fit(X_q, y_q)

    proba_solo = np.zeros((H, W), dtype=np.float32)
    n_ty = (H + tile_sz - 1) // tile_sz
    n_tx = (W + tile_sz - 1) // tile_sz
    total = n_ty * n_tx
    done = 0

    with rasterio.open(image_path) as src:
        for ty in range(n_ty):
            y0 = ty * tile_sz
            th = min(tile_sz, H - y0)
            for tx in range(n_tx):
                x0 = tx * tile_sz
                tw = min(tile_sz, W - x0)
                win = Window(x0, y0, tw, th)
                raw = src.read([1, 2, 3], window=win).astype(np.float32) / 255.0
                rgb = np.moveaxis(raw, 0, -1)
                ft = compute_spectral_features(rgb)
                flat = ft.reshape(-1, ft.shape[-1])
                mask = np.ones(th * tw, dtype=bool)
                pb = np.zeros(th * tw, dtype=np.float32)
                if mask.sum() > 0:
                    pb[mask] = clf_q.predict_proba(flat[mask])[:, 1]
                proba_solo[y0 : y0 + th, x0 : x0 + tw] = pb.reshape(th, tw)
                done += 1
                pct = 100 * done / total
                print(f"\r    progresso: {pct:5.1f}%  ({done}/{total})", end="", flush=True)

    print()
    proba_path = os.path.join(PROCESS_DIR, "proba_solo_quickclass.tif")
    save_tiff_1band(proba_solo, proba_path, meta, transform, tiff_crs, nodata=-1)
    print(f"  [auto_mdt] Probabilidade de solo salva em: {proba_path}")
    return clf_q, proba_solo


def build_approx_mdt(
    mds_arr, proba_solo, ref_transform, ref_shape,
    threshold=None, max_pts=None, smooth_win=None,
):
    """MDT aproximado via RBF com pontos de solo de alta confianca."""
    threshold = threshold or SOLO_CONF_THRESH
    max_pts = max_pts or MAX_SOLO_PTS_MDT
    smooth_win = smooth_win or MDT_SMOOTH_WIN
    H, W = ref_shape

    print(f"  [auto_mdt] Selecionando pontos de solo (confianca >= {threshold:.2f})...")
    ys, xs = np.where(proba_solo >= threshold)
    if len(ys) < 20:
        print(f"  [auto_mdt] AVISO: apenas {len(ys)} pontos - reduzindo threshold para 0.6")
        threshold = 0.6
        ys, xs = np.where(proba_solo >= threshold)
    if len(ys) == 0:
        raise RuntimeError("Nenhum pixel de solo confiavel encontrado.")
    if len(ys) > max_pts:
        rng = np.random.default_rng(1)
        idx = rng.choice(len(ys), max_pts, replace=False)
        ys = ys[idx]
        xs = xs[idx]

    print(f"  [auto_mdt] {len(ys):,} pontos de controle selecionados")
    z_ctrl = mds_arr[ys, xs].astype(np.float64)
    valid = ~np.isnan(z_ctrl)
    ys, xs, z_ctrl = ys[valid], xs[valid], z_ctrl[valid]
    if len(ys) < 10:
        raise RuntimeError("Pontos de solo sem valores MDS validos.")

    pts = np.column_stack([ys.astype(np.float64) / H, xs.astype(np.float64) / W])
    pts_csv_path = os.path.join(PROCESS_DIR, "ground_control_points_mdt.csv")
    np.savetxt(pts_csv_path,
               np.column_stack([xs, ys, z_ctrl]),
               delimiter=",", header="col_px,row_px,z_mds", fmt="%.4f")
    print(f"  [auto_mdt] Pontos de controle salvos: {pts_csv_path}")

    import time
    t0 = time.time()
    rbf = RBFInterpolator(pts, z_ctrl, kernel=RBF_KERNEL, smoothing=RBF_SMOOTHING)
    t1 = time.time()
    print(f"  [auto_mdt] RBF ajustado em {t1-t0:.1f}s.")

    BLOCK = MDT_INTERP_BLOCK
    mdt_out = np.zeros((H, W), dtype=np.float32)
    n_blocks = (H + BLOCK - 1) // BLOCK
    for i, r0 in enumerate(range(0, H, BLOCK)):
        r1 = min(r0 + BLOCK, H)
        rows_idx = np.arange(r0, r1, dtype=np.float64) / H
        cols_idx = np.arange(W, dtype=np.float64) / W
        rr, cc = np.meshgrid(rows_idx, cols_idx, indexing="ij")
        grid_pts = np.column_stack([rr.ravel(), cc.ravel()])
        mdt_out[r0:r1, :] = rbf(grid_pts).reshape(r1 - r0, W).astype(np.float32)
        pct = 100 * (i + 1) / n_blocks
        print(f"\r    bloco {i+1}/{n_blocks}: {pct:5.1f}%", end="", flush=True)
    print()
    print(f"  [auto_mdt] Suavizando MDT (janela {smooth_win}x{smooth_win})...")
    mdt_out = uniform_filter(mdt_out, size=smooth_win)
    return mdt_out.astype(np.float32)


def save_tiff_1band(arr, path, ref_meta, ref_transform, ref_crs, nodata=None):
    meta = {k: v for k, v in ref_meta.items() if k not in ("count", "dtype", "nodata")}
    meta.update({"count": 1, "dtype": "float32", "nodata": nodata, "compress": "lzw"})
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(arr[np.newaxis].astype(np.float32))


# ═════════════════════════════════════════════════════════════════════════════
#  ETAPA 1 - PREPARACAO DA ALTIMETRIA (V4)
# ═════════════════════════════════════════════════════════════════════════════


def prepare_altimetry(image_path):
    """
    Le, reamostra, e preenche nodata de MDS, MDT e Slope.
    Salva versoes preenchidas em PROCESS_DIR.
    Retorna dict com arrays 2-D prontos para features.
    """
    meta, tiff_crs, transform, H, W = tiff_info(image_path)
    ref_shape = (H, W)
    result = dict(mds_arr=None, mdt_arr=None, slope_arr=None, chm_arr=None)
    mode = CHM_MODE

    if mode == ChmMode.OFF:
        print(f"  CHM_MODE={mode} -> sem altimetria (so RGB).")
        return result

    if mode == ChmMode.ONLYINPUT:
        print(f"  CHM_MODE={mode} -> usando MDS/Slope como features diretas (sem CHM).")
        if file_exists(MDS_PATH):
            print(f"  Lendo MDS: {MDS_PATH}")
            arr = read_aux_band(MDS_PATH, transform, ref_shape, tiff_crs)
            if FILL_NODATA:
                arr = fill_and_save(arr, "MDS", meta, transform, tiff_crs)
            result["mds_arr"] = arr
        if file_exists(SLOPE_PATH):
            print(f"  Lendo Slope: {SLOPE_PATH}")
            arr = read_aux_band(SLOPE_PATH, transform, ref_shape, tiff_crs)
            if FILL_NODATA:
                arr = fill_and_save(arr, "SLOPE", meta, transform, tiff_crs)
            result["slope_arr"] = arr
        return result

    if not file_exists(MDS_PATH):
        print("  AVISO: MDS_PATH nao encontrado - CHM desativado.")
        return result

    print(f"  Lendo MDS: {MDS_PATH}")
    mds_arr = read_aux_band(MDS_PATH, transform, ref_shape, tiff_crs)
    if FILL_NODATA:
        mds_arr = fill_and_save(mds_arr, "MDS", meta, transform, tiff_crs)
    result["mds_arr"] = mds_arr

    if file_exists(SLOPE_PATH):
        print(f"  Lendo Slope: {SLOPE_PATH}")
        slope_arr = read_aux_band(SLOPE_PATH, transform, ref_shape, tiff_crs)
        if FILL_NODATA:
            slope_arr = fill_and_save(slope_arr, "SLOPE", meta, transform, tiff_crs)
        result["slope_arr"] = slope_arr

    mds = result["mds_arr"]

    if mode == ChmMode.MDS_MDT:
        if not file_exists(MDT_PATH):
            print("  AVISO: CHM_MODE=mds_mdt mas MDT_PATH nao encontrado.")
            return result
        print(f"  Lendo MDT: {MDT_PATH}")
        mdt_arr = read_aux_band(MDT_PATH, transform, ref_shape, tiff_crs)
        if FILL_NODATA:
            mdt_arr = fill_and_save(mdt_arr, "MDT", meta, transform, tiff_crs)
        result["mdt_arr"] = mdt_arr
        print("  Calculando CHM = max(0, MDS - MDT)...")
        result["chm_arr"] = build_chm_from_mds_mdt(mds, mdt_arr)
        chm = result["chm_arr"]
        print(f"  CHM - min:{np.nanmin(chm):.2f} m  max:{np.nanmax(chm):.2f} m  "
              f"media:{np.nanmean(chm):.2f} m")
        save_tiff_1band(chm, CHM_PATH, meta, transform, tiff_crs, nodata=-9999)
        print(f"  Salvo: {CHM_PATH}")
        _print_chm_stats(chm)
        return result

    if mode == ChmMode.AUTO_MDT:
        if file_exists(MDT_PATH):
            print(f"  MDT externo encontrado: {MDT_PATH} - usando...")
            mdt_arr = read_aux_band(MDT_PATH, transform, ref_shape, tiff_crs)
            if FILL_NODATA:
                mdt_arr = fill_and_save(mdt_arr, "MDT", meta, transform, tiff_crs)
        else:
            print("  CHM_MODE=auto_mdt -> gerando MDT aproximado...")
            _, proba_solo = _quick_spectral_classify(
                image_path, transform, ref_shape, tiff_crs
            )
            if proba_solo is None:
                print("  AVISO: falha na classificacao rapida - CHM desativado.")
                return result
            mdt_arr = build_approx_mdt(mds, proba_solo, transform, ref_shape)
            save_tiff_1band(mdt_arr, MDT_APX_PATH, meta, transform, tiff_crs, nodata=-9999)

        result["mdt_arr"] = mdt_arr
        print("  Calculando CHM = max(0, MDS - MDT_aprox)...")
        result["chm_arr"] = build_chm_from_mds_mdt(mds, mdt_arr)
        chm = result["chm_arr"]
        print(f"  CHM - min:{np.nanmin(chm):.2f} m  max:{np.nanmax(chm):.2f} m  "
              f"media:{np.nanmean(chm):.2f} m")
        save_tiff_1band(chm, CHM_PATH, meta, transform, tiff_crs, nodata=-9999)
        print(f"  Salvo: {CHM_PATH}")
        _print_chm_stats(chm)
        return result

    return result


def _print_chm_stats(chm_arr):
    valid = chm_arr[~np.isnan(chm_arr)]
    print("  Distribuicao de alturas (CHM):")
    for label, (lo, hi) in CHM_INFO.items():
        n = int(((valid >= lo) & (valid < hi)).sum())
        pct = 100 * n / max(len(valid), 1)
        print(f"    {label:12s} ({lo:.1f}-{hi:.1f} m): {n:>10,} px  ({pct:.1f}%)")


# ═════════════════════════════════════════════════════════════════════════════
#  ETAPA 2 - TREINO
# ═════════════════════════════════════════════════════════════════════════════


def train(image_path, alti):
    print("-" * 65)
    print("ETAPA 2: EXTRACAO DE AMOSTRAS DE TREINO")
    print("-" * 65)

    meta, tiff_crs, transform, H, W = tiff_info(image_path)
    res_m = abs(transform.a)
    print(f"  TIFF : {H:,} x {W:,} px  |  resolucao ~ {res_m*100:.1f} cm/px")

    has_mds = alti["mds_arr"] is not None
    has_slope = alti["slope_arr"] is not None
    has_chm = alti["chm_arr"] is not None

    feat_label = "RGB-espectral"
    if has_mds or has_slope or has_chm:
        extras = [n for n, h in [("MDS", has_mds), ("slope", has_slope), ("CHM", has_chm)] if h]
        feat_label += " + " + ", ".join(extras)
    print(f"  Features: {feat_label}")

    label_raster = np.zeros((H, W), dtype=np.uint8)
    for cid, shp_path in SHAPES.items():
        cname = CLASS_NAMES.get(cid, f"classe_{cid}")
        if not os.path.exists(shp_path):
            print(f"  [AVISO] {shp_path} nao encontrado, pulando.")
            continue
        geoms = load_geoms(shp_path, tiff_crs)
        if not geoms:
            print(f"  [AVISO] Nenhuma geometria valida em {cname}.")
            continue
        burned = rasterize(
            [(g, cid) for g in geoms],
            out_shape=(H, W), transform=transform,
            fill=0, dtype=np.uint8,
        )
        label_raster = np.where(burned > 0, burned, label_raster)
        px = int((burned > 0).sum())
        print(f"  {cname}: {px:,} px de treino  ({100*px/(H*W):.2f}%)")

    X_all, y_all = [], []

    with rasterio.open(image_path) as src:
        for cid in list(SHAPES.keys()):
            cname = CLASS_NAMES.get(cid, f"classe_{cid}")
            ys_c, xs_c = np.where(label_raster == cid)
            if len(ys_c) == 0:
                continue

            n = min(SAMPLES_PER_CLASS, len(ys_c))
            idx = np.random.default_rng(42).choice(len(ys_c), n, replace=False)
            ys_s, xs_s = ys_c[idx], xs_c[idx]

            tile_y = ys_s // TILE_SZ
            tile_x = xs_s // TILE_SZ
            feats_list = []

            for ty in np.unique(tile_y):
                for tx in np.unique(tile_x[tile_y == ty]):
                    sel = (tile_y == ty) & (tile_x == tx)
                    y0 = int(ty * TILE_SZ)
                    x0 = int(tx * TILE_SZ)
                    h = min(TILE_SZ, H - y0)
                    w = min(TILE_SZ, W - x0)
                    win = Window(x0, y0, w, h)

                    raw = src.read([1, 2, 3], window=win).astype(np.float32) / 255.0
                    rgb = np.moveaxis(raw, 0, -1)
                    ft_spec = compute_spectral_features(rgb)

                    ly = np.clip(ys_s[sel] - y0, 0, h - 1)
                    lx = np.clip(xs_s[sel] - x0, 0, w - 1)
                    block_feats = ft_spec[ly, lx]

                    mds_t = alti["mds_arr"][y0 : y0 + h, x0 : x0 + w] if has_mds else None
                    slope_t = alti["slope_arr"][y0 : y0 + h, x0 : x0 + w] if has_slope else None
                    chm_t = alti["chm_arr"][y0 : y0 + h, x0 : x0 + w] if has_chm else None

                    ft_alti = compute_alti_features(mds_t, slope_t, chm_t, CHM_MODE)
                    if ft_alti is not None:
                        block_feats = np.concatenate([block_feats, ft_alti[ly, lx]], axis=-1)

                    feats_list.append(block_feats)

            if not feats_list:
                continue

            X_c = np.vstack(feats_list)
            y_c = np.full(len(X_c), cid, dtype=np.int32)
            X_all.append(X_c)
            y_all.append(y_c)
            print(f"  {cname}: {len(X_c):,} amostras OK")

    if not X_all:
        raise RuntimeError("Nenhuma amostra extraida.")

    X = np.vstack(X_all)
    y = np.concatenate(y_all)
    print(f"\n  Total: {len(X):,} amostras | {len(np.unique(y))} classes | "
          f"{X.shape[1]} features por pixel")

    print("\n" + "-" * 65)
    print("ETAPA 3: TREINO DO RANDOM FOREST")
    print("-" * 65)

    clf = RandomForestClassifier(
        n_estimators=RF_N_TREES, max_features="sqrt",
        min_samples_leaf=5, class_weight="balanced",
        n_jobs=RF_JOBS, random_state=42,
        oob_score=True,
    )
    print(f"  Treinando {RF_N_TREES} arvores...")
    clf.fit(X, y)

    spec_names = [
        "R", "G", "B", "ExG", "ExR", "VARI", "brilho",
        "R/bri", "G/bri", "Sat", "Value", "stdR", "stdG", "stdB", "NGRDI",
    ]
    alti_names = alti_feature_names(CHM_MODE, has_mds, has_slope, has_chm)
    all_names = spec_names + alti_names

    imp = clf.feature_importances_
    top = np.argsort(imp)[::-1][:8]
    print("  Top-8 features:")
    for i in top:
        nm = all_names[i] if i < len(all_names) else f"feat_{i}"
        print(f"    {nm:12s}: {imp[i]:.4f}")

    print()
    if hasattr(clf, "oob_score_") and clf.oob_score_ is not None:
        print(f"  OOB Score (geral): {clf.oob_score_:.4f}")
    if hasattr(clf, "oob_decision_function_") and clf.oob_decision_function_ is not None:
        oob_pred = clf.classes_[clf.oob_decision_function_.argmax(axis=1)]
        print(f"\n  Precisao por classe (OOB):")
        print(f"  {'Classe':<15s} {'Amostras':>10s} {'Acertos':>10s} {'Precisao':>10s}")
        for cid in sorted(np.unique(y)):
            mask_c = y == cid
            n_c = mask_c.sum()
            hits = (oob_pred[mask_c] == cid).sum()
            acc = hits / max(n_c, 1)
            nome = CLASS_NAMES.get(cid, f"classe_{cid}")
            print(f"  {nome:<15s} {n_c:>10,} {hits:>10,} {acc*100:>9.1f}%")
        print(f"  {'TOTAL':<15s} {len(y):>10,} {(oob_pred == y).sum():>10,} "
              f"{clf.oob_score_*100:>9.1f}%")
    print()

    joblib.dump(clf, MODEL_PATH)
    meta_feat = {
        "chm_mode": CHM_MODE.value,
        "has_mds": has_mds,
        "has_slope": has_slope,
        "has_chm": has_chm,
    }
    joblib.dump(meta_feat, MODEL_PATH + ".meta")
    print(f"  Modelo salvo: {MODEL_PATH}")
    return clf


# ═════════════════════════════════════════════════════════════════════════════
#  ETAPA 3 - PREDICAO
# ═════════════════════════════════════════════════════════════════════════════


def predict(clf, image_path, alti):
    print("\n" + "-" * 65)
    print("ETAPA 4: PREDICAO EM TODA A IMAGEM")
    print("-" * 65)

    meta, _, transform, H, W = tiff_info(image_path)

    has_mds = alti["mds_arr"] is not None
    has_slope = alti["slope_arr"] is not None
    has_chm = alti["chm_arr"] is not None

    out_meta = {k: v for k, v in meta.items() if k not in ("count", "dtype", "nodata")}
    out_meta.update({"count": 1, "dtype": "uint8", "nodata": 255, "compress": "lzw"})

    pred_path = os.path.join(OUT_DIR, "classificado.tif")
    n_ty = (H + TILE_SZ - 1) // TILE_SZ
    n_tx = (W + TILE_SZ - 1) // TILE_SZ

    proba_paths = {}
    proba_datasets = {}
    if SAVE_PROBA_TIFF:
        proba_meta = {k: v for k, v in meta.items() if k not in ("count", "dtype", "nodata")}
        proba_meta.update({"count": 1, "dtype": "float32", "nodata": -9999.0, "compress": "lzw"})
        for cid, cname in CLASS_NAMES.items():
            cname_clean = cname.replace("/", "_").replace(" ", "_")
            p_path = os.path.join(OUT_DIR, f"probabilidade_{cname_clean}.tif")
            proba_paths[cid] = p_path

    cls_to_proba_idx = {}
    for cid in CLASS_CONFIDENCE:
        matches = np.where(clf.classes_ == cid)[0]
        if len(matches) > 0:
            cls_to_proba_idx[cid] = matches[0]

    done = 0

    with rasterio.open(image_path) as src:
        has_alpha = src.count >= 4

        if SAVE_PROBA_TIFF:
            for cid, p_path in proba_paths.items():
                pd = rasterio.open(p_path, "w", **proba_meta)
                proba_datasets[cid] = pd

        with rasterio.open(pred_path, "w", **out_meta) as dst:
            for ty in range(n_ty):
                y0 = ty * TILE_SZ
                th = min(TILE_SZ, H - y0)
                for tx in range(n_tx):
                    x0 = tx * TILE_SZ
                    tw = min(TILE_SZ, W - x0)
                    win = Window(x0, y0, tw, th)

                    raw = src.read([1, 2, 3], window=win).astype(np.float32) / 255.0
                    rgb = np.moveaxis(raw, 0, -1)
                    alpha_valid = (
                        src.read(4, window=win) > 0
                        if has_alpha
                        else np.ones((th, tw), dtype=bool)
                    )

                    ft_spec = compute_spectral_features(rgb)

                    mds_t = alti["mds_arr"][y0 : y0 + th, x0 : x0 + tw] if has_mds else None
                    slope_t = alti["slope_arr"][y0 : y0 + th, x0 : x0 + tw] if has_slope else None
                    chm_t = alti["chm_arr"][y0 : y0 + th, x0 : x0 + tw] if has_chm else None
                    ft_alti = compute_alti_features(mds_t, slope_t, chm_t, CHM_MODE)

                    if ft_alti is not None:
                        ft = np.concatenate([ft_spec, ft_alti], axis=-1)
                    else:
                        ft = ft_spec

                    flat = ft.reshape(-1, ft.shape[-1])
                    mask = alpha_valid.ravel()

                    pred_flat = np.zeros(th * tw, dtype=np.uint8)
                    if mask.sum() > 0:
                        proba = clf.predict_proba(flat[mask])
                        pred_cls = clf.classes_[proba.argmax(axis=1)].astype(np.uint8)

                        for cls_id, conf_thresh in CLASS_CONFIDENCE.items():
                            if cls_id == FALLBACK_CLASS_ID or conf_thresh is None or conf_thresh <= 0.0:
                                continue
                            proba_col = cls_to_proba_idx.get(cls_id)
                            if proba_col is None:
                                continue
                            cls_mask = (pred_cls == cls_id) & (proba[:, proba_col] < conf_thresh)
                            pred_cls[cls_mask] = FALLBACK_CLASS_ID

                        pred_flat[mask] = pred_cls

                        if SAVE_PROBA_TIFF:
                            proba_full = np.zeros((th * tw, len(clf.classes_)), dtype=np.float32)
                            proba_full[mask] = proba
                            for cid, pd in proba_datasets.items():
                                proba_col = cls_to_proba_idx.get(cid)
                                if proba_col is not None:
                                    band_data = proba_full[:, proba_col].reshape(th, tw)
                                else:
                                    band_data = np.zeros((th, tw), dtype=np.float32)
                                pd.write(band_data[np.newaxis], window=win)

                    dst.write(pred_flat.reshape(th, tw)[np.newaxis], window=win)
                    done += 1
                    pct = 100 * done / (n_ty * n_tx)
                    bar = "#" * int(pct / 5) + "." * (20 - int(pct / 5))
                    print(f"\r  [{bar}] {pct:5.1f}%  ({done}/{n_ty*n_tx} tiles)", end="", flush=True)

    for cid, pd in proba_datasets.items():
        pd.close()

    print(f"\n  Salvo: {pred_path}")
    if SAVE_PROBA_TIFF:
        for cid, cname in CLASS_NAMES.items():
            cname_clean = cname.replace("/", "_").replace(" ", "_")
            print(f"  Probabilidade salva: {OUT_DIR}/probabilidade_{cname_clean}.tif")
    return pred_path


# ═════════════════════════════════════════════════════════════════════════════
#  ETAPA 4 - VETORIZACAO
# ═════════════════════════════════════════════════════════════════════════════


def vectorize(pred_path):
    print("\n" + "-" * 65)
    print("ETAPA 5: VETORIZACAO + LIMPEZA MORFOLOGICA")
    print("-" * 65)

    vec_dir = os.path.join(OUT_DIR, "vetores")
    os.makedirs(vec_dir, exist_ok=True)

    with rasterio.open(pred_path) as src:
        data = src.read(1)
        transform = src.transform
        crs = src.crs
        res_m = abs(transform.a)

    px_area = res_m ** 2
    min_px = max(1, int(MIN_AREA_M2 / px_area))
    min_hole_px = max(1, int(HOLE_AREA_M2 / px_area))

    print(f"  Resolucao: {res_m*100:.1f} cm/px")
    print(f"  Poligonos minimos : {MIN_AREA_M2} m2 = {min_px} px")
    print(f"  Buracos minimos   : {HOLE_AREA_M2} m2 = {min_hole_px} px\n")

    # total de pixels validos (classe 0 solo esta incluida, >0 exclui classe 0)
    all_valid_mask = np.ones(data.shape, dtype=bool)
    total_px = int(all_valid_mask.sum())
    print("  Distribuicao das classes preditas:")
    for cid, cname in CLASS_NAMES.items():
        n = int((data == cid).sum())
        pct = 100 * n / max(total_px, 1)
        print(f"    {cname:10s}: {n:>12,} px  ({pct:5.1f}%)")
    print()

    struct = np.ones((3, 3), dtype=bool)
    schema = {
        "geometry": "Polygon",
        "properties": {"class_id": "int", "class_name": "str", "area_m2": "float"},
    }

    total_poligonos = 0
    total_area = 0.0

    for cid, cname in CLASS_NAMES.items():
        mask = (data == cid).astype(np.uint8)
        if mask.sum() == 0:
            print(f"  {cname}: sem pixels, pulando.")
            continue

        mb = mask.astype(bool)
        mb = binary_opening(mb, structure=struct, iterations=SMOOTH_ITER)
        mb = binary_closing(mb, structure=struct, iterations=SMOOTH_ITER)
        mask = mb.astype(np.uint8)

        if mask.sum() == 0:
            print(f"  {cname}: sem pixels apos limpeza.")
            continue

        raw_polys = [
            shape(gd)
            for gd, v in rio_shapes(mask, mask=mask, transform=transform)
            if int(v) == 1
        ]

        polys = []
        small_removed = 0
        holes_removed = 0

        for p in raw_polys:
            if not p.is_valid:
                p = p.buffer(0)
            if p.area < MIN_AREA_M2:
                small_removed += 1
                continue
            if list(p.interiors):
                p_cl = remove_small_holes(p, HOLE_AREA_M2)
                holes_removed += len(list(p.interiors)) - len(list(p_cl.interiors))
                polys.append(p_cl)
            else:
                polys.append(p)

        if not polys:
            print(f"  {cname}: todos os poligonos abaixo de {MIN_AREA_M2} m2.")
            continue

        tol = res_m * 0.5
        feats = []
        for p in polys:
            ps = p.simplify(tol, preserve_topology=True)
            if ps.is_empty:
                continue
            if not ps.is_valid:
                ps = ps.buffer(0)
            feats.append({
                "geometry": mapping(ps),
                "properties": {
                    "class_id": cid,
                    "class_name": cname,
                    "area_m2": round(p.area, 3),
                },
            })

        if not feats:
            continue

        geojson_path = os.path.join(vec_dir, f"classe_{cname}.geojson")
        with open(geojson_path, "w", encoding="utf-8") as fp:
            json.dump({
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": crs.to_string()}},
                "features": [{"type": "Feature", **f} for f in feats],
            }, fp, ensure_ascii=False)

        shp_path = os.path.join(vec_dir, f"classe_{cname}.shp")
        with fiona.open(shp_path, "w", driver="ESRI Shapefile",
                        crs=crs.to_wkt(), schema=schema) as dst:
            dst.writerecords(feats)

        class_ha = sum(f["properties"]["area_m2"] for f in feats) / 10_000
        total_poligonos += len(feats)
        total_area += class_ha

        print(f"  {cname}: {len(feats):>6,} poligonos  |  {class_ha:.2f} ha")
        if small_removed:
            print(f"    -> {small_removed} pequenos removidos")
        if holes_removed:
            print(f"    -> {holes_removed} buracos preenchidos")

    print(f"\n  RESUMO: {total_poligonos:,} poligonos  |  {total_area:.2f} ha mapeados")
    print(f"  Vetores em: {vec_dir}")


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    image_path = find_tiff()
    force_retrain = "--retrain" in sys.argv or not os.path.exists(MODEL_PATH)

    print("=" * 65)
    print("  CLASSIFICADOR DE USO DO SOLO V4 - RF + Altimetria")
    print("  (com preenchimento automatico de nodata)")
    print("=" * 65)
    print(f"  Imagem  : {image_path}")
    print(f"  Saida   : {OUT_DIR}")
    print(f"  CHM_MODE: {CHM_MODE}")
    print(f"    OFF       -> so RGB")
    print(f"    ONLYINPUT -> RGB + MDS + Slope direto (sem CHM)")
    print(f"    MDS_MDT   -> RGB + CHM (MDS - MDT)")
    print(f"    AUTO_MDT  -> RGB + CHM com MDT aproximado")
    print(f"  MDS     : {MDS_PATH   if file_exists(MDS_PATH)   else '(nao encontrado)'}")
    print(f"  MDT     : {MDT_PATH   if file_exists(MDT_PATH)   else '(nao encontrado)'}")
    print(f"  SLOPE   : {SLOPE_PATH if file_exists(SLOPE_PATH) else '(nao encontrado)'}")
    print(f"  Modelo  : {'[novo treino]' if force_retrain else '[reutilizando salvo]'}")
    print(f"  RBF     : kernel={RBF_KERNEL}, pontos_max={MAX_SOLO_PTS_MDT}, block={MDT_INTERP_BLOCK}")
    print(f"  BUFFER  : {BUFFER_METROS} m (para shapefiles de ponto)")
    print(f"  FILL_NODATA: {FILL_NODATA} (preenche NaN com valores vizinhos)")
    print("=" * 65)

    # ── CLASS_CONFIG ──
    print("\n  CLASS_CONFIG (limiares de confianca):")
    for cid, cfg in CLASS_CONFIG.items():
        nome = cfg["name"]
        conf = cfg["confidence"]
        shp = cfg["shp"]
        shp_nome = os.path.basename(shp) if shp else "(fallback)"
        conf_str = f"{conf*100:.0f}%" if conf is not None else "N/A"
        print(f"    Classe {cid} ({nome}): shape={shp_nome}, confianca_minima={conf_str}")
    print()

    # ── Shapefiles ──
    print("  Shapefiles de treino (inspecao):")
    for cid, shp_path in SHAPES.items():
        nome = CLASS_NAMES.get(cid, f"classe_{cid}")
        info = inspect_shapefile(shp_path)
        if not info.get("exists"):
            print(f"    {nome:10s}: ARQUIVO NAO ENCONTRADO: {shp_path}")
            continue
        geom_type = info.get("geom_type", "Unknown")
        num_feat = info.get("num_features", "?")
        crs_str = info.get("crs", "?")
        buffer_info = " -> buffer quadrado de {}m".format(BUFFER_METROS) if "POINT" in geom_type.upper() else ""
        print(f"    {nome:10s}: {num_feat:>6,} feicoes | tipo={geom_type} | EPSG={crs_str}{buffer_info}")
    print()

    # ── Rasters de altimetria ──
    raster_labels = [
        ("MDS", MDS_PATH),
        ("MDT", MDT_PATH),
        ("SLOPE", SLOPE_PATH),
    ]
    print("  Rasters de altimetria (inspecao):")
    for label, path in raster_labels:
        if not file_exists(path):
            print(f"    {label:10s}: ARQUIVO NAO ENCONTRADO: {path}")
            continue
        ri = inspect_raster(path, label)
        if ri.get("error"):
            print(f"    {label:10s}: ERRO AO LER: {ri['error']}")
            continue
        w = ri.get("width", "?")
        h = ri.get("height", "?")
        res_cm = ri.get("res", 0) * 100 if ri.get("res") else 0
        dtype = ri.get("dtype", "?")
        nodata_pct = ri.get("nodata_pct", 0)
        nodata_px = ri.get("nodata_px", 0)
        if nodata_pct > 0:
            nodata_str = f"nodata={nodata_pct:.1f}% ({nodata_px:,} px)"
        else:
            nodata_str = "sem nodata"
        stats_str = ""
        min_v = ri.get("min")
        if min_v is not None:
            stats_str = f"  min={min_v:.2f} max={ri.get('max', 0):.2f} media={ri.get('mean', 0):.2f}"
        print(f"    {label:10s}: {w}x{h}px | "
              f"res={res_cm:.1f}cm | {dtype} | "
              f"{nodata_str}{stats_str}")
    print()

    # ── ETAPA 1: Altimetria ──
    print("\n" + "-" * 65)
    print("ETAPA 1: PREPARACAO DA ALTIMETRIA")
    print("-" * 65)
    alti = prepare_altimetry(image_path)

    # ── Treino ──
    if force_retrain:
        clf = train(image_path, alti)
    else:
        print(f"\n  Carregando modelo: {MODEL_PATH}")
        print("  (use --retrain para forcar novo treino)")
        clf = joblib.load(MODEL_PATH)

    # ── Predicao ──
    pred_path = predict(clf, image_path, alti)

    # ── Vetorizacao ──
    vectorize(pred_path)

    print("\n" + "=" * 65)
    print("  PIPELINE V4 CONCLUIDO")
    print("=" * 65)
    print(f"  TIFF classificado   ->  {OUT_DIR}/classificado.tif")
    print(f"  Vetores por classe  ->  {OUT_DIR}/vetores/classe_<nome>.shp")
    if CHM_MODE in (ChmMode.MDS_MDT, ChmMode.AUTO_MDT):
        print(f"  CHM gerado          ->  {CHM_PATH}")
    if CHM_MODE == ChmMode.AUTO_MDT and not file_exists(MDT_PATH):
        print(f"  MDT aproximado      ->  {MDT_APX_PATH}")
    if SAVE_PROBA_TIFF:
        print("  TIFFs probabilidade ->")
        for cid, cname in CLASS_NAMES.items():
            cname_clean = cname.replace("/", "_").replace(" ", "_")
            print(f"      {cname}: {OUT_DIR}/probabilidade_{cname_clean}.tif")
    print()
    print("  Configuracoes aplicadas:")
    print(f"  * Poligonos < {MIN_AREA_M2} m2        -> REMOVIDOS")
    print(f"  * Buracos   < {HOLE_AREA_M2} m2        -> PREENCHIDOS")
    print(f"  * Buffer p/ pontos   : {BUFFER_METROS} m")
    print(f"  * Preenchimento nodata: {FILL_NODATA} (vizinho mais proximo)")
    print("  * Versoes preenchidas: {}/MDS_filled.tif, MDT_filled.tif, SLOPE_filled.tif".format(PROCESS_DIR))
    print("  * Confianca por classe (CLASS_CONFIG):")
    for cid, cfg in CLASS_CONFIG.items():
        nome = cfg["name"]
        conf = cfg["confidence"]
        if conf is not None:
            if conf > 0:
                print(f"      {nome}: >= {conf*100:.0f}% de certeza (senao -> {CLASS_NAMES[FALLBACK_CLASS_ID]})")
            else:
                print(f"      {nome}: sem limite de certeza")
        else:
            print(f"      {nome}: classe fallback")
    print()
    print("  Para re-treinar: python CLA.V4.PY --retrain")
    print("=" * 65)