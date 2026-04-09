import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.utils.cv import read_image
import os
import glob
from pathlib import Path


# ─────────────────────────────────────────────
# YARDIMCI FONKSİYONLAR
# ─────────────────────────────────────────────

def get_human_predictions(result):
    """Sonuç listesinden sadece insan (id=0) tespitlerini döndürür."""
    return [p for p in result.object_prediction_list if p.category.id == 0]


def run_standard(image, model):
    """Standart (SAHI olmadan) YOLO tahmini."""
    result = get_prediction(image, model)
    result.object_prediction_list = get_human_predictions(result)
    return result


def run_sahi(image, model, postprocess_type="NMM"):
    """SAHI dilimli tahmin — postprocess_type: 'NMM' veya 'NMS'."""
    result = get_sliced_prediction(
        image,
        model,
        slice_height=512,
        slice_width=512,
        overlap_height_ratio=0.4,
        overlap_width_ratio=0.4,
        postprocess_type=postprocess_type,
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.5,
        verbose=0,
    )
    result.object_prediction_list = get_human_predictions(result)
    return result


def extract_scores(result):
    """Tahmin listesinden güven skorlarını numpy array olarak döndürür."""
    return np.array([p.score.value for p in result.object_prediction_list])


def compute_metrics(result):
    """Basit istatistiksel metrikler."""
    scores = extract_scores(result)
    n = len(scores)
    if n == 0:
        return {"count": 0, "mean_conf": 0.0, "std_conf": 0.0,
                "min_conf": 0.0, "max_conf": 0.0, "high_conf": 0}
    return {
        "count":     n,
        "mean_conf": float(np.mean(scores)),
        "std_conf":  float(np.std(scores)),
        "min_conf":  float(np.min(scores)),
        "max_conf":  float(np.max(scores)),
        "high_conf": int(np.sum(scores >= 0.7)),   # yüksek güvenli (≥0.7) tespit sayısı
    }


def result_to_bgr(export_dir, file_name, result):
    """Sonucu dile ekrana çizmek için BGR→RGB numpy array döndürür."""
    result.export_visuals(export_dir=export_dir, file_name=file_name)
    path = os.path.join(export_dir, file_name + ".png")
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────────────
# GÖRSELLEŞTİRME
# ─────────────────────────────────────────────

def plot_single_image(image_path, res_std, res_nmm, res_nms, out_dir):
    """
    Tek görüntü için 2 satır grafik:
      Satır 1: Görsel karşılaştırma (Standart | SAHI-NMM | SAHI-NMS)
      Satır 2: Güven skoru histogramları
    """
    base   = Path(image_path).stem
    os.makedirs(out_dir, exist_ok=True)

    img_std = result_to_bgr(out_dir, f"{base}_standart", res_std)
    img_nmm = result_to_bgr(out_dir, f"{base}_sahi_nmm", res_nmm)
    img_nms = result_to_bgr(out_dir, f"{base}_sahi_nms", res_nms)

    m_std = compute_metrics(res_std)
    m_nmm = compute_metrics(res_nmm)
    m_nms = compute_metrics(res_nms)

    fig = plt.figure(figsize=(22, 13))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.25)

    # ── Satır 1: Görseller ──
    titles = [
        (f"Standart YOLO\nTespit: {m_std['count']}  |  Ort. Güven: {m_std['mean_conf']:.2f}", img_std),
        (f"SAHI + NMM\nTespit: {m_nmm['count']}  |  Ort. Güven: {m_nmm['mean_conf']:.2f}",  img_nmm),
        (f"SAHI + NMS\nTespit: {m_nms['count']}  |  Ort. Güven: {m_nms['mean_conf']:.2f}",  img_nms),
    ]
    for col, (title, img) in enumerate(titles):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(img)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.axis("off")

    # ── Satır 2: Güven histogramları ──
    bins = np.linspace(0, 1, 21)
    hist_cfg = [
        (res_std, m_std, "Standart YOLO", "steelblue"),
        (res_nmm, m_nmm, "SAHI + NMM",   "darkorange"),
        (res_nms, m_nms, "SAHI + NMS",   "seagreen"),
    ]
    for col, (res, m, label, color) in enumerate(hist_cfg):
        ax = fig.add_subplot(gs[1, col])
        scores = extract_scores(res)
        if len(scores) > 0:
            ax.hist(scores, bins=bins, color=color, alpha=0.8, edgecolor='white')
        ax.set_xlim(0, 1)
        ax.set_xlabel("Güven Skoru", fontsize=11)
        ax.set_ylabel("Tespit Sayısı", fontsize=11)
        ax.set_title(f"{label} — Güven Dağılımı", fontsize=12)
        # Metin kutusu
        textstr = (
            f"n={m['count']}\n"
            f"ort={m['mean_conf']:.2f} ± {m['std_conf']:.2f}\n"
            f"≥0.7 : {m['high_conf']} tespit"
        )
        ax.text(0.03, 0.96, textstr, transform=ax.transAxes,
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    fig.suptitle(f"SAHI Karşılaştırması — {Path(image_path).name}",
                 fontsize=16, fontweight='bold', y=1.01)
    out_path = os.path.join(out_dir, f"{base}_karsilastirma.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  → Grafik kaydedildi: {out_path}")


def plot_summary(all_metrics, out_dir):
    """
    Birden fazla görüntü varsa özet bar grafiği çizer:
      - Ortalama tespit sayısı
      - Ortalama güven skoru
    """
    if len(all_metrics) <= 1:
        return

    labels  = [Path(m['image']).stem for m in all_metrics]
    methods = ['std', 'nmm', 'nms']
    colors  = {'std': 'steelblue', 'nmm': 'darkorange', 'nms': 'seagreen'}
    names   = {'std': 'Standart', 'nmm': 'SAHI+NMM', 'nms': 'SAHI+NMS'}
    x       = np.arange(len(labels))
    width   = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Tüm Görüntüler — Özet Karşılaştırma", fontsize=15, fontweight='bold')

    for i, method in enumerate(methods):
        counts = [m[method]['count']     for m in all_metrics]
        confs  = [m[method]['mean_conf'] for m in all_metrics]
        offset = (i - 1) * width

        axes[0].bar(x + offset, counts, width, label=names[method], color=colors[method], alpha=0.85)
        axes[1].bar(x + offset, confs,  width, label=names[method], color=colors[method], alpha=0.85)

    for ax, ylabel, title in [
        (axes[0], "Tespit Sayısı",   "Görüntü Başına İnsan Tespiti"),
        (axes[1], "Ort. Güven Skoru", "Görüntü Başına Ortalama Güven"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.4)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "ozet_karsilastirma.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Özet grafik kaydedildi: {out_path}")


def print_metrics_table(image_path, m_std, m_nmm, m_nms):
    """Terminal'e düzgün hizalanmış metrik tablosu yazdırır."""
    print(f"\n{'─'*60}")
    print(f"  {Path(image_path).name}")
    print(f"{'─'*60}")
    print(f"  {'Metrik':<22} {'Standart':>10} {'SAHI+NMM':>10} {'SAHI+NMS':>10}")
    print(f"  {'─'*52}")
    rows = [
        ("Tespit Sayısı",   "count",     "d"),
        ("Ort. Güven",      "mean_conf", ".3f"),
        ("Std. Güven",      "std_conf",  ".3f"),
        ("Min Güven",       "min_conf",  ".3f"),
        ("Max Güven",       "max_conf",  ".3f"),
        ("≥0.7 Tespit",     "high_conf", "d"),
    ]
    for label, key, fmt in rows:
        vs = f"{m_std[key]:{fmt}}"
        vn = f"{m_nmm[key]:{fmt}}"
        vm = f"{m_nms[key]:{fmt}}"
        print(f"  {label:<22} {vs:>10} {vn:>10} {vm:>10}")
    print(f"{'─'*60}")


# ─────────────────────────────────────────────
# ANA DÖNGÜ
# ─────────────────────────────────────────────

def main():
    # Desteklenen görüntü uzantıları
    IMAGE_EXTENSIONS = ["insanlar.png"]
    OUT_DIR = "ciktilar"
    os.makedirs(OUT_DIR, exist_ok=True)

    # Geçerli dizindeki tüm görüntüleri bul
    image_paths = []
    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(glob.glob(ext))
    image_paths = sorted(image_paths)

    if not image_paths:
        print("HATA: Geçerli dizinde görüntü bulunamadı!")
        print("  Desteklenen formatlar: .jpg .jpeg .png .bmp .webp")
        return

    print(f"{len(image_paths)} görüntü bulundu: {[Path(p).name for p in image_paths]}")

    # Model yükle (tek seferlik)
    print("\nYOLOv8n modeli yükleniyor...")
    model = AutoDetectionModel.from_pretrained(
        model_type='yolov8',
        model_path='yolov8n.pt',
        confidence_threshold=0.3,
        device="cpu",   # GPU varsa → "cuda:0"
    )

    all_metrics = []

    for image_path in image_paths:
        print(f"\n[İşleniyor] {image_path}")
        image = read_image(image_path)

        print("  Standart tahmin...")
        res_std = run_standard(image, model)

        print("  SAHI + NMM tahmini...")
        res_nmm = run_sahi(image, model, postprocess_type="NMM")

        print("  SAHI + NMS tahmini...")
        res_nms = run_sahi(image, model, postprocess_type="NMS")

        m_std = compute_metrics(res_std)
        m_nmm = compute_metrics(res_nmm)
        m_nms = compute_metrics(res_nms)

        print_metrics_table(image_path, m_std, m_nmm, m_nms)
        plot_single_image(image_path, res_std, res_nmm, res_nms, OUT_DIR)

        all_metrics.append({
            'image': image_path,
            'std':   m_std,
            'nmm':   m_nmm,
            'nms':   m_nms,
        })

    # Birden fazla görüntü varsa özet grafik
    plot_summary(all_metrics, OUT_DIR)

    # Metin raporu
    report_path = os.path.join(OUT_DIR, "benchmark_raporu.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("SAHI Benchmark Raporu\n")
        f.write("=" * 60 + "\n\n")
        for entry in all_metrics:
            f.write(f"Görüntü: {entry['image']}\n")
            for method, label in [('std', 'Standart'), ('nmm', 'SAHI+NMM'), ('nms', 'SAHI+NMS')]:
                m = entry[method]
                f.write(
                    f"  {label:<12} | "
                    f"Tespit: {m['count']:3d} | "
                    f"Ort. Güven: {m['mean_conf']:.3f} | "
                    f"≥0.7: {m['high_conf']:3d}\n"
                )
            f.write("\n")

    print(f"\nRapor kaydedildi: {report_path}")
    print("Tüm işlemler tamamlandı.")


if __name__ == "__main__":
    main()