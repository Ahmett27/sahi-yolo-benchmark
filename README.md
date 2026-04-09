Harika bir fikir! Yazdığımız bu profesyonel kodu GitHub'da sergilemek, portföyün için çok güçlü bir adım olacaktır. 

Aşağıda, depona doğrudan kopyalayıp yapıştırabileceğin, projenin amacını, özelliklerini ve nasıl kullanılacağını profesyonel bir dille anlatan, üstte İngilizce ve altta Türkçe olmak üzere çift dilli (bilingual) bir `README.md` dosyası hazırladım.

Kodu kopyalamak için sağ üstteki kopyala butonunu kullanabilirsin:

```markdown
# SAHI vs Standard YOLO Benchmark Tool 🚀

[Türkçe versiyonu aşağıdadır / Turkish version below]

## Overview
This repository contains a comprehensive Computer Vision benchmarking tool designed to evaluate and compare the performance of **Standard YOLOv8** against the **SAHI (Slicing Aided Hyper Inference)** algorithm on high-resolution images. 

It is specifically optimized for detecting small objects in large scenes (e.g., Drone/UAV imagery or macro photography) by effectively mitigating the "small object blindness" issue prevalent in standard object detection pipelines.

## Features
* **Automated Slicing & Merging:** Seamlessly divides high-resolution images into overlapping patches and merges predictions using NMM (Non-Maximum Merging) or NMS (Non-Maximum Suppression).
* **Statistical Analysis:** Calculates mean confidence, standard deviation, and high-confidence (≥0.7) detection rates for a deep understanding of model stability.
* **Advanced Visualization:** Generates side-by-side Matplotlib GridSpec dashboards comparing Standard YOLO, SAHI+NMM, and SAHI+NMS, complete with confidence score histograms.
* **Batch Processing:** Automatically scans the working directory for multiple images and generates a comprehensive summary report alongside comparison bar charts for the entire dataset.

## Installation
Ensure you have Python 3.8+ installed. Install the required dependencies using pip:

```bash
pip install sahi ultralytics opencv-python matplotlib numpy
```

## Usage
1. Place your high-resolution images (`.jpg`, `.jpeg`, `.png`) in the same directory as the script.
2. Run the benchmark script:
```bash
python benchmark_sahi.py
```
3. Check the automatically generated `ciktilar/` (outputs) directory for visualization dashboards, summary charts, and the `benchmark_raporu.txt` text report.

---
---

# SAHI vs Standart YOLO Benchmark Aracı 🚀

## Genel Bakış
Bu depo, yüksek çözünürlüklü görüntüler üzerinde **Standart YOLOv8** ile **SAHI (Dilimleme Destekli Hiper Çıkarım)** algoritmasının performansını karşılaştırmak ve değerlendirmek için tasarlanmış kapsamlı bir Bilgisayarlı Görü (Computer Vision) analiz aracı içerir. 

Geleneksel nesne tespiti modellerinde sıkça karşılaşılan "küçük nesne körlüğü" (small object blindness) problemini çözerek, geniş sahnelerde (örn. İHA/Drone görüntüleri veya makro çekimler) küçük nesneleri tespit etmek için özel olarak optimize edilmiştir.

## Özellikler
* **Otomatik Dilimleme ve Birleştirme:** Yüksek çözünürlüklü görüntüleri %40 örtüşen (overlap) yamalara böler ve NMM veya NMS kullanarak tahminleri akıllıca tekilleştirir.
* **İstatistiksel Metrikler:** Modelin kararlılığını ölçmek için tespit sayısı, ortalama güven skoru (confidence), standart sapma ve yüksek güvenli (≥0.7) tespit oranlarını hesaplar.
* **Gelişmiş Görselleştirme:** Standart YOLO, SAHI+NMM ve SAHI+NMS sonuçlarını yan yana karşılaştıran Matplotlib GridSpec tabanlı gösterge panelleri (dashboard) ve güven skoru histogramları oluşturur.
* **Toplu İşlem (Batch Processing):** Dizindeki tüm görüntüleri otomatik olarak tarar, tüm veri seti için kapsamlı bir metin raporu ve genel analiz bar grafikleri üretir.

## Kurulum
Sisteminizde Python 3.8+ yüklü olduğundan emin olun. Gerekli kütüphaneleri kurmak için aşağıdaki komutu çalıştırın (Eğer Ubuntu/Linux tabanlı bir sistem kullanıyorsanız ve ekran kartınız varsa `ultralytics`'i CUDA destekli kurmayı unutmayın):

```bash
pip install sahi ultralytics opencv-python matplotlib numpy
```

## Kullanım
1. Test etmek istediğiniz yüksek çözünürlüklü görüntüleri (`.jpg`, `.jpeg`, `.png`) kodun bulunduğu ana dizine ekleyin.
2. Benchmark betiğini çalıştırın:
```bash
python benchmark_sahi.py
```
3. Üretilen karşılaştırma grafikleri, histogramlar ve `benchmark_raporu.txt` isimli istatistiksel metin raporu için `ciktilar/` klasörünü kontrol edin.
```
