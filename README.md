# Bitki Böceği Görüntü Sınıflandırması için Karşılaştırmalı Derin Öğrenme Metodolojisi: CNN Mimarileri ve Veri Artırma Tekniklerinin Değerlendirilmesi

> **Makale Referansı:** *A comparative deep learning methodology for plant insect image classification: Assessment of CNN architectures and augmentation techniques*

---

## İçindekiler
- [Proje Hakkında](#proje-hakkında)
- [Veri Seti](#veri-seti)
- [Model Mimarisi](#model-mimarisi)
- [Eğitim Süreci](#eğitim-süreci)
- [Sonuçlar](#sonuçlar)
- [Makale ile Karşılaştırma](#makale-ile-karşılaştırma)
- [Sınıf Bazlı Performans](#sınıf-bazlı-performans)
- [Gereksinimler](#gereksinimler)

---

## Proje Hakkında

Bu proje, **bitki zararlısı böceklerin görüntü tabanlı sınıflandırılması** için özel bir Evrişimli Sinir Ağı (CNN) modeli tasarlamış ve eğitmiştir. Model, **9 farklı böcek sınıfı** üzerinde çalışmakta; tarımsal zararlıların tespitini hızlandırmak ve otomatikleştirmek amacıyla geliştirilmiştir.

Sonuçlar, makalede önerilen dört büyük transfer öğrenmesi mimarisiyle (**EfficientNet-B1**, **Inception-V3**, **ResNet101-V2**, **Inception-ResNet-V1**) karşılaştırılmıştır.

---

## Veri Seti

| Özellik | Değer |
|---|---|
| Eğitim Seti | **8,927** görüntü (veri artırma uygulandı) |
| Test Seti | **384** görüntü |
| Sınıf Sayısı | **9** |
| Görüntü Boyutu | 224 × 224 piksel |
| Renk Uzayı | RGB |

### Böcek Sınıfları

| # | Sınıf | # | Sınıf |
|---|---|---|---|
| 1 | 🪲 Aphids (Yaprak Biti) | 6 | 🕷️ Mites (Akarlar) |
| 2 | 🐛 Armyworm (Ordu Kurdu) | 7 | 🦟 Mosquito (Sivrisinek) |
| 3 | 🐞 Beetle (Böcek) | 8 | 🪱 Sawfly (Testere Sineği) |
| 4 | 🦟 Bollworm (Pamuk Kurdu) | 9 | 🐛 Stem Borer (Gövde Delici) |
| 5 | 🦗 Grasshopper (Çekirge) | | |

**Veri Artırma (Augmentation):** Eğitim verisi artırılmış (`pest_augmented`) veri seti kullanılmıştır. Test verisi ise orijinal (`pest/test`) görüntülerden oluşmaktadır.

---

## Model Mimarisi

Özel tasarım bir **Sequential CNN** kullanılmıştır. Model, dört kez tekrarlanan `Conv2D → BatchNormalization → MaxPooling2D` bloklarından oluşmakta; ardından tam bağlantılı katmanlar gelmektedir.

### Ağ Yapısı Görseli

<p align="center">
  <img src="e.PNG" alt="CNN Model Mimarisi" width="220"/>
</p>

<p align="center"><em>Şekil 1: Tasarlanan CNN modelinin katman diyagramı</em></p>

### Katman Detayları

```
Input (224 × 224 × 3)
        │
    Rescaling (1/255)
        │
  ┌─────────────────────┐
  │  Conv2D(32, 3×3, ReLU)   │
  │  BatchNormalization      │
  │  MaxPooling2D            │
  └─────────────────────┘
        │
  ┌─────────────────────┐
  │  Conv2D(64, 3×3, ReLU)   │
  │  BatchNormalization      │
  │  MaxPooling2D            │
  └─────────────────────┘
        │
  ┌─────────────────────┐
  │  Conv2D(128, 3×3, ReLU)  │
  │  BatchNormalization      │
  │  MaxPooling2D            │
  └─────────────────────┘
        │
  ┌─────────────────────┐
  │  Conv2D(256, 3×3, ReLU)  │
  │  BatchNormalization      │
  │  MaxPooling2D            │
  └─────────────────────┘
        │
      Flatten
        │
   Dense(256, ReLU)
        │
    Dropout(0.5)
        │
   Dense(9, Softmax)
        │
      Output
```

---

## Eğitim Süreci

| Parametre | Değer |
|---|---|
| Optimizer | **Adam** |
| Loss Fonksiyonu | Sparse Categorical Crossentropy |
| Batch Size | 32 |
| Max Epoch | 30 |
| Early Stopping | patience=5, monitor=val_loss |
| Model Checkpoint | En iyi val_accuracy kaydedildi |
| Veri Önbelleği | `tf.data` cache + prefetch (AUTOTUNE) |

**Eğitim Seyri:** Model Epoch 1'de %25.69 eğitim doğruluğundan başlayıp kademeli şekilde öğrenerek Epoch 20'de %94.01 test doğruluğuna ulaşmış ve EarlyStopping ile eğitim sonlandırılmıştır.

---

## Sonuçlar

### Bizim Modelimiz (Custom CNN)

| Metrik | Değer |
|---|---|
| **Test Loss** | 0.2255 |
| **Test Accuracy** | **%94.01** |
| **Macro Avg Precision** | 0.94 |
| **Macro Avg Recall** | 0.94 |
| **Macro Avg F1-Score** | 0.93 |
| **Weighted Avg F1-Score** | 0.94 |
| Optimizer | Adam |
| Epoch Sayısı | 30 (EarlyStopping) |

---

## Makale ile Karşılaştırma

Aşağıdaki tablo, makalede sunulan transfer öğrenme modellerinin sonuçlarını bizim custom CNN modelimizle karşılaştırmaktadır. Tüm makale modelleri **40 epoch** ile eğitilmiştir.

### Tam Karşılaştırma Tablosu

| Model | Optimizer | Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Precision | Recall | F1 Score |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Custom CNN (Bizim)** | Adam | 30 | 0.4256 | 0.8464 | **0.2255** | 0.9401 | **0.94** | **0.94** | **0.94** |
| EfficientNet-B1 | Adam | 40 | **0.0144** | **0.9957** | 0.0071 | **1.00** | **1.00** | **1.00** | **1.00** |
| EfficientNet-B1 | SGD | 40 | 0.2818 | 0.9180 | 0.8662 | 0.98 | 0.986 | 0.985 | 0.985 |
| EfficientNet-B1 | RMSprop | 40 | 0.0419 | 0.9872 | 0.0103 | **1.00** | **1.00** | **1.00** | **1.00** |
| Inception-V3 | Adam | 40 | 0.1450 | 0.9825 | 0.0152 | 0.969 | 0.9750 | 0.9730 | 0.9690 |
| Inception-V3 | SGD | 40 | 0.2987 | 0.9703 | 0.8796 | 0.9899 | 0.9852 | 0.9856 | 0.9859 |
| Inception-V3 | RMSprop | 40 | 0.2419 | 0.9722 | 0.1104 | 0.9899 | 0.9854 | 0.9897 | 0.9894 |
| ResNet101-V2 | Adam | 40 | 0.2997 | 0.9655 | 0.7751 | 0.9605 | 0.9560 | 0.9610 | 0.9630 |
| ResNet101-V2 | SGD | 40 | 0.1023 | 0.9890 | 0.0062 | 0.9890 | 0.9787 | 0.9897 | 0.9897 |
| ResNet101-V2 | RMSprop | 40 | 0.1242 | 0.9810 | 0.1030 | 0.9853 | 0.9874 | 0.9858 | 0.9858 |
| Inception-ResNet-V1 | Adam | 40 | 0.1456 | 0.9844 | 0.0089 | 0.9800 | 0.9972 | 0.9899 | 0.9890 |
| Inception-ResNet-V1 | SGD | 40 | 0.1256 | 0.9880 | 0.6909 | 0.9736 | 0.9789 | 0.9785 | 0.9856 |
| Inception-ResNet-V1 | RMSprop | 40 | 0.2389 | 0.9722 | 0.1103 | 0.9699 | 0.9788 | 0.9705 | 0.9689 |

### Görsel Karşılaştırma

#### Validation Accuracy (Model Başına En İyi Sonuç)

```
EfficientNet-B1  (Adam)    ████████████████████  1.0000  ← EN İYİ
EfficientNet-B1  (RMSprop) ████████████████████  1.0000  ← EN İYİ
EfficientNet-B1  (SGD)     ███████████████████▌  0.9800
Inception-V3     (RMSprop) ███████████████████▊  0.9899
Inception-V3     (SGD)     ███████████████████▊  0.9899
Inception-ResNet (Adam)    ███████████████████▌  0.9800
ResNet101-V2     (SGD)     ███████████████████▊  0.9890
ResNet101-V2     (RMSprop) ███████████████████▋  0.9853
ResNet101-V2     (Adam)    ███████████████████▏  0.9605
Inception-ResNet (SGD)     ███████████████████   0.9736
Inception-ResNet (RMSprop) ███████████████████   0.9699
Inception-V3     (Adam)    ██████████████████▊   0.9690
Custom CNN       (Adam)    ██████████████████▊   0.9401
```

#### F1 Score Karşılaştırması

```
EfficientNet-B1  (Adam)    ████████████████████  1.0000  ★ Şampiyon
EfficientNet-B1  (RMSprop) ████████████████████  1.0000  ★ Şampiyon
ResNet101-V2     (SGD)     ███████████████████▊  0.9897
Inception-V3     (RMSprop) ███████████████████▊  0.9894
Inception-ResNet (Adam)    ███████████████████▊  0.9890
EfficientNet-B1  (SGD)     ███████████████████▌  0.9850
Inception-ResNet (SGD)     ███████████████████▌  0.9856
ResNet101-V2     (RMSprop) ███████████████████▋  0.9858
Inception-V3     (SGD)     ███████████████████▌  0.9859
ResNet101-V2     (Adam)    ███████████████████▎  0.9630
Inception-ResNet (RMSprop) ███████████████████   0.9689
Inception-V3     (Adam)    ███████████████████   0.9690
Custom CNN       (Adam)    ██████████████████▊   0.9400  ← Bizim
```

---

## Sınıf Bazlı Performans

*Custom CNN modelimizin 9 sınıf üzerindeki detaylı sonuçları (384 test görüntüsü):*

| Sınıf | Precision | Recall | F1-Score | Support |
|---|:---:|:---:|:---:|:---:|
| Aphids | 0.94 | 1.00 | **0.97** | 44 |
| Armyworm | 0.95 | 0.81 | 0.88 | 43 |
| Beetle | 0.96 | 0.98 | **0.97** | 50 |
| Bollworm | 0.97 | 0.97 | **0.97** | 36 |
| Grasshopper | 0.94 | 1.00 | **0.97** | 46 |
| Mites | 0.98 | 0.95 | 0.96 | 42 |
| **Mosquito** | **1.00** | **1.00** | **1.00** | 50 |
| Sawfly | 0.81 | 0.92 | 0.86 | 37 |
| Stem Borer | 0.90 | 0.78 | 0.84 | 36 |
| **Macro Avg** | **0.94** | **0.94** | **0.93** | 384 |
| **Weighted Avg** | **0.94** | **0.94** | **0.94** | 384 |

> **Not:** Mosquito sınıfında mükemmel %100 doğruluk elde edilmiştir. En zor sınıflar Sawfly ve Stem Borer olmuştur.

---

## Bulgular ve Değerlendirme

### Güçlü Yönler

- **Sıfırdan tasarım:** Transfer öğrenmesi kullanılmadan, sıfırdan eğitilen bir CNN modeli ile **%94.01** gibi rekabetçi bir doğruluk elde edilmiştir.
- **Daha az epoch:** Makale modelleri 40 epoch kullanırken, bizim modelimiz **EarlyStopping ile 30 epoch'ta** yakınsadı.
- **Hafif mimari:** 4 konvolüsyon bloğundan oluşan sade mimari, büyük pre-trained modellere kıyasla çok daha az parametre içermektedir.

### Makale Modelleriyle Fark

| Karşılaştırma | Custom CNN | En İyi Makale Modeli |
|---|:---:|:---:|
| Val Accuracy | %94.01 | **%100.00** (EfficientNet-B1) |
| F1 Score | 0.94 | **1.00** (EfficientNet-B1) |
| Epoch | 30 | 40 |
| Yaklaşım | Sıfırdan eğitim | Transfer öğrenmesi |

> Transfer öğrenmesi modellerinin (özellikle EfficientNet-B1) üstün performansı, **ImageNet pre-training**'in bitki zararlısı sınıflandırmasında büyük avantaj sağladığını göstermektedir. Bununla birlikte, sıfırdan eğitilen basit CNN modelimiz %94 doğruluk ile **Inception-V3 Adam (%96.9)** ve **ResNet101-V2 Adam (%96.05)** konfigürasyonlarına oldukça yakın sonuç vermiştir.

---

## Gereksinimler

```txt
tensorflow >= 2.x
numpy
matplotlib
seaborn
scikit-learn
```

### Çalıştırma

```bash
# Google Colab üzerinde çalıştırın
# Google Drive'ı bağlayın ve aşağıdaki yapıyı oluşturun:
# /content/drive/MyDrive/pest_augmented/train/  (eğitim)
# /content/drive/MyDrive/pest/test/             (test)

# Notebook'u sırayla çalıştırın:
bocek.ipynb
```

---

## Proje Yapısı

```
veri_madenciliği/
│
├── bocek.ipynb          # Ana notebook (eğitim + değerlendirme)
├── e.PNG                # CNN model mimarisi görseli
├── README.md            # Bu dosya
├── best_model.h5        # En iyi checkpoint (eğitim sırasında kaydedilir)
└── final_model.h5       # Son model (eğitim sırasında kaydedilir)
```

---

<p align="center">
  <strong>Proje:</strong> Plant Insect Image Classification with Deep Learning<br>
  <strong>Yazar:</strong> HalilALPAK<br>
  <strong>Referans Makale:</strong> A comparative deep learning methodology for plant insect image classification: Assessment of CNN architectures and augmentation techniques
</p>
