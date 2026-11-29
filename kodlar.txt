import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Tekrarlanabilirlik için sabit tohum (seed)
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================================================
# 1. Veri Setini Yükleme ve Temizleme (NaN Korumalı)
# =========================================================
print("Veri seti yükleniyor...")
df = pd.read_csv('diabetes_prediction_dataset.csv')

df['diabetes'] = pd.to_numeric(df['diabetes'], errors='coerce')
df = df.dropna(subset=['diabetes']).copy()

for col in ['gender', 'smoking_history']:
    if col in df.columns:
        df[col] = df[col].fillna('Unknown').astype(str)

num_cols = [c for c in df.columns if c not in ['gender', 'smoking_history', 'diabetes']]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(df[col].median())

print(f"Temizlenmiş Toplam Örnek Sayısı: {len(df)}\n")


# =========================================================
# 2. Model ve Metrik Yardımcı Fonksiyonları
# =========================================================
def build_model(input_size, activation_out='sigmoid', loss_fn='binary_crossentropy'):
    target_size = 2 if activation_out == 'softmax' else 1
    model = keras.Sequential([
        layers.Input(shape=(input_size,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(target_size, activation=activation_out)
    ])
    model.compile(
        optimizer='adam',
        loss=loss_fn,
        metrics=['accuracy']
    )
    return model


def evaluate_predictions(y_true, y_pred_probs):
    y_pred_binary = (y_pred_probs >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)
    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_probs)

    metrics = {
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'TP': int(tp),
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'F1': f1,
        'AUC': auc
    }
    return metrics, cm


def run_single_config(
    label,
    drop_first=True,
    use_kfold=False,
    use_scaler=True,
    activation_out='sigmoid',
    loss_fn='binary_crossentropy',
    epochs=10,
    batch_size=64
):
    print(f"  -> Hesaplanıyor: {label} ...")
    df_encoded = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=drop_first)
    X = df_encoded.drop(columns=['diabetes']).values.astype(np.float32)
    y = df_encoded['diabetes'].values.astype(np.float32)
    input_size = X.shape[1]

    if not use_kfold:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED, stratify=y
        )

        if use_scaler:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        y_train_fit = keras.utils.to_categorical(y_train, 2) if activation_out == 'softmax' else y_train

        tf.keras.backend.clear_session()
        tf.random.set_seed(SEED)
        model = build_model(input_size, activation_out=activation_out, loss_fn=loss_fn)
        model.fit(
            X_train, y_train_fit,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=0
        )

        if activation_out == 'softmax':
            y_pred_probs = model.predict(X_test, verbose=0)[:, 1]
        else:
            y_pred_probs = model.predict(X_test, verbose=0).flatten()

        metrics, cm = evaluate_predictions(y_test, y_pred_probs)
        metrics['Seçenek'] = label
        metrics['Öznitelik'] = input_size
        return metrics, cm

    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        all_y_true = []
        all_y_probs = []

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if use_scaler:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)

            y_train_fit = keras.utils.to_categorical(y_train, 2) if activation_out == 'softmax' else y_train

            tf.keras.backend.clear_session()
            tf.random.set_seed(SEED + fold)
            model = build_model(input_size, activation_out=activation_out, loss_fn=loss_fn)
            model.fit(
                X_train, y_train_fit,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.2,
                verbose=0
            )

            if activation_out == 'softmax':
                probs = model.predict(X_test, verbose=0)[:, 1]
            else:
                probs = model.predict(X_test, verbose=0).flatten()

            all_y_true.extend(y_test)
            all_y_probs.extend(probs)

        metrics, cm = evaluate_predictions(np.array(all_y_true), np.array(all_y_probs))
        metrics['Seçenek'] = label
        metrics['Öznitelik'] = input_size
        return metrics, cm


def plot_pair_comparison(title, filename, res_a, cm_a, res_b, cm_b):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Mevcut Seçenek Confusion Matrix
    disp_a = ConfusionMatrixDisplay(confusion_matrix=cm_a, display_labels=['Yok (0)', 'Var (1)'])
    disp_a.plot(ax=ax1, cmap='Blues', colorbar=False, values_format='d')
    ax1.set_title(f"CM: {res_a['Seçenek']}", fontsize=11, fontweight='bold')
    ax1.grid(False)

    # Panel 2: Yeni Seçenek Confusion Matrix
    disp_b = ConfusionMatrixDisplay(confusion_matrix=cm_b, display_labels=['Yok (0)', 'Var (1)'])
    disp_b.plot(ax=ax2, cmap='Oranges', colorbar=False, values_format='d')
    ax2.set_title(f"CM: {res_b['Seçenek']}", fontsize=11, fontweight='bold')
    ax2.grid(False)

    # Panel 3: Performans Metrikleri Karşılaştırması
    metric_names = ['Precision', 'Recall', 'Specificity', 'F1', 'AUC']
    vals_a = [res_a[m] for m in metric_names]
    vals_b = [res_b[m] for m in metric_names]

    x = np.arange(len(metric_names))
    width = 0.35

    rects1 = ax3.bar(x - width/2, vals_a, width, label=res_a['Seçenek'], color='#1f77b4')
    rects2 = ax3.bar(x + width/2, vals_b, width, label=res_b['Seçenek'], color='#ff7f0e')

    ax3.set_ylabel('Skor (0 - 1)')
    ax3.set_title('Metrik Karşılaştırması', fontsize=11, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(metric_names)
    ax3.set_ylim(0.4, 1.05)
    ax3.legend(loc='lower right', fontsize=9)
    ax3.grid(axis='y', linestyle='--', alpha=0.5)

    for rect in rects1:
        h = rect.get_height()
        ax3.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    for rect in rects2:
        h = rect.get_height()
        ax3.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()


# =========================================================
# 3. 5 Farklı Değişkenin Ayrı Ayrı Çalıştırılması
# =========================================================
# Baz model bir kez hesaplanır (Tablo 1, 2, 3, 4, 5'in referans satırı olarak kullanılır)
print("=== REFERANS (BAZ) MODEL HESAPLANIYOR ===")
base_res, base_cm = run_single_config(
    label="drop_first=True (Mevcut)",
    drop_first=True, use_kfold=False, use_scaler=True,
    activation_out='sigmoid', loss_fn='binary_crossentropy'
)

comparisons = [
    {
        'table_title': 'TABLO 1: Kategorik Kodlama Karşılaştırması (drop_first=True vs drop_first=False)',
        'filename': 'tablo1_encoding.png',
        'base_label': 'drop_first=True (Mevcut)',
        'alt_params': {
            'label': 'drop_first=False (Yeni)',
            'drop_first': False, 'use_kfold': False, 'use_scaler': True,
            'activation_out': 'sigmoid', 'loss_fn': 'binary_crossentropy'
        }
    },
    {
        'table_title': 'TABLO 2: Veri Bölme / Doğrulama Karşılaştırması (test_size=0.2 vs 5 K-Fold)',
        'filename': 'tablo2_kfold.png',
        'base_label': 'train_test_split (test_size=0.2)',
        'alt_params': {
            'label': '5 K-Fold Cross Validation',
            'drop_first': True, 'use_kfold': True, 'use_scaler': True,
            'activation_out': 'sigmoid', 'loss_fn': 'binary_crossentropy'
        }
    },
    {
        'table_title': 'TABLO 3: Özellik Ölçeklendirme Karşılaştırması (StandardScaler vs No Scaler)',
        'filename': 'tablo3_scaler.png',
        'base_label': 'StandardScaler (Mevcut)',
        'alt_params': {
            'label': 'No Scaler (Ölçeklendirme Yok)',
            'drop_first': True, 'use_kfold': False, 'use_scaler': False,
            'activation_out': 'sigmoid', 'loss_fn': 'binary_crossentropy'
        }
    },
    {
        'table_title': 'TABLO 4: Çıkış Katmanı Aktivasyon Karşılaştırması (Sigmoid vs Softmax)',
        'filename': 'tablo4_aktivasyon.png',
        'base_label': "activation='sigmoid' (Mevcut)",
        'alt_params': {
            'label': "activation='softmax' (Yeni)",
            'drop_first': True, 'use_kfold': False, 'use_scaler': True,
            'activation_out': 'softmax', 'loss_fn': 'categorical_crossentropy'
        }
    },
    {
        'table_title': "TABLO 5: Kayıp Fonksiyonu Karşılaştırması (binary_crossentropy vs MSE)",
        'filename': 'tablo5_loss.png',
        'base_label': "loss='binary_crossentropy' (Mevcut)",
        'alt_params': {
            'label': "loss='MSE' (Yeni)",
            'drop_first': True, 'use_kfold': False, 'use_scaler': True,
            'activation_out': 'sigmoid', 'loss_fn': 'mse'
        }
    }
]

cols_order = ['Seçenek', 'Öznitelik', 'TN', 'FP', 'FN', 'TP', 'Precision', 'Recall', 'Specificity', 'F1', 'AUC']
all_tables_export = []

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1200)

for comp in comparisons:
    print("\n" + "=" * 115)
    print(comp['table_title'])
    print("=" * 115)

    # Baz modelin kopyasını o tablonun etiketiyle hazırla
    row_base = base_res.copy()
    row_base['Seçenek'] = comp['base_label']

    # Alternatif seçeneği çalıştır
    row_alt, alt_cm = run_single_config(**comp['alt_params'])

    # 2 satırlık karşılaştırma tablosu oluştur ve yazdır
    df_table = pd.DataFrame([row_base, row_alt])[cols_order]
    print(df_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Grafik çiz ve PNG olarak kaydet
    plot_pair_comparison(
        title=comp['table_title'],
        filename=comp['filename'],
        res_a=row_base, cm_a=base_cm,
        res_b=row_alt, cm_b=alt_cm
    )

    # CSV kaydı için tablo başlığı bilgisiyle ekle
    df_export = df_table.copy()
    df_export.insert(0, 'Tablo', comp['table_title'].split(':')[0])
    all_tables_export.append(df_export)

# Tüm 5 tabloyu tek bir CSV'de birleştir
final_export_df = pd.concat(all_tables_export, ignore_index=True)
final_export_df.to_csv('odev2_5_tablo_sonuclari.csv', index=False, encoding='utf-8-sig')
print("\nTüm tablolar 'odev2_5_tablo_sonuclari.csv' ve 5 ayrı PNG dosyası olarak kaydedildi!")