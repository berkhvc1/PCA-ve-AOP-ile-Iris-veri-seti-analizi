"""İş mantığı: Iris yükleme, ön işleme, PCA (elle), görselleştirme.
Bu dosyada log / zamanlama / hata yönetimi kodu YOKTUR; hepsi aspects.py ile dışarıdan eklenir."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aspects import (ValidationError, weave, logging_aspect, timing_aspect,
                     metrics_aspect, validation_aspect, error_aspect)


class IrisPCAPipeline:
    def __init__(self, n_components=2, output_dir="outputs"):
        self.n_components = n_components
        self.output_dir = output_dir
        self.mean_ = self.std_ = None
        self.components_ = self.eigenvalues_ = self.explained_ratio_ = None

    # ---- Veri ----
    def load_data(self):
        iris = load_iris(as_frame=True)
        self.df = iris.frame
        self.feature_names = list(iris.feature_names)
        self.target_names = list(iris.target_names)
        return self.df

    def describe_data(self, df):
        info = {
            "örnek_sayısı": df.shape[0],
            "özellik_sayısı": len(self.feature_names),
            "özellikler": self.feature_names,
            "sınıflar": self.target_names,
            "sınıf_dağılımı": df["target"].value_counts().sort_index().to_dict(),
            "eksik_değer": int(df.isna().sum().sum()),
        }
        return info

    def preprocess(self, X):
        """Z-score standardizasyonu (ortalama 0, std 1)."""
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0, ddof=1)
        if (self.std_ == 0).any():
            raise ValidationError("Sıfır varyanslı özellik var.")
        return (X - self.mean_) / self.std_

    # ---- PCA (numpy ile sıfırdan) ----
    def fit_pca(self, X_std):
        if not 1 <= self.n_components <= X_std.shape[1]:
            raise ValidationError("n_components geçersiz.")
        cov = np.cov(X_std, rowvar=False)                 # 1) kovaryans matrisi
        eigvals, eigvecs = np.linalg.eigh(cov)            # 2) özdeğer/özvektör
        order = np.argsort(eigvals)[::-1]                 # 3) büyükten küçüğe sırala
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        # İşaret belirsizliğini gidermek için her bileşenin en büyük mutlak ögesi pozitif
        for i in range(eigvecs.shape[1]):
            if eigvecs[np.argmax(np.abs(eigvecs[:, i])), i] < 0:
                eigvecs[:, i] *= -1
        self.eigenvalues_ = eigvals
        self.explained_ratio_ = eigvals / eigvals.sum()
        self.components_ = eigvecs[:, :self.n_components]
        return self.components_

    def transform_pca(self, X_std):
        return X_std @ self.components_                   # 4) izdüşüm

    # ---- Görselleştirme ----
    def plot_results(self, Z, y):
        import os
        os.makedirs(self.output_dir, exist_ok=True)
        colors = ["tab:blue", "tab:orange", "tab:green"]

        fig, ax = plt.subplots(figsize=(7, 5))
        for i, name in enumerate(self.target_names):
            ax.scatter(Z[y == i, 0], Z[y == i, 1], c=colors[i], label=name, edgecolor="k", s=45)
        ax.set_xlabel(f"PC1 (%{self.explained_ratio_[0]*100:.1f})")
        ax.set_ylabel(f"PC2 (%{self.explained_ratio_[1]*100:.1f})")
        ax.set_title("Iris - PCA 2 Boyutlu İzdüşüm"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(f"{self.output_dir}/pca_scatter.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        k = len(self.explained_ratio_)
        ax.bar(range(1, k + 1), self.explained_ratio_ * 100, label="Bileşen")
        ax.plot(range(1, k + 1), np.cumsum(self.explained_ratio_) * 100, "ro-", label="Kümülatif")
        ax.set_xticks(range(1, k + 1)); ax.set_xlabel("Temel Bileşen"); ax.set_ylabel("Açıklanan Varyans (%)")
        ax.set_title("Scree Plot"); ax.legend(); fig.tight_layout()
        fig.savefig(f"{self.output_dir}/scree_plot.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        im = ax.imshow(self.components_.T, cmap="coolwarm", aspect="auto")
        ax.set_xticks(range(len(self.feature_names))); ax.set_xticklabels(self.feature_names, rotation=20)
        ax.set_yticks(range(self.n_components)); ax.set_yticklabels([f"PC{i+1}" for i in range(self.n_components)])
        fig.colorbar(im); ax.set_title("Bileşen Yükleri (Loadings)"); fig.tight_layout()
        fig.savefig(f"{self.output_dir}/loadings.png", dpi=150); plt.close(fig)
        return [f"{self.output_dir}/{n}.png" for n in ("pca_scatter", "scree_plot", "loadings")]

    def save_report(self, Z, y):
        import os
        os.makedirs(self.output_dir, exist_ok=True)
        out = pd.DataFrame(Z, columns=[f"PC{i+1}" for i in range(Z.shape[1])])
        out["target"] = y
        path = f"{self.output_dir}/pca_result.csv"
        out.to_csv(path, index=False)
        return path


# ---- AOP: aspect'ler sınıfa dışarıdan dokunur (weaving) ----
# Sıra dıştan içe: hata yakalama > log > süre > metrik > doğrulama
_CHAIN = [error_aspect, logging_aspect, timing_aspect, metrics_aspect]
weave(IrisPCAPipeline, "load_*", _CHAIN)
weave(IrisPCAPipeline, "describe_*", _CHAIN)
weave(IrisPCAPipeline, "preprocess", _CHAIN + [validation_aspect])
weave(IrisPCAPipeline, "fit_*", _CHAIN + [validation_aspect])
weave(IrisPCAPipeline, "transform_*", _CHAIN + [validation_aspect])
weave(IrisPCAPipeline, "plot_*", _CHAIN)
weave(IrisPCAPipeline, "save_*", _CHAIN)
