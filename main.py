import logging
import os
import json
import numpy as np
from sklearn.decomposition import PCA

from aspects import metrics, PipelineError, ValidationError
from pipeline import IrisPCAPipeline


def setup_logging(path="outputs/pipeline.log"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    root = logging.getLogger("iris_pca"); root.setLevel(logging.DEBUG); root.handlers.clear()
    for h in (logging.StreamHandler(), logging.FileHandler(path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt); root.addHandler(h)
    return root


def run():
    log = setup_logging()
    p = IrisPCAPipeline(n_components=2)
    df = p.load_data()
    info = p.describe_data(df)
    log.info("Veri seti bilgisi: %s", json.dumps(info, ensure_ascii=False))

    X = df[p.feature_names].to_numpy(dtype=float)
    y = df["target"].to_numpy()
    X_std = p.preprocess(X)
    p.fit_pca(X_std)
    Z = p.transform_pca(X_std)
    p.plot_results(Z, y)
    p.save_report(Z, y)

    # Doğruluk kontrolü: elle yazılan PCA'yı scikit-learn ile karşılaştır
    sk = PCA(n_components=2).fit(X_std)
    ok = np.allclose(p.explained_ratio_[:2], sk.explained_variance_ratio_)
    log.info("Açıklanan varyans (PC1, PC2): %s | sklearn ile uyum: %s",
             np.round(p.explained_ratio_[:2], 4), ok)

    # Hata yönetimi gösterimi
    log.info("--- Hata senaryosu 1: NaN içeren veri ---")
    bad = X.copy(); bad[3, 1] = np.nan
    try:
        p.preprocess(bad)
    except ValidationError as e:
        log.warning("Beklenen doğrulama hatası yakalandı: %s", e)
    log.info("--- Hata senaryosu 2: geçersiz n_components ---")
    try:
        IrisPCAPipeline(n_components=10).fit_pca(X_std)
    except (PipelineError, ValidationError) as e:
        log.warning("Beklenen pipeline hatası yakalandı: %s", e)

    # Metrik raporu
    rows = metrics.summary()
    log.info("=== PERFORMANS METRİKLERİ ===")
    log.info("%-32s %5s %6s %9s %9s %9s %9s %10s", "metod", "çağrı", "hata", "toplam", "ort", "min", "max", "bellek(KB)")
    for r in rows:
        log.info("%-32s %5d %6d %9.3f %9.3f %9.3f %9.3f %10.1f", r["method"], r["calls"], r["errors"],
                 r["total_ms"], r["avg_ms"], r["min_ms"], r["max_ms"], r["peak_mem_kb"])
    with open("outputs/metrics.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    log.info("Özdeğerler: %s", np.round(p.eigenvalues_, 4))
    log.info("Tamamlandı. Çıktılar 'outputs/' klasöründe.")


if __name__ == "__main__":
    run()
