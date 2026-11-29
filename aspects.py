"""AOP (Aspect Oriented Programming) katmanı.

Python'da aspect'ler dekoratörler ile yazılır. `weave` fonksiyonu ise bir sınıfın
adı bir desene (pointcut) uyan tüm metodlarına aspect'leri dışarıdan "dokur";
böylece iş mantığı (PCA) içinde tek satır log/zamanlama kodu bulunmaz.

Aspect'ler:
  - timing_aspect      : metod çalışma süresi ölçümü
  - logging_aspect     : giriş / çıkış / argüman loglama
  - validation_aspect  : metod öncesi veri doğrulama
  - error_aspect       : hata yakalama, loglama ve özel istisnaya sarma
  - metrics_aspect     : çağrı sayısı, toplam/ort/min/max süre, bellek
"""
import fnmatch
import functools
import logging
import sys
import time
import tracemalloc
from collections import defaultdict

import numpy as np

logger = logging.getLogger("iris_pca")


class ValidationError(Exception):
    """Veri doğrulama hataları."""


class PipelineError(Exception):
    """Pipeline adımlarında oluşan sarmalanmış hatalar."""


# --------------------------------------------------------------------------
# Performans metriklerinin toplandığı merkezi kayıt
# --------------------------------------------------------------------------
class MetricsRegistry:
    def __init__(self):
        self._data = defaultdict(lambda: {"calls": 0, "errors": 0, "total": 0.0,
                                          "min": float("inf"), "max": 0.0,
                                          "peak_kb": 0.0})

    def record(self, name, duration, peak_kb, error=False):
        d = self._data[name]
        d["calls"] += 1
        d["errors"] += int(error)
        d["total"] += duration
        d["min"] = min(d["min"], duration)
        d["max"] = max(d["max"], duration)
        d["peak_kb"] = max(d["peak_kb"], peak_kb)

    def summary(self):
        rows = []
        for name, d in self._data.items():
            rows.append({"method": name, "calls": d["calls"], "errors": d["errors"],
                         "total_ms": d["total"] * 1000,
                         "avg_ms": d["total"] / d["calls"] * 1000,
                         "min_ms": d["min"] * 1000, "max_ms": d["max"] * 1000,
                         "peak_mem_kb": d["peak_kb"]})
        return rows

    def reset(self):
        self._data.clear()


metrics = MetricsRegistry()


# --------------------------------------------------------------------------
# Aspect'ler
# --------------------------------------------------------------------------
def logging_aspect(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        name = func.__qualname__
        logger.info("BAŞLADI  -> %s", name)
        result = func(*args, **kwargs)
        shape = getattr(result, "shape", None)
        logger.info("BİTTİ    <- %s%s", name, f" (çıktı shape={shape})" if shape else "")
        return result
    return wrapper


def timing_aspect(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            logger.info("SÜRE     :: %s = %.3f ms", func.__qualname__,
                        (time.perf_counter() - start) * 1000)
    return wrapper


def metrics_aspect(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        already = tracemalloc.is_tracing()
        if not already:
            tracemalloc.start()
        tracemalloc.reset_peak()
        start = time.perf_counter()
        error = False
        try:
            return func(*args, **kwargs)
        except Exception:
            error = True
            raise
        finally:
            duration = time.perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
            if not already:
                tracemalloc.stop()
            metrics.record(func.__qualname__, duration, peak / 1024, error)
    return wrapper


def validation_aspect(func):
    """Metoda giren her numpy dizisini kontrol eder: boş, NaN, Inf, sayısal olmayan."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        for a in list(args) + list(kwargs.values()):
            if isinstance(a, np.ndarray):
                if a.size == 0:
                    raise ValidationError("Boş veri dizisi.")
                if not np.issubdtype(a.dtype, np.number):
                    raise ValidationError(f"Sayısal olmayan veri tipi: {a.dtype}")
                if np.isnan(a).any():
                    raise ValidationError("Veride NaN (eksik) değer var.")
                if np.isinf(a).any():
                    raise ValidationError("Veride sonsuz (Inf) değer var.")
        logger.info("DOĞRULAMA :: %s girdileri geçerli", func.__qualname__)
        return func(*args, **kwargs)
    return wrapper


def error_aspect(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ValidationError:
            logger.error("DOĞRULAMA HATASI in %s: %s", func.__qualname__, sys.exc_info()[1])
            raise
        except Exception as exc:
            logger.error("HATA in %s: %s", func.__qualname__, exc, exc_info=True)
            raise PipelineError(f"{func.__qualname__} başarısız: {exc}") from exc
    return wrapper


# --------------------------------------------------------------------------
# Weaver: pointcut (isim deseni) -> aspect zinciri
# --------------------------------------------------------------------------
def weave(cls, pointcut, aspects):
    """`cls` içinde adı `pointcut` desenine (ör. 'load_*') uyan metodlara,
    `aspects` listesindeki aspect'leri soldan sağa (dıştan içe) uygular."""
    for name, attr in list(vars(cls).items()):
        if name.startswith("_") or not callable(attr):
            continue
        if fnmatch.fnmatch(name, pointcut):
            wrapped = attr
            for aspect in reversed(aspects):
                wrapped = aspect(wrapped)
            setattr(cls, name, wrapped)
    return cls
