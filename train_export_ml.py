#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LMH-Tomato-Planner v4.0 연동용 머신러닝 학습 및 예측 JSON(ml_pred.json) 내보내기 스크립트

지원 입력(HTML / Streamlit → Python):
  1) 다중 실측 파일 폴더(--calib-dir, 기본: data/calib_csv): .csv, .xlsx, .xls 자동 스캔·병합
  2) HTML [계획 저장(JSON)] / [캘리브레이션 프리셋 저장] / localStorage(LMH_TOMATO_PLANNER_V3_CALIB_STATE) JSON
  3) HTML [마스터플랜 CSV 다운로드] (토마토_마스터플랜_v3_*.csv)
  4) HTML [CSV 양식 받기] 실측 입력 CSV/Excel (토마토_실측데이터_입력양식.csv / .xlsx / .xls)
  5) 기상 관측 CSV (기상청 ASOS 일자료 EUC-KR/UTF-8 다중 지점 자동 분리 · Open-Meteo kWh→MJ 자동 변환)
  6) 기존 SQLite DB (smartfarm_yield_swing.db / weekly_yield_data) 및 원천 CSV (raw_yield_source.csv)

지원 출력(Python → public/simulator.html / Streamlit app.py):
  - Vite 정적 서빙 구조(public/ 디렉터리 존재 시)에서는 기본 'public/ml_pred.json'으로 저장되어
    public/simulator.html의 [ML JSON 불러오기](fetch("./ml_pred.json")) 및 Streamlit 임베디드 뷰와 즉시 연동됨
  - 단독 실행 환경(public/ 미존재 시)에서는 현재 경로 'ml_pred.json'으로 저장되며 --output으로 변경 가능
  - [JSON 파일 선택] 버튼으로도 수동 업로드 가능
    (week, week_no, start, date, y_pred, pred, yield, y_actual, orig_kg, adj_kg, k_total, dyn_lag, MAE/RMSE)
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    import pandas as pd  # type: ignore
except ImportError:
    pd = None  # type: ignore

try:
    from sklearn.ensemble import RandomForestRegressor as SklearnRandomForestRegressor  # type: ignore
except ImportError:
    SklearnRandomForestRegressor = None  # type: ignore

try:
    from sklearn.ensemble import HistGradientBoostingRegressor as SklearnHistGradientBoostingRegressor  # type: ignore
except ImportError:
    SklearnHistGradientBoostingRegressor = None  # type: ignore

try:
    import openpyxl  # type: ignore
except ImportError:
    openpyxl = None  # type: ignore

try:
    import xlrd  # type: ignore
except ImportError:
    xlrd = None  # type: ignore


# ==============================================================================
# 1. HTML(LMH-Tomato-Planner-v4.0)과 100% 동기화된 상수 · 기본 환경 프리셋
# ==============================================================================
SCHEMA_VERSION = "4.8.1"
SOURCE_APP = "YieldPrediction"
DAY_SEC = 86400
PYEONG_TO_M2 = 3.305785
DEFAULT_BASE_EFF = 8.0
PAR_FACTOR_DEFAULT = 2.08
DEFAULT_CALIB_DIR = "data/calib_csv"
DEFAULT_WEATHER_DIR = "data/weather"
DEFAULT_PLAN_DIR = "data/plan"
DEFAULT_TRAIN_STATE_FILE = "data/.ml_train_state.json"
DEFAULT_MODEL_REGISTRY_FILE = "yield_model_registry.json"
DEFAULT_COLD_START_STANDARDS_FILE = "cold_start_standards.csv"
SUPPORTED_CALIB_EXTS = (".csv", ".xlsx", ".xls")
DEFAULT_MODEL_CHOICE = "auto"
DEFAULT_SELECT_METRIC = "mae"
MIN_HGB_SAFE_SAMPLES = 6
SUPPORTED_MODEL_CHOICES = ("auto", "rf", "hgb")
SUPPORTED_SELECT_METRICS = ("mae", "rmse")

# 공통 연결 키(시간·구역) 표준 정의 (4.8.1)
COMMON_KEY_FIELDS: List[str] = [
    "zone_id",    # 구역/작기/지점 식별자 (미지정 시 Zone_A)
    "week_no",    # 작기/파일 기준 주차 (1~N)
    "timestamp",  # ISO 타임스탬프 (선택/연계용)
    "date",       # 표준 일자 (YYYY-MM-DD)
    "year",       # 연도 (YYYY)
    "month",      # 월 (1~12)
    "iso_week",   # ISO 연주차 (1~53)
]

# 4.6·4.8 마스터 핵심 변수 (st_ 1:1 쌍 대상 29개)
MASTER_46_48_VARS: List[str] = [
    "dli_daily",
    "cum_pn_8w",
    "cum_pn_daily",
    "co2_ppm",
    "co2_supply_daily",
    "t_mean",
    "stem_diameter",
    "leaf_count",
    "flower_count_truss",
    "fruit_load",
    "y_actual",
    "y_target",
    "grade_distribution",
    "brix_variance",
    "stem_elong_weekly",
    "ec_diff_feed_drain",
    "vwc",
    "truss_no",
    "flower_date",
    "pai_score",
    "w_avg",
    "y_pred_3_4w",
    "co2_drawdown_rate",
    "tr_index",
    "lagged_dli_7w",
    "lagged_temp_7w",
    "yield_swing_delta",
    "ma_3week",
    "swing_index",
]
ST_46_48_COLS: List[str] = [f"st_{v}" for v in MASTER_46_48_VARS]

# 데이터소스별 입력 변수(컬럼) 표준 순서
WEATHER_INPUT_COLS: List[str] = [
    "date", "year", "month", "iso_week", "station", "mj_out", "t_mean", "rh_mean",
]
PLAN_INPUT_COLS: List[str] = [
    "week_no", "date", "year", "month", "iso_week", "zone_id",
    "mj_out", "dyn_lag", "eff_w", "t_mean", "t_day", "t_night", "rh_mean", "co2_ppm",
]
CALIB_INPUT_COLS: List[str] = [
    "zone_id", "week_no", "date", "timestamp", "year", "month", "iso_week",
    "y_actual", "y_target", "w_avg",
    "mj_out", "t_mean", "t_day", "t_night", "dif", "rh_mean", "vpd_mean", "co2_ppm",
    "dli_daily", "nat_dli", "add_dli", "eff_w",
    "dyn_lag", "sink_part", "ss_ratio", "fruit_load",
    "ma_3week", "cum_pn_8w", "cum_pn_daily", "tr_index",
    "lagged_dli_7w", "lagged_temp_7w", "orig_kg_sim", "adj_kg_sim",
]

FEATURES = [
    "ma_3week",
    "dli_daily",
    "nat_dli",
    "add_dli",
    "mj_out",
    "eff_w",
    "t_day",
    "t_night",
    "t_mean",
    "dif",
    "rh_mean",
    "vpd_mean",
    "co2_ppm",
    "rtr",
    "k_vpd",
    "k_temp",
    "k_co2",
    "k_light",
    "k_total",
    "dyn_lag",
    "sink_part",
    "ss_ratio",
    "fruit_load",
    "adj_kg_sim",
    "orig_kg_sim",
    "cum_pn_8w",
    "cum_pn_daily",
    "tr_index",
    "w_avg",
    "lagged_dli_7w",
    "lagged_temp_7w",
]
TARGET = "y_actual"


def default_yield_model_registry() -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "source_app": SOURCE_APP,
        "target": TARGET,
        "common_join_keys": ["zone_id", "week_no", "timestamp", "date"],
        "features_order": list(FEATURES),
        "holdout_window": {
            "short_term_horizon_weeks": 4,
            "holdout_weeks": 4,
            "cv_strategy": "kfold",
            "cv_folds_small": 3,
            "cv_folds_standard": 5,
            "small_sample_cv_threshold": 10,
            "min_train_samples": 4,
            "min_hgb_safe_samples": MIN_HGB_SAFE_SAMPLES,
            "random_state": 42,
        },
        "selection_policy": {
            "default_model": DEFAULT_MODEL_CHOICE,
            "default_metric": DEFAULT_SELECT_METRIC,
            "supported_models": list(SUPPORTED_MODEL_CHOICES),
            "supported_metrics": list(SUPPORTED_SELECT_METRICS),
        },
        "hyperparameters": {
            "RandomForestRegressor": {
                "n_estimators": 200,
                "max_depth": 6,
                "min_samples_leaf_max": 2,
                "random_state": 42,
                "pure_py_fallback": {"n_estimators": 80, "max_depth": 5},
            },
            "HistGradientBoostingRegressor": {
                "min_safe_samples": MIN_HGB_SAFE_SAMPLES,
                "small_sample_threshold": 20,
                "small_sample": {
                    "max_iter": 60,
                    "learning_rate": 0.06,
                    "max_depth": 3,
                    "max_leaf_nodes": 7,
                    "min_samples_leaf_min": 2,
                    "min_samples_leaf_max": 5,
                    "l2_regularization": 2.0,
                    "max_bins_max": 64,
                    "early_stopping": False,
                },
                "standard": {
                    "max_iter": 120,
                    "learning_rate": 0.06,
                    "max_depth": 4,
                    "max_leaf_nodes": 15,
                    "min_samples_leaf_min": 3,
                    "min_samples_leaf_max": 10,
                    "l2_regularization": 1.0,
                    "max_bins_max": 128,
                    "early_stopping": False,
                },
                "random_state": 42,
            },
        },
        "master_variables_4_6_4_8": list(MASTER_46_48_VARS),
    }


def load_yield_model_registry(registry_path: Optional[str] = None) -> Dict[str, Any]:
    """yield_model_registry.json을 로드하고 누락 필드는 기본 규격으로 보완한다."""
    reg_default = default_yield_model_registry()
    cand_paths: List[Path] = []
    if registry_path:
        cand_paths.append(Path(registry_path))
    else:
        cand_paths.extend([Path(DEFAULT_MODEL_REGISTRY_FILE), Path("data") / DEFAULT_MODEL_REGISTRY_FILE])

    chosen: Optional[Path] = next((p for p in cand_paths if p.exists() and p.is_file()), None)
    if chosen is None:
        target_write = Path(registry_path) if registry_path else Path(DEFAULT_MODEL_REGISTRY_FILE)
        try:
            target_write.parent.mkdir(parents=True, exist_ok=True)
            target_write.write_text(json.dumps(reg_default, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        reg_default["_path"] = str(target_write)
        return reg_default

    try:
        loaded = json.loads(chosen.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            reg_default["_path"] = str(chosen)
            return reg_default
        merged = dict(reg_default)
        merged.update(loaded)
        if not isinstance(merged.get("features_order"), list) or not merged["features_order"]:
            merged["features_order"] = list(FEATURES)
        hw = dict(reg_default["holdout_window"])
        if isinstance(loaded.get("holdout_window"), dict):
            hw.update(loaded["holdout_window"])
        merged["holdout_window"] = hw
        hp = dict(reg_default["hyperparameters"])
        if isinstance(loaded.get("hyperparameters"), dict):
            for k, v in loaded["hyperparameters"].items():
                if isinstance(v, dict) and isinstance(hp.get(k), dict):
                    sub = dict(hp[k])
                    sub.update(v)
                    hp[k] = sub
                else:
                    hp[k] = v
        merged["hyperparameters"] = hp
        merged["_path"] = str(chosen)
        return merged
    except Exception:
        reg_default["_path"] = str(chosen)
        return reg_default


def _make_env_row(temp: float, dif: float, rh: float, co2: float) -> Dict[str, float]:
    t24 = round(temp, 1)
    d = round(dif, 1)
    return {
        "temp": t24,
        "tDay": round(t24 + d / 2.0, 1),
        "tNight": round(t24 - d / 2.0, 1),
        "rh": float(rh),
        "co2": float(co2),
    }


STANDARD_ENV_MONTHS: List[Dict[str, float]] = [
    _make_env_row(18.5, 4.0, 76, 650),
    _make_env_row(19.5, 4.5, 74, 700),
    _make_env_row(21.0, 5.0, 72, 750),
    _make_env_row(22.0, 5.0, 70, 750),
    _make_env_row(23.5, 5.0, 68, 650),
    _make_env_row(26.0, 5.5, 75, 450),
    _make_env_row(29.0, 5.0, 82, 400),
    _make_env_row(30.0, 5.0, 80, 400),
    _make_env_row(25.0, 5.0, 73, 550),
    _make_env_row(22.5, 4.5, 70, 700),
    _make_env_row(20.5, 4.5, 74, 700),
    _make_env_row(19.0, 4.0, 78, 650),
]

# 논산(기본 지점) 월별 평년 일사량(MJ/㎡/일) 폴백값
DEFAULT_MONTHLY_MJ = [
    8.6, 11.4, 14.8, 17.5, 19.6, 18.2, 14.9, 15.6, 13.7, 11.9, 8.7, 7.6
]

DEFAULT_CONFIG: Dict[str, Any] = {
    "target": 55.0,
    "area": 3305.8,
    "mass": 50.0,
    "fruitsPerTruss": 12.0,
    "plantDensity": 2.5,
    "trans": 70.0,
    "factor": PAR_FACTOR_DEFAULT,
    "ppfd": 120.0,
    "maxHours": 10.0,
    "ceiling": 26.0,
    "firstSetDays": 28,
    "cropLag": 45,
    "toppingDays": 50,
    "eff": DEFAULT_BASE_EFF,
    "start": "2027-01-01",
    "harvestEnd": "2027-12-31",
    "useSinkCurve": True,
    "useDynamicLag": True,
    "useCalibWeather": True,
}


# ==============================================================================
# 2. 유틸리티 함수 (날짜 · 숫자 변환 · 인코딩 자동 감지)
# ==============================================================================
def clamp(val: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, val))


def is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def to_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else default
    s = str(val).strip().replace(",", "")
    if not s or s in ("-", "—", "nan", "NaN", "null", "None"):
        return default
    try:
        f = float(s)
        return f if math.isfinite(f) else default
    except ValueError:
        return default


def parse_date(s: str) -> date:
    s_clean = str(s).strip().strip('"').strip("'")
    m = re.match(r"^(\d{4})[-./](\d{1,2})[-./](\d{1,2})(?:[T\s].*)?$", s_clean)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m2 = re.match(r"^(\d{4})(\d{2})(\d{2})$", s_clean)
    if m2:
        return date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
    m_kor = re.match(r"^(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일?", s_clean)
    if m_kor:
        return date(int(m_kor.group(1)), int(m_kor.group(2)), int(m_kor.group(3)))
    # 엑셀 날짜 일련번호(1900 기준, 1954~2119년 범위: 20000~80000) 안전 변환
    num_val = to_float(s_clean)
    if num_val is not None and 20000.0 <= num_val <= 80000.0:
        return date(1899, 12, 30) + timedelta(days=int(round(num_val)))
    raise ValueError(f"날짜 형식(YYYY-MM-DD)을 해석할 수 없습니다: {s}")


def normalize_weather_date(s: Any) -> Optional[str]:
    if s is None or isinstance(s, bool):
        return None
    if isinstance(s, datetime):
        return s.date().isoformat()
    if isinstance(s, date):
        return s.isoformat()
    if isinstance(s, (int, float)):
        if math.isfinite(float(s)) and 20000.0 <= float(s) <= 80000.0:
            return (date(1899, 12, 30) + timedelta(days=int(round(float(s))))).isoformat()
        if math.isfinite(float(s)) and float(s) >= 19000101 and float(s) <= 21991231 and float(s).is_integer():
            try:
                return parse_date(str(int(s))).isoformat()
            except ValueError:
                return None
        return None
    try:
        return parse_date(str(s)).isoformat()
    except ValueError:
        return None


def extract_time_keys(
    raw_date: Any = None,
    year: Optional[int] = None,
    month: Optional[int] = None,
    iso_week: Optional[int] = None,
    week_no: Optional[int] = None,
    default_start_date: Optional[str] = None,
) -> Dict[str, Optional[Any]]:
    """
    다양한 날짜·연/월/주차 입력을 공통 시간 키(date, year, month, iso_week, week_no)로 표준화한다.
    """
    d_norm = normalize_weather_date(raw_date)
    dt_obj: Optional[date] = parse_date(d_norm) if d_norm else None

    yr = int(year) if year is not None and 1900 <= int(year) <= 2199 else None
    mo = int(month) if month is not None and 1 <= int(month) <= 12 else None
    iw = int(iso_week) if iso_week is not None and 1 <= int(iso_week) <= 53 else None
    wn = int(week_no) if week_no is not None and int(week_no) >= 1 else None

    if dt_obj is None and yr is not None and iw is not None:
        try:
            dt_obj = date.fromisocalendar(yr, iw, 1)
        except ValueError:
            dt_obj = None
    if dt_obj is None and default_start_date and wn is not None:
        try:
            dt_obj = parse_date(default_start_date) + timedelta(days=(wn - 1) * 7)
        except ValueError:
            dt_obj = None
    if dt_obj is None and yr is not None and mo is not None:
        dt_obj = date(yr, mo, 1)

    if dt_obj is not None:
        iso_cal = dt_obj.isocalendar()
        return {
            "date": dt_obj.isoformat(),
            "year": dt_obj.year,
            "month": dt_obj.month,
            "iso_week": int(iso_cal[1]),
            "week_no": wn,
        }
    return {
        "date": None,
        "year": yr,
        "month": mo,
        "iso_week": iw,
        "week_no": wn,
    }


def normalize_zone_id(raw_zone: Any, default_zone: str = "Zone_A") -> str:
    """구역/작기 식별자 공백·빈값 정리 (미지정 시 default_zone 반환)"""
    if raw_zone is None:
        return default_zone
    s = re.sub(r"\s+", " ", str(raw_zone)).strip()
    if not s or s.lower() in ("none", "null", "nan", "-", "all", "전체", "auto", "자동"):
        return default_zone
    return s


def is_default_zone_label(zone_val: Optional[str]) -> bool:
    if not zone_val:
        return True
    return str(zone_val).strip().lower() in ("zone_a", "default", "전체", "all")


def zones_match(
    rec_zone: Optional[str],
    target_zone: Optional[str],
    allow_default_fallback: bool = True,
) -> bool:
    """공통 연결 키 zone_id 매칭 (대소문자/공백 무시 + 단일·기본 구역 폴백)"""
    rz = normalize_zone_id(rec_zone, "Zone_A").lower()
    tz = normalize_zone_id(target_zone, "Zone_A").lower()
    if rz == tz:
        return True
    if allow_default_fallback and (rz == "zone_a" or tz == "zone_a"):
        return True
    return False


def decode_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            text = raw.decode(enc)
            if text.startswith("\ufeff"):
                text = text[1:]
            return text
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").lstrip("\ufeff")


def plan_periods(start_str: str, harvest_end_str: str) -> List[Dict[str, Any]]:
    start_dt = parse_date(start_str)
    end_dt = parse_date(harvest_end_str)
    days = (end_dt - start_dt).days + 1
    if days < 1 or days > 731:
        raise ValueError(f"수확 종료일({harvest_end_str})은 정식일({start_str}) 이후 1~731일 이내여야 합니다.")
    n_weeks = math.ceil(days / 7)
    return [
        {
            "at": start_dt + timedelta(days=i * 7),
            "days": min(7, days - i * 7),
        }
        for i in range(n_weeks)
    ]


# ==============================================================================
# 3. HTML(calcPhysiology / calcDynamicLagFromLookup / computeWeekEff) 1:1 엔진
# ==============================================================================
def calc_physiology(
    temp: Optional[float],
    rh: Optional[float],
    co2: Optional[float],
    dif: Optional[float] = 4.5,
    dli: Optional[float] = 18.0,
) -> Dict[str, float]:
    """HTML calcPhysiology()와 수식·상수·클램프 100% 동일"""
    t = float(temp) if is_finite(temp) else 22.0
    rh_val = clamp(float(rh) if is_finite(rh) else 70.0, 5.0, 100.0)
    co2_val = max(150.0, float(co2) if is_finite(co2) else 400.0)
    dif_val = float(dif) if is_finite(dif) else 4.5
    dli_val = float(dli) if is_finite(dli) else 18.0

    # [1] Tetens SVP & VPD (kPa)
    svp = 0.61078 * math.exp((17.27 * t) / (t + 237.3))
    vpd = max(0.0, svp * (1.0 - rh_val / 100.0))

    # [2] VPD 양방향 가중치 (K_vpd)
    if vpd < 0.40:
        kvpd = max(0.50, 0.85 - (0.40 - vpd) * 0.90)
    elif vpd < 0.75:
        kvpd = 0.85 + 0.15 * ((vpd - 0.40) / 0.35)
    elif vpd <= 1.15:
        kvpd = 1.0 + 0.025 * max(0.0, 1.0 - abs(vpd - 0.95) / 0.20)
    else:
        kvpd = max(0.40, 1.0 - (vpd - 1.15) * 0.32)

    # [3] 온도 + DIF + RTR(적정온도 대비 밸런스)
    if t < 20.0:
        ktemp_base = max(0.45, 1.0 - (20.0 - t) * 0.045)
    elif t > 25.0:
        ktemp_base = max(0.40, 1.0 - (t - 25.0) * 0.055)
    else:
        ktemp_base = 1.0

    if dif_val < 2.0:
        kdif = max(0.92, 1.0 - (2.0 - dif_val) * 0.015)
    elif dif_val > 7.0:
        kdif = max(0.92, 1.0 - (dif_val - 7.0) * 0.015)
    else:
        kdif = 1.0

    t_opt = clamp(16.5 + 0.25 * dli_val, 17.5, 25.5)
    rtr = t_opt / max(10.0, t)
    if 0.90 <= rtr <= 1.10:
        krtr = 1.0 + 0.035 * max(0.0, 1.0 - abs(rtr - 1.0) / 0.10)
    else:
        dev = abs(rtr - 1.0) - 0.10
        krtr = max(0.82, 1.0 - dev * 0.35)

    ktemp = ktemp_base * kdif * krtr

    # [4] CO2 시비 효과 (K_co2)
    if co2_val <= 400.0:
        kco2 = max(0.68, 1.0 - (400.0 - co2_val) * 0.0012)
    else:
        kco2 = 1.0 + 0.14 * (1.0 - math.exp(-(co2_val - 400.0) / 340.0))

    # [5] 광포화 단일 보정 (K_light)
    klight = max(0.84, 1.0 - (dli_val - 26.0) * 0.007) if dli_val > 26.0 else 1.0

    # [6] 종합 생리 가중치 (K_total ∈ [0.35, 1.15])
    ktotal = clamp(kvpd * ktemp * kco2 * klight, 0.35, 1.15)
    return {
        "T": t,
        "RH": rh_val,
        "CO2": co2_val,
        "dif": dif_val,
        "dli": dli_val,
        "svp": svp,
        "vpd": vpd,
        "rtr": rtr,
        "kvpd": kvpd,
        "ktemp": ktemp,
        "kdif": kdif,
        "krtr": krtr,
        "kco2": kco2,
        "klight": klight,
        "ktotal": ktotal,
    }


def calc_dynamic_lag_from_lookup(
    set_dt: date,
    gdd_target: float,
    get_t24_fn: Callable[[date], float],
) -> int:
    """HTML calcDynamicLagFromLookup()와 동일: T_base=8.5°C 적산온도 기반 성숙일수(21~110일)"""
    accum = 0.0
    d = 0
    while d < 110:
        dt = set_dt + timedelta(days=d)
        t24 = get_t24_fn(dt)
        t_val = float(t24) if is_finite(t24) else 20.0
        daily_gdd = clamp(t_val - 8.5, 1.5, 28.5)
        accum += daily_gdd
        d += 1
        if accum >= gdd_target:
            break
    return int(clamp(d, 21, 110))


def compute_week_eff(
    base_eff: float,
    period_at: date,
    period_days: int,
    crop_start: date,
    profile: str = "flat",
    existing_eff: Optional[float] = None,
) -> float:
    """HTML computeWeekEff()와 동일: 정식 후 군락 LAI 램프업 또는 역산/고정 값"""
    eff0 = clamp(float(base_eff) if is_finite(base_eff) else DEFAULT_BASE_EFF, 0.1, 30.0)
    if profile == "calibrated" and is_finite(existing_eff):
        return round(float(existing_eff), 2)
    if profile in ("flat", "calibrated"):
        return round(eff0, 2)

    mid_at = period_at + timedelta(days=max(0, period_days - 1) // 2)
    days_after_plant = max(0.0, float((mid_at - crop_start).days))
    lai_factor = 0.55 + 0.45 * (1.0 - math.exp(-days_after_plant / 24.0))
    return clamp(round(eff0 * lai_factor, 2), 0.1, 30.0)


def simulate_masterplan(
    config: Dict[str, Any],
    week_rows: List[Dict[str, Any]],
    env_by_month: List[Dict[str, float]],
    obs_rows: Optional[List[Dict[str, Optional[float]]]] = None,
) -> Dict[str, Any]:
    """
    HTML calculateMasterplan()을 Python으로 100% 재현하여
    착과 주차(detail) 및 수확 주차(harvest) 물리·생리 시뮬레이션 결과와 ML 피처를 산출
    """
    c = {**DEFAULT_CONFIG, **config}
    start_dt = parse_date(str(c["start"]))
    harvest_end_dt = parse_date(str(c["harvestEnd"]))
    first_set_days = int(round(float(c["firstSetDays"])))
    crop_lag = int(round(float(c["cropLag"])))
    topping_days = int(round(float(c["toppingDays"])))

    first_set = start_dt + timedelta(days=first_set_days)
    topping_limit = min(
        harvest_end_dt - timedelta(days=topping_days),
        harvest_end_dt - timedelta(days=14),
    )
    if first_set > harvest_end_dt - timedelta(days=21):
        raise ValueError("수확 종료일이 너무 빠릅니다. 첫 개화일과 최소 성숙일수를 확보하세요.")

    periods = plan_periods(str(c["start"]), str(c["harvestEnd"]))
    if len(week_rows) != len(periods):
        raise ValueError(f"주별 행 수({len(week_rows)})가 재배 기간({len(periods)}주)과 일치하지 않습니다.")

    obs_list = obs_rows or []
    use_sink = c.get("useSinkCurve", True) is not False
    use_dyn_lag = c.get("useDynamicLag", True) is not False
    use_obs_weather = c.get("useCalibWeather", True) is not False

    gdd_target = 525.0 * (crop_lag / 45.0)
    fallback_eff = float(c["eff"]) if is_finite(c.get("eff")) and 0.1 <= float(c["eff"]) <= 30.0 else DEFAULT_BASE_EFF
    ppfd = float(c["ppfd"])
    max_hours = float(c["maxHours"])
    ceiling = float(c["ceiling"])
    factor = float(c["factor"])
    trans = float(c["trans"])
    target_yield = float(c["target"])
    mass_g = float(c["mass"])
    fruits_per_truss = float(c["fruitsPerTruss"])
    plant_density = float(c["plantDensity"])
    max_supp_dli = ppfd * max_hours * 0.0036

    def get_week_idx(dt: date) -> int:
        idx = (dt - start_dt).days // 7
        return max(0, min(len(periods) - 1, idx))

    def get_day_t24(dt: date) -> float:
        w_idx = get_week_idx(dt)
        if w_idx < len(obs_list):
            ob = obs_list[w_idx]
            if use_obs_weather and ob and is_finite(ob.get("obsT24")):
                return float(ob["obsT24"])
        m_idx = dt.month - 1
        em = env_by_month[m_idx] if 0 <= m_idx < len(env_by_month) else {}
        return float(em["temp"]) if is_finite(em.get("temp")) else 22.0

    def get_day_mj(dt: date, row_mj: float) -> float:
        w_idx = get_week_idx(dt)
        if w_idx < len(obs_list):
            ob = obs_list[w_idx]
            if use_obs_weather and ob and is_finite(ob.get("obsMj")):
                return float(ob["obsMj"])
        return float(row_mj)

    # 1차 패스: 일별 착과 가능일, 실외 일사, 자연 DLI, 동적 성숙일수(lag)
    pre_days: List[List[Dict[str, Any]]] = []
    first_harv_dt: Optional[date] = None
    detail: List[Dict[str, Any]] = []

    for i, p in enumerate(periods):
        r = week_rows[i]
        row_mj = clamp(float(r.get("mj", 12.0)), 0.0, 50.0)
        row_lag = int(clamp(round(float(r.get("lag", crop_lag))), 1, 180))
        week_eff = clamp(float(r["eff"]) if is_finite(r.get("eff")) else fallback_eff, 0.1, 30.0)
        week_eff_rate = week_eff / 1000.0

        mid_at = p["at"] + timedelta(days=p["days"] // 2)
        m_idx = mid_at.month - 1
        em = env_by_month[m_idx]
        week_t24 = get_day_t24(mid_at)
        t_day = float(em["tDay"]) if is_finite(em.get("tDay")) else round(week_t24 + 2.25, 1)
        t_night = float(em["tNight"]) if is_finite(em.get("tNight")) else round(week_t24 - 2.25, 1)
        week_dif = t_day - t_night
        eff_mj = get_day_mj(mid_at, row_mj)
        nat = eff_mj * factor * trans / 100.0
        q = min(nat, ceiling)

        eligible_recs: List[Dict[str, Any]] = []
        dyn_lag_sum = 0
        for j in range(p["days"]):
            dt = p["at"] + timedelta(days=j)
            if dt < first_set or dt > topping_limit:
                continue
            lag_days = calc_dynamic_lag_from_lookup(dt, gdd_target, get_day_t24) if use_dyn_lag else row_lag
            harv_dt = dt + timedelta(days=lag_days)
            if harv_dt <= harvest_end_dt:
                if first_harv_dt is None or harv_dt < first_harv_dt:
                    first_harv_dt = harv_dt
                eligible_recs.append({
                    "dt": dt,
                    "lagDays": lag_days,
                    "harvDt": harv_dt,
                    "weekIdx": i,
                    "monthIdx": dt.month - 1,
                })
                dyn_lag_sum += lag_days

        eligible_days = len(eligible_recs)
        if eligible_days > 0:
            dyn_lag = int(round(dyn_lag_sum / eligible_days))
        elif use_dyn_lag:
            dyn_lag = calc_dynamic_lag_from_lookup(mid_at, gdd_target, get_day_t24)
        else:
            dyn_lag = row_lag

        available = max(0.0, min(max_supp_dli, ceiling - nat)) if eligible_days > 0 else 0.0
        pre_days.append(eligible_recs)

        detail.append({
            "week": i + 1,
            "at": p["at"],
            "days": p["days"],
            "mj": row_mj,
            "effMj": eff_mj,
            "lag": row_lag,
            "eff": week_eff,
            "weekEffRate": week_eff_rate,
            "eligibleDays": eligible_days,
            "dynLag": dyn_lag,
            "nat": nat,
            "q": q,
            "available": available,
            "monthIdx": m_idx,
            "weekT24": week_t24,
            "weekTDay": t_day,
            "weekTNight": t_night,
            "weekDif": week_dif,
            "weekRh": float(em.get("rh", 70.0)),
            "weekCo2": float(em.get("co2", 550.0)),
            "eligibleStart": eligible_recs[0]["dt"] if eligible_days > 0 else p["at"],
        })

    # 2차 패스: 초기 1~3화방 Sink Partitioning 분배율 (0.30 -> 0.55 -> 0.80 -> 1.00)
    for i, r in enumerate(detail):
        recs = pre_days[i]
        sink_sum = 0.0
        for rec in recs:
            if not use_sink:
                sink_part = 1.0
            elif first_harv_dt is None:
                sink_part = 1.0
            else:
                h_offset = (rec["harvDt"] - first_harv_dt).days // 7
                if h_offset <= 0:
                    sink_part = 0.30
                elif h_offset == 1:
                    sink_part = 0.55
                elif h_offset == 2:
                    sink_part = 0.80
                else:
                    sink_part = 1.00
            rec["sinkPart"] = sink_part
            sink_sum += sink_part
        r["dayRecords"] = recs
        r["avgSinkPart"] = sink_sum / r["eligibleDays"] if r["eligibleDays"] > 0 else 1.0
        r["base"] = r["q"] * r["eligibleDays"] * r["weekEffRate"] * r["avgSinkPart"]

    # 3차 패스: 목표 수량 달성을 위한 필요 보광량 배분(이진 탐색)
    base_sum = sum(r["base"] for r in detail)
    max_sum = sum((r["q"] + r["available"]) * r["eligibleDays"] * r["weekEffRate"] * r["avgSinkPart"] for r in detail)
    goal = min(max(base_sum, target_yield), max_sum)

    lo, hi = 0.0, ceiling
    for _ in range(70):
        mid = (lo + hi) / 2.0
        kg_sum = sum(
            (r["q"] + min(r["available"], max(0.0, mid - r["q"]))) * r["eligibleDays"] * r["weekEffRate"] * r["avgSinkPart"]
            for r in detail
        )
        if kg_sum < goal:
            lo = mid
        else:
            hi = mid
    level = (lo + hi) / 2.0

    # 4차 패스: 생리 보정(K_total) & Source-Sink 부하율
    for r in detail:
        r["add"] = 0.0 if target_yield <= base_sum else min(r["available"], max(0.0, level - r["q"]))
        r["hours"] = r["add"] / (ppfd * 0.0036) if ppfd > 0 else 0.0
        r["totalDli"] = r["nat"] + r["add"]
        r["phys"] = calc_physiology(r["weekT24"], r["weekRh"], r["weekCo2"], dif=r["weekDif"], dli=r["q"] + r["add"])
        r["kg"] = (r["q"] + r["add"]) * r["eligibleDays"] * r["weekEffRate"] * r["avgSinkPart"]
        r["adjBase"] = r["base"] * r["phys"]["ktotal"]
        r["adjKg"] = r["kg"] * r["phys"]["ktotal"]
        r["deltaKg"] = r["adjKg"] - r["kg"]
        r["weekHours"] = r["hours"] * r["eligibleDays"]
        r["harvestAt"] = r["eligibleStart"] + timedelta(days=r["dynLag"])

        if r["eligibleDays"] > 0:
            source_grams = r["adjKg"] * 1000.0
            truss_per_week = clamp(0.95 + (r["weekT24"] - 20.0) * 0.035, 0.65, 1.25)
            sink_demand_grams = (
                fruits_per_truss * plant_density * truss_per_week * (r["eligibleDays"] / 7.0) * mass_g * r["avgSinkPart"]
            )
            r["ssRatio"] = source_grams / sink_demand_grams if sink_demand_grams > 0 else 1.0
            if r["ssRatio"] < 0.85:
                r["predMass"] = mass_g * max(0.55, math.pow(r["ssRatio"] / 0.85, 0.55))
            else:
                r["predMass"] = mass_g * min(1.12, 1.0 + (r["ssRatio"] - 0.85) * 0.10)
            r["trussPerWeek"] = truss_per_week
        else:
            r["ssRatio"] = 1.0
            r["predMass"] = mass_g
            r["trussPerWeek"] = 1.0

        for rec in r["dayRecords"]:
            m = rec["monthIdx"]
            em = env_by_month[m]
            t24_day = get_day_t24(rec["dt"])
            dif_day = (float(em["tDay"]) - float(em["tNight"])) if (is_finite(em.get("tDay")) and is_finite(em.get("tNight"))) else 4.5
            rec["physDay"] = calc_physiology(t24_day, em["rh"], em["co2"], dif=dif_day, dli=r["q"] + r["add"])

    # 수확 주차(harvest) 집계 + 착과->수확 기여 가중 평균 피처 산출
    harvest: List[Dict[str, Any]] = [
        {
            "week": hi + 1,
            "at": p["at"],
            "end": p["at"] + timedelta(days=p["days"] - 1),
            "days": p["days"],
            "origBase": 0.0,
            "origKg": 0.0,
            "adjKg": 0.0,
            "unitAdj": 0.0,
            "lagSum": 0.0,
            "sinkSum": 0.0,
            "massSum": 0.0,
            "dayCount": 0,
            "unitBySetWeek": {},
            "contribWeightSum": 0.0,
            "contribTotals": {
                "dli_daily": 0.0,
                "nat_dli": 0.0,
                "add_dli": 0.0,
                "mj_out": 0.0,
                "eff_w": 0.0,
                "t_day": 0.0,
                "t_night": 0.0,
                "t_mean": 0.0,
                "dif": 0.0,
                "rh_mean": 0.0,
                "vpd_mean": 0.0,
                "co2_ppm": 0.0,
                "rtr": 0.0,
                "k_vpd": 0.0,
                "k_temp": 0.0,
                "k_co2": 0.0,
                "k_light": 0.0,
                "k_total": 0.0,
                "ss_ratio": 0.0,
                "fruit_load": 0.0,
            },
        }
        for hi, p in enumerate(periods)
    ]

    for wi, r in enumerate(detail):
        for rec in r["dayRecords"]:
            idx = (rec["harvDt"] - start_dt).days // 7
            if 0 <= idx < len(harvest):
                phys_day = rec.get("physDay") or r["phys"]
                unit_day_adj = ((r["q"] + r["add"]) / 1000.0) * rec["sinkPart"] * phys_day["ktotal"]
                d_base = r["q"] * r["weekEffRate"] * rec["sinkPart"]
                d_kg = (r["q"] + r["add"]) * r["weekEffRate"] * rec["sinkPart"]
                h = harvest[idx]
                h["origBase"] += d_base
                h["origKg"] += d_kg
                h["adjKg"] += d_kg * phys_day["ktotal"]
                h["unitAdj"] += unit_day_adj
                h["lagSum"] += rec["lagDays"]
                h["sinkSum"] += rec["sinkPart"]
                h["massSum"] += r["predMass"]
                h["dayCount"] += 1
                h["unitBySetWeek"][wi] = h["unitBySetWeek"].get(wi, 0.0) + unit_day_adj

                w_contrib = max(d_kg, 1e-6)
                h["contribWeightSum"] += w_contrib
                ct = h["contribTotals"]
                ct["dli_daily"] += (r["q"] + r["add"]) * w_contrib
                ct["nat_dli"] += r["nat"] * w_contrib
                ct["add_dli"] += r["add"] * w_contrib
                ct["mj_out"] += r["effMj"] * w_contrib
                ct["eff_w"] += r["eff"] * w_contrib
                ct["t_day"] += r["weekTDay"] * w_contrib
                ct["t_night"] += r["weekTNight"] * w_contrib
                ct["t_mean"] += phys_day["T"] * w_contrib
                ct["dif"] += phys_day["dif"] * w_contrib
                ct["rh_mean"] += phys_day["RH"] * w_contrib
                ct["vpd_mean"] += phys_day["vpd"] * w_contrib
                ct["co2_ppm"] += phys_day["CO2"] * w_contrib
                ct["rtr"] += phys_day["rtr"] * w_contrib
                ct["k_vpd"] += phys_day["kvpd"] * w_contrib
                ct["k_temp"] += phys_day["ktemp"] * w_contrib
                ct["k_co2"] += phys_day["kco2"] * w_contrib
                ct["k_light"] += phys_day["klight"] * w_contrib
                ct["k_total"] += phys_day["ktotal"] * w_contrib
                ct["ss_ratio"] += r["ssRatio"] * w_contrib
                ct["fruit_load"] += (r["trussPerWeek"] * fruits_per_truss * plant_density * rec["sinkPart"]) * w_contrib

    for hi, h in enumerate(harvest):
        r_same = detail[hi]
        if h["dayCount"] > 0 and h["contribWeightSum"] > 0:
            w_sum = h["contribWeightSum"]
            h["avgLag"] = h["lagSum"] / h["dayCount"]
            h["avgSink"] = h["sinkSum"] / h["dayCount"]
            h["predMass"] = h["massSum"] / h["dayCount"]
            for k, v in h["contribTotals"].items():
                h[k] = v / w_sum
            h["co2_mean"] = h["co2_ppm"]
        else:
            p_same = r_same["phys"]
            h["avgLag"] = float(r_same["dynLag"])
            h["avgSink"] = float(r_same["avgSinkPart"])
            h["predMass"] = float(r_same["predMass"])
            h["dli_daily"] = float(r_same["q"] + r_same["add"])
            h["nat_dli"] = float(r_same["nat"])
            h["add_dli"] = float(r_same["add"])
            h["mj_out"] = float(r_same["effMj"])
            h["eff_w"] = float(r_same["eff"])
            h["t_day"] = float(r_same["weekTDay"])
            h["t_night"] = float(r_same["weekTNight"])
            h["t_mean"] = float(p_same["T"])
            h["dif"] = float(p_same["dif"])
            h["rh_mean"] = float(p_same["RH"])
            h["vpd_mean"] = float(p_same["vpd"])
            h["co2_ppm"] = float(p_same["CO2"])
            h["co2_mean"] = float(p_same["CO2"])
            h["rtr"] = float(p_same["rtr"])
            h["k_vpd"] = float(p_same["kvpd"])
            h["k_temp"] = float(p_same["ktemp"])
            h["k_co2"] = float(p_same["kco2"])
            h["k_light"] = float(p_same["klight"])
            h["k_total"] = float(p_same["ktotal"])
            h["ss_ratio"] = float(r_same["ssRatio"])
            h["fruit_load"] = float(r_same["trussPerWeek"] * fruits_per_truss * plant_density * r_same["avgSinkPart"])

    return {
        "config": c,
        "detail": detail,
        "harvest": harvest,
        "first_harv_dt": first_harv_dt,
    }


# ==============================================================================
# 4. 기상 관측 CSV 파서 (기상청 ASOS · Open-Meteo 자동 인식 및 다중 지점 분리)
# ==============================================================================
def load_weather_csv(path: Path) -> Dict[str, Dict[str, Any]]:
    """
    HTML의 parseWeatherCsvText()와 동일한 규격으로 기상 관측 CSV 파싱.
    - Open-Meteo: 상단 latitude/longitude 메타데이터 스킵, kWh -> MJ(*3.6) 자동 변환
    - 기상청 ASOS 일자료: 지점명별 자동 분리, UTF-8 / EUC-KR / CP949 자동 디코딩
    """
    text = decode_text_auto(path)
    lines = text.splitlines()
    meta_lat: Optional[float] = None
    meta_lon: Optional[float] = None
    header_idx = -1
    cols: Optional[Dict[str, Any]] = None

    for i in range(min(len(lines), 40)):
        raw_line = lines[i].strip()
        if not raw_line:
            continue
        cells = next(csv.reader([raw_line]))
        low = [c.lower().replace(" ", "") for c in cells]

        if "latitude" in low and "longitude" in low and i + 1 < len(lines):
            next_cells = next(csv.reader([lines[i + 1].strip()]))
            la = to_float(next_cells[low.index("latitude")]) if low.index("latitude") < len(next_cells) else None
            lo = to_float(next_cells[low.index("longitude")]) if low.index("longitude") < len(next_cells) else None
            if la is not None and lo is not None:
                meta_lat, meta_lon = la, lo
            continue

        def find_col(pred: Callable[[str, str], bool]) -> int:
            for idx, c in enumerate(cells):
                if pred(c.strip(), low[idx]):
                    return idx
            return -1

        date_idx = find_col(lambda c, l: l in ("time", "date", "날짜", "일자", "관측일") or c == "일시" or l.startswith("일시("))
        mj_idx = find_col(lambda c, l: "shortwave_radiation_sum" in l or "일사량" in c or "radiation_sum" in l or l in ("mj", "mj_out", "rad_mj"))
        if date_idx >= 0 and mj_idx >= 0:
            station_name_idx = find_col(lambda c, l: c == "지점명" or "지점명" in l or l == "station_name")
            station_code_idx = find_col(lambda c, l: c in ("지점", "지점번호") or l == "station")
            temp_idx = find_col(lambda c, l: "temperature_2m_mean" in l or "평균기온" in c or l in ("t_mean", "t24", "temp", "temperature") or ("기온" in c and "최고" not in c and "최저" not in c))
            rh_idx = find_col(lambda c, l: "relative_humidity_2m_mean" in l or "평균상대습도" in c or "평균 상대습도" in c or "상대습도" in c or l in ("rh", "rh_mean", "humidity"))
            mj_header = cells[mj_idx]
            is_kwh = bool(re.search(r"kwh", mj_header, re.IGNORECASE))
            is_open_meteo = any("shortwave_radiation_sum" in l or l == "time" for l in low)
            header_idx = i
            cols = {
                "date_idx": date_idx,
                "mj_idx": mj_idx,
                "station_name_idx": station_name_idx,
                "station_code_idx": station_code_idx,
                "temp_idx": temp_idx,
                "rh_idx": rh_idx,
                "is_kwh": is_kwh,
                "is_open_meteo": is_open_meteo,
            }
            break

    if header_idx < 0 or cols is None:
        raise ValueError(f"[{path.name}] Open-Meteo 또는 기상청 ASOS 일자료 헤더를 찾지 못했습니다.")

    buckets: Dict[str, Dict[str, Any]] = {}
    raw_base = re.sub(r"\.(csv|txt)$", "", path.name, flags=re.IGNORECASE).strip() or "관측기상"
    short_om_base = re.sub(r"_?open-meteo-.*$", "", raw_base, flags=re.IGNORECASE).strip() or raw_base

    reader = csv.reader(lines[header_idx + 1 :])
    for cells in reader:
        if not cells or cols["date_idx"] >= len(cells):
            continue
        d_str = normalize_weather_date(cells[cols["date_idx"]])
        if not d_str:
            continue

        station_key = "__single__"
        station_label = short_om_base
        if not cols["is_open_meteo"] and (cols["station_name_idx"] >= 0 or cols["station_code_idx"] >= 0):
            s_name = cells[cols["station_name_idx"]].strip() if 0 <= cols["station_name_idx"] < len(cells) else ""
            s_code = cells[cols["station_code_idx"]].strip() if 0 <= cols["station_code_idx"] < len(cells) else ""
            station_label = s_name or (f"지점 {s_code}" if s_code else raw_base)
            station_key = station_label

        if station_key not in buckets:
            buckets[station_key] = {
                "station_label": station_label,
                "daily": {},
                "dailyTemp": {},
                "dailyRh": {},
                "t_sum": [0.0] * 12,
                "t_cnt": [0] * 12,
                "rh_sum": [0.0] * 12,
                "rh_cnt": [0] * 12,
                "min_date": None,
                "max_date": None,
            }
        b = buckets[station_key]
        if b["min_date"] is None or d_str < b["min_date"]:
            b["min_date"] = d_str
        if b["max_date"] is None or d_str > b["max_date"]:
            b["max_date"] = d_str

        m_idx = int(d_str[5:7]) - 1
        if cols["mj_idx"] < len(cells):
            mj_val = to_float(cells[cols["mj_idx"]])
            if mj_val is not None and mj_val >= 0:
                if cols["is_kwh"]:
                    mj_val *= 3.6
                b["daily"][d_str] = round(mj_val, 3)

        if 0 <= cols["temp_idx"] < len(cells):
            tv = to_float(cells[cols["temp_idx"]])
            if tv is not None and -40.0 <= tv <= 60.0 and 0 <= m_idx < 12:
                b["dailyTemp"][d_str] = round(tv, 2)
                b["t_sum"][m_idx] += tv
                b["t_cnt"][m_idx] += 1

        if 0 <= cols["rh_idx"] < len(cells):
            hv = to_float(cells[cols["rh_idx"]])
            if hv is not None and 0.0 <= hv <= 100.0 and 0 <= m_idx < 12:
                b["dailyRh"][d_str] = round(hv, 1)
                b["rh_sum"][m_idx] += hv
                b["rh_cnt"][m_idx] += 1

    datasets: Dict[str, Dict[str, Any]] = {}
    for b in buckets.values():
        if not b["daily"]:
            continue
        hydrated = hydrate_custom_city({
            "id": b["station_label"],
            "name": b["station_label"],
            "stationName": b["station_label"],
            "sourceType": "Open-Meteo 실측" if cols["is_open_meteo"] else "기상청 ASOS 실측",
            "lat": meta_lat,
            "lon": meta_lon,
            "daily": b["daily"],
            "dailyTemp": b["dailyTemp"],
            "dailyRh": b["dailyRh"],
            "minDate": b["min_date"],
            "maxDate": b["max_date"],
            "monthlyTemp": [round(b["t_sum"][i] / b["t_cnt"][i], 1) if b["t_cnt"][i] > 0 else None for i in range(12)],
            "monthlyRh": [round(b["rh_sum"][i] / b["rh_cnt"][i], 1) if b["rh_cnt"][i] > 0 else None for i in range(12)],
        })
        if hydrated:
            datasets[b["station_label"]] = hydrated

    if not datasets:
        raise ValueError(f"[{path.name}] 유효한 일사량(MJ/㎡) 행을 찾지 못했습니다.")
    return datasets


def hydrate_custom_city(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    daily_raw = raw.get("daily")
    if not isinstance(daily_raw, dict):
        return None
    cal_sum: Dict[str, float] = {}
    cal_cnt: Dict[str, int] = {}
    m_sum = [0.0] * 12
    m_cnt = [0] * 12
    clean_daily: Dict[str, float] = {}
    total_sum = 0.0
    total_cnt = 0

    for d_str, val in daily_raw.items():
        mj = to_float(val)
        if mj is None or mj < 0 or not re.match(r"^\d{4}-\d{2}-\d{2}$", str(d_str)):
            continue
        clean_daily[str(d_str)] = mj
        mmdd = str(d_str)[5:]
        m_idx = int(str(d_str)[5:7]) - 1
        cal_sum[mmdd] = cal_sum.get(mmdd, 0.0) + mj
        cal_cnt[mmdd] = cal_cnt.get(mmdd, 0) + 1
        if 0 <= m_idx < 12:
            m_sum[m_idx] += mj
            m_cnt[m_idx] += 1
        total_sum += mj
        total_cnt += 1

    if total_cnt == 0:
        return None

    clean_daily_temp: Dict[str, float] = {}
    cal_t_sum: Dict[str, float] = {}
    cal_t_cnt: Dict[str, int] = {}
    raw_daily_temp = raw.get("dailyTemp")
    if isinstance(raw_daily_temp, dict):
        for d_str, val in raw_daily_temp.items():
            tv = to_float(val)
            if tv is not None and re.match(r"^\d{4}-\d{2}-\d{2}$", str(d_str)):
                clean_daily_temp[str(d_str)] = tv
                mmdd = str(d_str)[5:]
                cal_t_sum[mmdd] = cal_t_sum.get(mmdd, 0.0) + tv
                cal_t_cnt[mmdd] = cal_t_cnt.get(mmdd, 0) + 1

    clean_daily_rh: Dict[str, float] = {}
    cal_rh_sum: Dict[str, float] = {}
    cal_rh_cnt: Dict[str, int] = {}
    raw_daily_rh = raw.get("dailyRh")
    if isinstance(raw_daily_rh, dict):
        for d_str, val in raw_daily_rh.items():
            hv = to_float(val)
            if hv is not None and 0.0 <= hv <= 100.0 and re.match(r"^\d{4}-\d{2}-\d{2}$", str(d_str)):
                clean_daily_rh[str(d_str)] = hv
                mmdd = str(d_str)[5:]
                cal_rh_sum[mmdd] = cal_rh_sum.get(mmdd, 0.0) + hv
                cal_rh_cnt[mmdd] = cal_rh_cnt.get(mmdd, 0) + 1

    sorted_dates = sorted(clean_daily.keys())
    overall_avg = total_sum / total_cnt
    cal_fallback = {k: round(cal_sum[k] / cal_cnt[k], 3) for k in cal_sum}
    cal_temp_fallback = {k: round(cal_t_sum[k] / cal_t_cnt[k], 2) for k in cal_t_sum}
    cal_rh_fallback = {k: round(cal_rh_sum[k] / cal_rh_cnt[k], 1) for k in cal_rh_sum}
    monthly = [
        round(m_sum[i] / m_cnt[i], 3) if m_cnt[i] > 0 else round(overall_avg, 3)
        for i in range(12)
    ]

    iso_mj_sum: Dict[str, float] = {}
    iso_mj_cnt: Dict[str, int] = {}
    for d_str, mj in clean_daily.items():
        ic = parse_date(d_str).isocalendar()
        yk = f"{ic[0]}-W{ic[1]:02d}"
        iso_mj_sum[yk] = iso_mj_sum.get(yk, 0.0) + mj
        iso_mj_cnt[yk] = iso_mj_cnt.get(yk, 0) + 1
    iso_t_sum: Dict[str, float] = {}
    iso_t_cnt: Dict[str, int] = {}
    for d_str, tv in clean_daily_temp.items():
        ic = parse_date(d_str).isocalendar()
        yk = f"{ic[0]}-W{ic[1]:02d}"
        iso_t_sum[yk] = iso_t_sum.get(yk, 0.0) + tv
        iso_t_cnt[yk] = iso_t_cnt.get(yk, 0) + 1
    iso_rh_sum: Dict[str, float] = {}
    iso_rh_cnt: Dict[str, int] = {}
    for d_str, hv in clean_daily_rh.items():
        ic = parse_date(d_str).isocalendar()
        yk = f"{ic[0]}-W{ic[1]:02d}"
        iso_rh_sum[yk] = iso_rh_sum.get(yk, 0.0) + hv
        iso_rh_cnt[yk] = iso_rh_cnt.get(yk, 0) + 1

    return {
        "id": str(raw.get("id", "custom")),
        "name": str(raw.get("name") or raw.get("stationName") or raw.get("id", "custom")),
        "sourceType": str(raw.get("sourceType") or "관측 기상"),
        "dateRange": [sorted_dates[0], sorted_dates[-1]],
        "dailyDays": len(clean_daily),
        "daily": clean_daily,
        "dailyTemp": clean_daily_temp,
        "dailyRh": clean_daily_rh,
        "isoWeekly": {k: round(iso_mj_sum[k] / iso_mj_cnt[k], 3) for k in iso_mj_sum},
        "isoWeeklyTemp": {k: round(iso_t_sum[k] / iso_t_cnt[k], 2) for k in iso_t_sum},
        "isoWeeklyRh": {k: round(iso_rh_sum[k] / iso_rh_cnt[k], 1) for k in iso_rh_sum},
        "calFallback": cal_fallback,
        "calTempFallback": cal_temp_fallback,
        "calRhFallback": cal_rh_fallback,
        "overallAvg": round(overall_avg, 3),
        "monthly": monthly,
        "monthlyTemp": raw.get("monthlyTemp") or [None] * 12,
        "monthlyRh": raw.get("monthlyRh") or [None] * 12,
    }


def apply_weather_dataset_to_plan(
    ds: Dict[str, Any],
    config: Dict[str, Any],
    week_rows: List[Dict[str, Any]],
    match_stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """기상 관측 DB(원시 date 1:1 매칭 -> MM-DD 평년 평균 -> 월평균 폴백)를 주별 행의 mj에 반영"""
    periods = plan_periods(str(config["start"]), str(config["harvestEnd"]))
    out_rows = [dict(r) for r in week_rows]
    exact_days = 0
    mmdd_days = 0
    monthly_days = 0
    matched_weeks = 0

    for idx, p in enumerate(periods):
        if idx >= len(out_rows):
            break
        mj_sum = 0.0
        wk_matched = False
        for j in range(p["days"]):
            dt = p["at"] + timedelta(days=j)
            d_str = dt.isoformat()
            if d_str in ds["daily"]:
                mj_val = ds["daily"][d_str]
                exact_days += 1
                wk_matched = True
            elif d_str[5:] in ds["calFallback"]:
                mj_val = ds["calFallback"][d_str[5:]]
                mmdd_days += 1
                wk_matched = True
            else:
                mj_val = ds["monthly"][dt.month - 1]
                monthly_days += 1
            mj_sum += mj_val
        if wk_matched:
            matched_weeks += 1
        out_rows[idx]["mj"] = round(mj_sum / p["days"], 3)

    if match_stats is not None:
        match_stats.update({
            "station": ds.get("name", "-"),
            "source_type": ds.get("sourceType", "기상 CSV"),
            "date_range": ds.get("dateRange", []),
            "daily_days": ds.get("dailyDays", len(ds.get("daily") or {})),
            "exact_date_matches": exact_days,
            "mmdd_fallback_matches": mmdd_days,
            "monthly_fallback_matches": monthly_days,
            "matched_weeks": matched_weeks,
            "total_weeks": len(periods),
        })
    return out_rows


# ==============================================================================
# 5. HTML 내보내기 파일 로더 (Plan JSON / localStorage / 마스터플랜 CSV / 실측 CSV)
# ==============================================================================
def _normalize_env_months(raw_env: Any) -> List[Dict[str, float]]:
    if not isinstance(raw_env, list) or len(raw_env) != 12:
        return [dict(x) for x in STANDARD_ENV_MONTHS]
    out: List[Dict[str, float]] = []
    for i, item in enumerate(raw_env):
        fb = STANDARD_ENV_MONTHS[i]
        if not isinstance(item, dict):
            out.append(dict(fb))
            continue
        t24 = to_float(item.get("temp"), fb["temp"]) or fb["temp"]
        t_day = to_float(item.get("tDay"), round(t24 + 2.25, 1)) or round(t24 + 2.25, 1)
        t_night = to_float(item.get("tNight"), round(t24 - 2.25, 1)) or round(t24 - 2.25, 1)
        rh = to_float(item.get("rh"), fb["rh"]) or fb["rh"]
        co2 = to_float(item.get("co2"), fb["co2"]) or fb["co2"]
        out.append({"temp": t24, "tDay": t_day, "tNight": t_night, "rh": rh, "co2": co2})
    return out


def _normalize_calib_rows(raw_calib: Any, n_weeks: int) -> List[Dict[str, Optional[float]]]:
    rows_out: List[Dict[str, Optional[float]]] = []
    src = raw_calib if isinstance(raw_calib, list) else []
    for i in range(n_weeks):
        item = src[i] if i < len(src) and isinstance(src[i], dict) else {}
        rows_out.append({
            "obsKg": to_float(item.get("obsKg")),
            "obsMass": to_float(item.get("obsMass")),
            "obsMj": to_float(item.get("obsMj")),
            "obsT24": to_float(item.get("obsT24")),
        })
    return rows_out


def load_html_plan_json(
    path: Path,
    weather_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    HTML [계획 저장(JSON)] / [캘리브레이션 프리셋 저장] 또는
    localStorage["LMH_TOMATO_PLANNER_V3_CALIB_STATE"] JSON 파싱
    """
    raw = json.loads(decode_text_auto(path))
    if not isinstance(raw, dict):
        raise ValueError(f"[{path.name}] 올바른 JSON 객체가 아닙니다.")

    # 래퍼 형태({ state: ..., weatherDb: ... }) 지원
    weather_db_items: Dict[str, Any] = {}
    if isinstance(raw.get("weatherDb"), dict):
        wb = raw["weatherDb"]
        weather_db_items = wb.get("items", wb) if isinstance(wb.get("items", wb), dict) else {}
    if "state" in raw and isinstance(raw["state"], dict):
        raw = raw["state"]

    if weather_db_path and weather_db_path.exists():
        wb_raw = json.loads(decode_text_auto(weather_db_path))
        if isinstance(wb_raw, dict):
            weather_db_items.update(wb_raw.get("items", wb_raw) if isinstance(wb_raw.get("items", wb_raw), dict) else {})

    active = raw.get("active") if isinstance(raw.get("active"), dict) else {}
    cfg_raw = raw.get("config") if isinstance(raw.get("config"), dict) else {}
    config = {**DEFAULT_CONFIG, **cfg_raw}
    if active.get("start") and not cfg_raw.get("start"):
        config["start"] = active["start"]
    if active.get("harvestEnd") and not cfg_raw.get("harvestEnd"):
        config["harvestEnd"] = active["harvestEnd"]
    for flag in ("useSinkCurve", "useDynamicLag", "useCalibWeather"):
        if flag in active and flag not in cfg_raw:
            config[flag] = bool(active[flag])

    periods = plan_periods(str(config["start"]), str(config["harvestEnd"]))
    env_months = _normalize_env_months(raw.get("envMonths"))

    eff_profile = str(active.get("effProfile") or "flat")
    crop_start_dt = parse_date(str(config["start"]))
    base_eff = float(config.get("eff") or DEFAULT_BASE_EFF)
    crop_lag = int(round(float(config.get("cropLag") or 45)))

    raw_rows = raw.get("rows")
    week_rows: List[Dict[str, Any]] = []
    if isinstance(raw_rows, list) and len(raw_rows) == len(periods):
        for i, rr in enumerate(raw_rows):
            rr = rr if isinstance(rr, dict) else {}
            p = periods[i]
            eff_val = to_float(rr.get("eff"))
            if eff_val is None:
                eff_val = compute_week_eff(base_eff, p["at"], p["days"], crop_start_dt, eff_profile)
            week_rows.append({
                "mj": clamp(to_float(rr.get("mj"), DEFAULT_MONTHLY_MJ[p["at"].month - 1]) or 12.0, 0.0, 50.0),
                "lag": int(clamp(round(to_float(rr.get("lag"), crop_lag) or crop_lag), 1, 180)),
                "eff": clamp(eff_val, 0.1, 30.0),
            })
    else:
        months_dli = raw.get("monthsDli") if isinstance(raw.get("monthsDli"), list) and len(raw.get("monthsDli")) == 12 else DEFAULT_MONTHLY_MJ
        for i, p in enumerate(periods):
            mj_avg = sum(float(months_dli[(p["at"] + timedelta(days=j)).month - 1]) for j in range(p["days"])) / p["days"]
            week_rows.append({
                "mj": round(mj_avg, 3),
                "lag": crop_lag,
                "eff": compute_week_eff(base_eff, p["at"], p["days"], crop_start_dt, eff_profile),
            })

    calib_rows = _normalize_calib_rows(raw.get("calibRows"), len(periods))

    # customCityData 또는 weatherDb에서 custom city 확인
    city_id = str(active.get("city") or "nonsan")
    custom_city = None
    if isinstance(raw.get("customCityData"), dict):
        custom_city = hydrate_custom_city(raw["customCityData"])
    elif city_id in weather_db_items and isinstance(weather_db_items[city_id], dict):
        custom_city = hydrate_custom_city({**weather_db_items[city_id], "id": city_id})

    scenario = str(active.get("solarScenario") or "normal")
    zone_label = f"{custom_city['name']}" if custom_city else f"{city_id} ({scenario})"

    return {
        "source": "html_plan_json",
        "zone_label": zone_label,
        "config": config,
        "week_rows": week_rows,
        "env_months": env_months,
        "calib_rows": calib_rows,
        "custom_city": custom_city,
    }


def load_masterplan_csv(path: Path) -> Dict[str, Any]:
    """HTML [마스터플랜 CSV 다운로드] (토마토_마스터플랜_v3_*.csv) 파싱"""
    text = decode_text_auto(path)
    lines = text.splitlines()
    config = dict(DEFAULT_CONFIG)
    env_months = [dict(x) for x in STANDARD_ENV_MONTHS]

    weekly_header_idx = -1
    monthly_header_idx = -1
    zone_label = "Masterplan_CSV"

    for idx, line in enumerate(lines):
        cells = [c.strip() for c in next(csv.reader([line]))] if line.strip() else []
        if not cells:
            continue
        if cells[0] == "지역" and len(cells) >= 6:
            city_name = cells[1] or "Unknown"
            scen_name = cells[3] if len(cells) > 3 else ""
            zone_label = f"{city_name} ({scen_name})" if scen_name else city_name
            crop_span = cells[5] if len(cells) > 5 else ""
            m_span = re.match(r"(\d{4}-\d{2}-\d{2})\s*~\s*(\d{4}-\d{2}-\d{2})", crop_span)
            if m_span:
                config["start"] = m_span.group(1)
                config["harvestEnd"] = m_span.group(2)
            for k_i in range(6, len(cells) - 1, 2):
                if "재배면적(㎡)" in cells[k_i] and to_float(cells[k_i + 1]) is not None:
                    config["area"] = to_float(cells[k_i + 1])
        elif cells[0].startswith("목표 수확량"):
            if len(cells) > 1 and to_float(cells[1]) is not None:
                config["target"] = to_float(cells[1])
        elif cells[0].startswith("광효율 프로파일"):
            for k_i in range(0, len(cells) - 1, 2):
                if "화방 착과수" in cells[k_i] and to_float(cells[k_i + 1]) is not None:
                    config["fruitsPerTruss"] = to_float(cells[k_i + 1])
                elif "재식밀도" in cells[k_i] and to_float(cells[k_i + 1]) is not None:
                    config["plantDensity"] = to_float(cells[k_i + 1])
                elif "평균 광효율" in cells[k_i] and to_float(cells[k_i + 1]) is not None:
                    config["eff"] = to_float(cells[k_i + 1])
        elif cells[0] == "[월별 마스터플랜 비교표]":
            monthly_header_idx = idx + 1
        elif cells[0].startswith("[주별 세부 광량"):
            weekly_header_idx = idx + 1
            break

    # 월별 환경 테이블 복원 (T24, RH, CO2)
    if monthly_header_idx >= 0:
        for row_line in lines[monthly_header_idx + 1 :]:
            if not row_line.strip():
                break
            cells = [c.strip() for c in next(csv.reader([row_line]))]
            if not cells or not cells[0].endswith("월"):
                break
            m_num = to_float(cells[0].replace("월", ""))
            if m_num is None or not (1 <= int(m_num) <= 12):
                continue
            m_idx = int(m_num) - 1
            t24 = to_float(cells[7]) if len(cells) > 7 else None
            rh = to_float(cells[8]) if len(cells) > 8 else None
            co2 = to_float(cells[9]) if len(cells) > 9 else None
            if t24 is not None:
                env_months[m_idx]["temp"] = t24
                env_months[m_idx]["tDay"] = round(t24 + 2.25, 1)
                env_months[m_idx]["tNight"] = round(t24 - 2.25, 1)
            if rh is not None:
                env_months[m_idx]["rh"] = rh
            if co2 is not None:
                env_months[m_idx]["co2"] = co2

    if weekly_header_idx < 0:
        raise ValueError(f"[{path.name}] '[주별 세부 광량 ...]' 섹션을 찾을 수 없습니다.")

    week_rows: List[Dict[str, Any]] = []
    calib_rows: List[Dict[str, Optional[float]]] = []
    start_dates: List[str] = []
    end_days_last = 7

    for row_line in lines[weekly_header_idx + 1 :]:
        if not row_line.strip():
            continue
        cells = [c.strip() for c in next(csv.reader([row_line]))]
        if len(cells) < 15:
            continue
        wk_no = to_float(cells[0])
        if wk_no is None:
            continue
        s_date = normalize_weather_date(cells[1])
        if s_date:
            start_dates.append(s_date)
        end_days_last = int(to_float(cells[2], 7) or 7)
        mj = clamp(to_float(cells[4], 12.0) or 12.0, 0.0, 50.0)
        dyn_lag = int(clamp(round(to_float(cells[6], 45) or 45), 1, 180))
        eff = clamp(to_float(cells[7], DEFAULT_BASE_EFF) or DEFAULT_BASE_EFF, 0.1, 30.0)
        obs_kg = to_float(cells[15]) if len(cells) > 15 else None
        t24_wk = to_float(cells[5])

        week_rows.append({"mj": mj, "lag": dyn_lag, "eff": eff})
        calib_rows.append({"obsKg": obs_kg, "obsMass": None, "obsMj": None, "obsT24": t24_wk})

    if start_dates:
        config["start"] = start_dates[0]
        last_dt = parse_date(start_dates[-1]) + timedelta(days=max(0, end_days_last - 1))
        config["harvestEnd"] = last_dt.isoformat()

    return {
        "source": "html_masterplan_csv",
        "zone_label": zone_label,
        "config": config,
        "week_rows": week_rows,
        "env_months": env_months,
        "calib_rows": calib_rows,
        "custom_city": None,
    }


def parse_calib_csv_into_rows(
    calib_csv_path: Path,
    config: Dict[str, Any],
    base_calib_rows: Optional[List[Dict[str, Optional[float]]]] = None,
) -> List[Dict[str, Optional[float]]]:
    """
    HTML parseCalibCsvText() 및 [CSV 양식 받기](토마토_실측데이터_입력양식.csv) 형식 모두 지원:
      - 6컬럼(양식): 주차, 시작일, 실측수확량(kg/m2), 실측단과중(g), 실측외부일사(MJ/m2/일), 실측T24(C)
      - 2~5컬럼(붙여넣기): 주차/날짜, 실측수확량(kg/㎡), 단과중(g), [선택]실측일사, [선택]실측T24
    """
    periods = plan_periods(str(config["start"]), str(config["harvestEnd"]))
    out = _normalize_calib_rows(base_calib_rows, len(periods))
    text = decode_text_auto(calib_csv_path)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"[{calib_csv_path.name}] 실측 CSV 내용이 비어 있습니다.")

    is_template_6col = False
    for line_idx, line in enumerate(lines):
        if "\t" in line or ";" in line:
            parts = [p.strip().strip('"') for p in re.split(r"[\t,;]+", line)]
        else:
            parts = [p.strip().strip('"') for p in next(csv.reader([line]))]
        if len(parts) < 2:
            continue

        p0 = parts[0]
        if line_idx == 0:
            joined_head = "".join(parts).lower()
            if "시작일" in joined_head or ("실측수확량" in joined_head and len(parts) >= 6):
                is_template_6col = True
                continue
            if to_float(re.sub(r"[^0-9.-]", "", p0)) is None and not re.match(r"^\d{4}[-./]\d{1,2}[-./]\d{1,2}$", p0):
                continue

        w_idx = -1
        d_norm = normalize_weather_date(p0)
        if d_norm:
            dt = parse_date(d_norm)
            for idx, p in enumerate(periods):
                if p["at"] <= dt < p["at"] + timedelta(days=p["days"]):
                    w_idx = idx
                    break
        else:
            wn_str = re.sub(r"[^0-9-]", "", p0)
            if wn_str:
                wn = int(wn_str)
                if 1 <= wn <= len(periods):
                    w_idx = wn - 1
        if w_idx < 0 or w_idx >= len(periods):
            continue

        # 6컬럼 템플릿(주차, 시작일, obsKg, obsMass, obsMj, obsT24) vs 5컬럼 붙여넣기(주차, obsKg, obsMass, obsMj, obsT24)
        offset = 1 if (is_template_6col or (len(parts) >= 3 and normalize_weather_date(parts[1]) is not None)) else 0
        obs_kg = to_float(parts[1 + offset]) if len(parts) > 1 + offset else None
        obs_mass = to_float(parts[2 + offset]) if len(parts) > 2 + offset else None
        obs_mj = to_float(parts[3 + offset]) if len(parts) > 3 + offset else None
        obs_t24 = to_float(parts[4 + offset]) if len(parts) > 4 + offset else None

        if obs_kg is not None:
            out[w_idx]["obsKg"] = obs_kg
        if obs_mass is not None:
            out[w_idx]["obsMass"] = obs_mass
        if obs_mj is not None:
            out[w_idx]["obsMj"] = obs_mj
        if obs_t24 is not None:
            out[w_idx]["obsT24"] = obs_t24

    return out


# ==============================================================================
# 5-B. 로컬 다중 실측 CSV 폴더 스캔 · 유연한 컬럼 매핑 · 중복 제거 · 병합 로더
# ==============================================================================
CALIB_EXACT_ALIASES: Dict[str, str] = {
    # 구역/작기/실험 식별자
    "zone_id": "zone_id",
    "zoneid": "zone_id",
    "zone": "zone_id",
    "구역": "zone_id",
    "구역id": "zone_id",
    "구역명": "zone_id",
    "작기": "zone_id",
    "season": "zone_id",
    "plot": "zone_id",
    "house": "zone_id",
    "온실": "zone_id",
    "실험구": "zone_id",
    "지점": "zone_id",
    "지점명": "zone_id",
    "station": "zone_id",
    "stationname": "zone_id",
    # 연/월/주차/날짜 (공통 시간 연결 키)
    "year": "year",
    "연도": "year",
    "년도": "year",
    "yr": "year",
    "month": "month",
    "월": "month",
    "mon": "month",
    "isoweek": "iso_week",
    "iso_week": "iso_week",
    "연주차": "iso_week",
    "week_no": "week_no",
    "weekno": "week_no",
    "week": "week_no",
    "주차": "week_no",
    "주": "week_no",
    "wk": "week_no",
    "date": "date",
    "timestamp": "timestamp",
    "ts": "timestamp",
    "time": "date",
    "start": "date",
    "startdate": "date",
    "일자": "date",
    "날짜": "date",
    "일시": "date",
    "관측일": "date",
    "시작일": "date",
    "수확일": "date",
    # 타깃: 실측 및 목표 수확량
    "y_actual": "y_actual",
    "yactual": "y_actual",
    "obs_kg": "y_actual",
    "obskg": "y_actual",
    "실측수확량": "y_actual",
    "실측수확량(kg/m2)": "y_actual",
    "실측수확량(kg/m^2)": "y_actual",
    "실측수확량(kg/㎡)": "y_actual",
    "실측수확": "y_actual",
    "실측수확(kg/㎡)": "y_actual",
    "yield_actual": "y_actual",
    "yieldactual": "y_actual",
    "actual_yield": "y_actual",
    "actualyield": "y_actual",
    "obs_yield": "y_actual",
    "obsyield": "y_actual",
    "yield": "y_actual",
    "수확량": "y_actual",
    "실측": "y_actual",
    "y_target": "y_target",
    "ytarget": "y_target",
    "target_yield": "y_target",
    "targetyield": "y_target",
    "목표수확량": "y_target",
    # 평균 단과중 (마스터 코드: w_avg, 레거시 별칭: obs_mass, fruit_weight_avg, avg_fruit_weight)
    "w_avg": "w_avg",
    "wavg": "w_avg",
    "obs_mass": "w_avg",
    "obsmass": "w_avg",
    "fruit_weight_avg": "w_avg",
    "fruitweightavg": "w_avg",
    "avg_fruit_weight": "w_avg",
    "avgfruitweight": "w_avg",
    "평균단과중": "w_avg",
    "평균단과중(g)": "w_avg",
    "실측단과중": "w_avg",
    "실측단과중(g)": "w_avg",
    "단과중": "w_avg",
    "단과중(g)": "w_avg",
    "obs_mj": "mj_out",
    "obsmj": "mj_out",
    "실측외부일사": "mj_out",
    "실측외부일사(mj/m2/일)": "mj_out",
    "실측일사": "mj_out",
    # 평균온도 (마스터 코드: t_mean, 레거시 별칭: t_avg, temp_mean, obs_t24, t24)
    "obs_t24": "t_mean",
    "obst24": "t_mean",
    "실측t24": "t_mean",
    "실측t24(c)": "t_mean",
    "실측t24(℃)": "t_mean",
    # 주요 환경/생육 변수 (4.6·4.8 마스터 변수코드 + 레거시 호환)
    "dli_daily": "dli_daily",
    "dlidaily": "dli_daily",
    "dli": "dli_daily",
    "solar_dli": "dli_daily",
    "solardli": "dli_daily",
    "총dli": "dli_daily",
    "평균총dli": "dli_daily",
    "nat_dli": "nat_dli",
    "natdli": "nat_dli",
    "자연광dli": "nat_dli",
    "자연dli": "nat_dli",
    "add_dli": "add_dli",
    "adddli": "add_dli",
    "보광dli": "add_dli",
    "mj_out": "mj_out",
    "mjout": "mj_out",
    "rad_mj": "mj_out",
    "radmj": "mj_out",
    "radiation": "mj_out",
    "shortwaveradiationsum": "mj_out",
    "일사량": "mj_out",
    "일사량(mj/m2)": "mj_out",
    "외부일사": "mj_out",
    "실외일사": "mj_out",
    "실외일사(mj/㎡/일)": "mj_out",
    "eff_w": "eff_w",
    "effw": "eff_w",
    "eff": "eff_w",
    "광효율": "eff_w",
    "주별광효율": "eff_w",
    "t_mean": "t_mean",
    "tmean": "t_mean",
    "t_avg": "t_mean",
    "tavg": "t_mean",
    "temp_mean": "t_mean",
    "tempmean": "t_mean",
    "t24": "t_mean",
    "t24(℃)": "t_mean",
    "temp": "t_mean",
    "temperature": "t_mean",
    "temperature2mmean": "t_mean",
    "기온": "t_mean",
    "평균온도": "t_mean",
    "일평균온도": "t_mean",
    "평균기온": "t_mean",
    "t_day": "t_day",
    "tday": "t_day",
    "주간온도": "t_day",
    "t_night": "t_night",
    "tnight": "t_night",
    "야간온도": "t_night",
    "dif": "dif",
    "dif_temp": "dif",
    "diftemp": "dif",
    "주야간온도차": "dif",
    "vpd_mean": "vpd_mean",
    "vpdmean": "vpd_mean",
    "vpd": "vpd_mean",
    "vpd(kpa)": "vpd_mean",
    "rh_mean": "rh_mean",
    "rhmean": "rh_mean",
    "rh": "rh_mean",
    "humidity": "rh_mean",
    "relativehumidity2mmean": "rh_mean",
    "평균상대습도": "rh_mean",
    "상대습도": "rh_mean",
    "상대습도(%)": "rh_mean",
    "습도": "rh_mean",
    # CO2 농도 (마스터 코드: co2_ppm, 레거시 별칭: co2_mean, co2)
    "co2_ppm": "co2_ppm",
    "co2ppm": "co2_ppm",
    "co2_mean": "co2_ppm",
    "co2mean": "co2_ppm",
    "co2": "co2_ppm",
    "co2(ppm)": "co2_ppm",
    "co2_supply_daily": "co2_supply_daily",
    "co2supplydaily": "co2_supply_daily",
    "co2공급량": "co2_supply_daily",
    "co2_drawdown_rate": "co2_drawdown_rate",
    "co2drawdownrate": "co2_drawdown_rate",
    "co2소모율": "co2_drawdown_rate",
    "rtr": "rtr",
    "k_vpd": "k_vpd",
    "kvpd": "k_vpd",
    "k_temp": "k_temp",
    "ktemp": "k_temp",
    "k_co2": "k_co2",
    "kco2": "k_co2",
    "k_light": "k_light",
    "klight": "k_light",
    "k_total": "k_total",
    "ktotal": "k_total",
    "dyn_lag": "dyn_lag",
    "dynlag": "dyn_lag",
    "lag": "dyn_lag",
    "동적성숙lag": "dyn_lag",
    "sink_part": "sink_part",
    "sinkpart": "sink_part",
    "초기분배율": "sink_part",
    "ss_ratio": "ss_ratio",
    "ssratio": "ss_ratio",
    "fruit_load": "fruit_load",
    "fruitload": "fruit_load",
    "착과부하": "fruit_load",
    # 8주/일일 순광합성 적산 (마스터: cum_pn_8w, cum_pn_daily / 레거시: cum_p_n_8w)
    "cum_pn_8w": "cum_pn_8w",
    "cumpn8w": "cum_pn_8w",
    "cum_p_n_8w": "cum_pn_8w",
    "8주순광합성적산": "cum_pn_8w",
    "cum_pn_daily": "cum_pn_daily",
    "cumpndaily": "cum_pn_daily",
    "pn_daily": "cum_pn_daily",
    "일일순광합성": "cum_pn_daily",
    # T/R 지수 (마스터: tr_index / 레거시: tr_ratio)
    "tr_index": "tr_index",
    "trindex": "tr_index",
    "tr_ratio": "tr_index",
    "trratio": "tr_index",
    "tr지수": "tr_index",
    # 4.6·4.8 추가 생육/예측/스윙 변수
    "stem_diameter": "stem_diameter",
    "stemdiameter": "stem_diameter",
    "경경": "stem_diameter",
    "leaf_count": "leaf_count",
    "leafcount": "leaf_count",
    "엽수": "leaf_count",
    "flower_count_truss": "flower_count_truss",
    "flowercounttruss": "flower_count_truss",
    "착화수": "flower_count_truss",
    "grade_distribution": "grade_distribution",
    "gradedistribution": "grade_distribution",
    "등급분포": "grade_distribution",
    "brix_variance": "brix_variance",
    "brixvariance": "brix_variance",
    "당도분산": "brix_variance",
    "stem_elong_weekly": "stem_elong_weekly",
    "stemelongweekly": "stem_elong_weekly",
    "주간생장량": "stem_elong_weekly",
    "ec_diff_feed_drain": "ec_diff_feed_drain",
    "ecdifffeeddrain": "ec_diff_feed_drain",
    "ec편차": "ec_diff_feed_drain",
    "vwc": "vwc",
    "배지함수율": "vwc",
    "truss_no": "truss_no",
    "trussno": "truss_no",
    "화방번호": "truss_no",
    "flower_date": "flower_date",
    "flowerdate": "flower_date",
    "개화일": "flower_date",
    "pai_score": "pai_score",
    "paiscore": "pai_score",
    "y_pred_3_4w": "y_pred_3_4w",
    "ypred34w": "y_pred_3_4w",
    "lagged_dli_7w": "lagged_dli_7w",
    "laggeddli7w": "lagged_dli_7w",
    "lagged_temp_7w": "lagged_temp_7w",
    "laggedtemp7w": "lagged_temp_7w",
    "yield_swing_delta": "yield_swing_delta",
    "yieldswingdelta": "yield_swing_delta",
    "swing_index": "swing_index",
    "swingindex": "swing_index",
    "ma_3week": "ma_3week",
    "ma3week": "ma_3week",
    "3주이동평균": "ma_3week",
    "orig_kg_sim": "orig_kg_sim",
    "orig_kg": "orig_kg_sim",
    "원본수확": "orig_kg_sim",
    "adj_kg_sim": "adj_kg_sim",
    "adj_kg": "adj_kg_sim",
    "보정수확": "adj_kg_sim",
}

CALIB_BASE_ALIASES: Dict[str, str] = {
    re.sub(r"\([^)]*\)", "", k): v for k, v in CALIB_EXACT_ALIASES.items()
}

RICH_FEATURE_KEYS = {
    "dli_daily", "nat_dli", "add_dli", "t_day", "t_night", "dif",
    "vpd_mean", "rh_mean", "co2_ppm", "cum_pn_8w", "cum_pn_daily", "tr_index",
    "w_avg", "fruit_load", "ma_3week", "k_total", "ss_ratio",
    "lagged_dli_7w", "lagged_temp_7w", "orig_kg_sim", "adj_kg_sim",
}


def _normalize_header_token(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(name).strip().lstrip("\ufeff").lower())


def _resolve_calib_column_name(header: str) -> Optional[str]:
    raw_clean = str(header).strip().lstrip("\ufeff")
    if not raw_clean:
        return None
    # st_ 접두사 1:1 규칙 및 레거시 st_* 자동 정규화 (station / start 오탐 방지 위해 구분자 있는 st_ / st- 만 처리)
    m_st = re.match(r"^st[\s_\-]+(.+)$", raw_clean, flags=re.IGNORECASE)
    if m_st:
        inner_canon = _resolve_calib_column_name(m_st.group(1))
        if inner_canon:
            return inner_canon if inner_canon.startswith("st_") else f"st_{inner_canon}"
        inner_tok = _normalize_header_token(m_st.group(1))
        return f"st_{inner_tok}" if inner_tok else None

    exact_tok = _normalize_header_token(raw_clean)
    if not exact_tok:
        return None
    if exact_tok in CALIB_EXACT_ALIASES:
        return CALIB_EXACT_ALIASES[exact_tok]
    base_tok = _normalize_header_token(re.sub(r"\([^)]*\)", "", raw_clean))
    if base_tok in CALIB_BASE_ALIASES:
        return CALIB_BASE_ALIASES[base_tok]
    return None


def _split_csv_row(line: str) -> List[str]:
    if "\t" in line or (";" in line and "," not in line):
        return [p.strip().strip('"') for p in re.split(r"[\t;]+", line)]
    return [p.strip().strip('"') for p in next(csv.reader([line]))]


def _sanitize_calib_numeric(field: str, val: Optional[float]) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    base_f = field[3:] if field.startswith("st_") else field
    if base_f in (
        "y_actual", "y_target", "w_avg", "mj_out", "dli_daily", "nat_dli", "add_dli",
        "eff_w", "vpd_mean", "orig_kg_sim", "adj_kg_sim", "ma_3week",
        "cum_pn_8w", "cum_pn_daily", "fruit_load", "lagged_dli_7w",
        "stem_diameter", "leaf_count", "flower_count_truss", "vwc", "truss_no",
        "y_pred_3_4w", "co2_supply_daily", "co2_drawdown_rate", "pai_score",
    ):
        if val < 0.0:
            return None
    if base_f == "rh_mean" and not (0.0 <= val <= 100.0):
        return None
    if base_f == "co2_ppm" and val <= 0.0:
        return None
    if base_f in ("t_mean", "lagged_temp_7w") and not (-20.0 <= val <= 60.0):
        return None
    return float(val)


def auto_discover_standards_csv(standards_csv_path: Optional[str] = None) -> Optional[Path]:
    """cold_start_standards.csv 경로를 탐색한다."""
    cands: List[Path] = []
    if standards_csv_path:
        cands.append(Path(standards_csv_path))
    else:
        cands.extend([
            Path(DEFAULT_COLD_START_STANDARDS_FILE),
            Path("data") / DEFAULT_COLD_START_STANDARDS_FILE,
            Path("public") / DEFAULT_COLD_START_STANDARDS_FILE,
        ])
    return next((p for p in cands if p.exists() and p.is_file()), None)


def load_cold_start_standards(standards_path: Any) -> Dict[str, Any]:
    """
    cold_start_standards.csv를 로드하여 st_ 1:1 마스터 변수코드로 정규화한다.
    레거시 컬럼(st_cum_p_n_8w, st_tr_ratio, st_t_avg, st_fruit_weight_avg 등)도 자동 정규화한다.
    """
    s_path = Path(standards_path)
    text = decode_text_auto(s_path)
    raw_lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(raw_lines) < 2:
        return {"path": str(s_path), "rows": 0, "by_zone_week": {}, "by_week": {}}

    grid = [_split_csv_row(ln) for ln in raw_lines]
    headers = grid[0]
    mapped: List[Optional[str]] = [_resolve_calib_column_name(h) for h in headers]

    by_zone_week: Dict[Tuple[str, int], Dict[str, Any]] = {}
    by_week: Dict[int, Dict[str, Any]] = {}
    row_cnt = 0

    for cells in grid[1:]:
        if not cells or all(c == "" for c in cells):
            continue
        rec: Dict[str, Any] = {"zone_id": "Zone_A", "week_no": None}
        for idx, canon in enumerate(mapped):
            if canon is None or idx >= len(cells):
                continue
            raw_v = cells[idx].strip()
            if not raw_v:
                continue
            if canon == "zone_id":
                rec["zone_id"] = normalize_zone_id(raw_v, "Zone_A")
            elif canon == "week_no":
                wn = to_float(re.sub(r"[^0-9.-]", "", raw_v))
                if wn is not None and int(round(wn)) >= 1:
                    rec["week_no"] = int(round(wn))
            elif canon in ("flower_date", "st_flower_date", "date", "timestamp"):
                d_norm = normalize_weather_date(raw_v)
                rec[canon if canon.startswith("st_") else f"st_{canon}"] = d_norm or raw_v
            else:
                st_key = canon if canon.startswith("st_") else f"st_{canon}"
                num_v = _sanitize_calib_numeric(st_key, to_float(raw_v))
                if num_v is not None:
                    rec[st_key] = num_v

        if rec.get("week_no") is None:
            continue
        zk = str(rec["zone_id"]).lower()
        wk = int(rec["week_no"])
        by_zone_week[(zk, wk)] = rec
        if wk not in by_week:
            by_week[wk] = rec
        row_cnt += 1

    return {
        "path": str(s_path),
        "rows": row_cnt,
        "by_zone_week": by_zone_week,
        "by_week": by_week,
        "columns": [c for c in mapped if c],
    }


def _lookup_standard_row(
    standards_ds: Optional[Dict[str, Any]],
    zone_id: str,
    week_no: int,
) -> Dict[str, Any]:
    if not standards_ds:
        return {}
    zk = normalize_zone_id(zone_id, "Zone_A").lower()
    by_zw = standards_ds.get("by_zone_week") or {}
    by_w = standards_ds.get("by_week") or {}
    if (zk, week_no) in by_zw:
        return by_zw[(zk, week_no)]
    if ("zone_a", week_no) in by_zw:
        return by_zw[("zone_a", week_no)]
    return by_w.get(week_no) or {}


def auto_discover_steering_plan_json(steering_plan_path: Optional[str] = None) -> Optional[Path]:
    cands: List[Path] = []
    if steering_plan_path:
        cands.append(Path(steering_plan_path))
    else:
        cands.extend([
            Path("steering_plan.json"),
            Path(DEFAULT_PLAN_DIR) / "steering_plan.json",
            Path("data") / "steering_plan.json",
        ])
    return next((p for p in cands if p.exists() and p.is_file()), None)


def load_steering_plan_context(steering_path: Any) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """CropSteering 4.2 연계 파일(steering_plan.json, schema 4.8.1)을 선택적으로 파싱한다."""
    try:
        raw = json.loads(Path(steering_path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    items = (
        raw
        if isinstance(raw, list)
        else (
            (raw.get("plans") or raw.get("weekly") or raw.get("weeks") or raw.get("rows") or [raw])
            if isinstance(raw, dict)
            else []
        )
    )
    ctx: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        zid = normalize_zone_id(it.get("zone_id") or it.get("zone"), "Zone_A")
        wk_raw = to_float(it.get("week_no") or it.get("week"))
        if wk_raw is None or int(round(wk_raw)) < 1:
            continue
        wk = int(round(wk_raw))
        tr_idx = to_float(it.get("tr_index") if it.get("tr_index") is not None else it.get("tr_ratio"))
        rtr_v = to_float(it.get("rtr"))
        dif_v = to_float(it.get("dif_temp") if it.get("dif_temp") is not None else it.get("dif"))
        ctx[(zid.lower(), wk)] = {
            "tr_index": tr_idx,
            "rtr": rtr_v,
            "dif": dif_v,
            "gbi_score": to_float(it.get("gbi_score")),
            "steering_stage": it.get("steering_stage"),
            "steering_active": it.get("steering_active"),
        }
    return ctx


def _excel_cell_to_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    if isinstance(val, float):
        if not math.isfinite(val):
            return ""
        if val.is_integer():
            return str(int(val))
        return str(val)
    s = str(val).strip()
    if s.lower() in ("nan", "nat", "none", "null"):
        return ""
    return s


def _trim_grid_rows(raw_grid: List[List[Any]]) -> List[List[str]]:
    cleaned: List[List[str]] = []
    for row in raw_grid:
        cells = [_excel_cell_to_str(c) for c in row]
        while cells and cells[-1] == "":
            cells.pop()
        if any(c != "" for c in cells):
            cleaned.append(cells)
    return cleaned


def _read_xlsx_with_openpyxl(excel_path: Path) -> List[Tuple[str, List[List[str]]]]:
    if openpyxl is None:
        raise ImportError("openpyxl 패키지가 설치되어 있지 않습니다.")
    wb = openpyxl.load_workbook(excel_path, data_only=True, read_only=True)
    sheets: List[Tuple[str, List[List[str]]]] = []
    try:
        for name in wb.sheetnames:
            ws = wb[name]
            raw_rows = [list(r) for r in ws.iter_rows(values_only=True)]
            grid = _trim_grid_rows(raw_rows)
            if grid:
                sheets.append((name, grid))
    finally:
        wb.close()
    return sheets


def _col_letters_to_idx(ref: str) -> int:
    m = re.match(r"^([A-Za-z]+)", ref)
    if not m:
        return 0
    idx = 0
    for ch in m.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _read_xlsx_stdlib_fallback(excel_path: Path) -> List[Tuple[str, List[List[str]]]]:
    """openpyxl 미설치 환경에서도 .xlsx(OOXML)를 읽기 위한 경량 표준 라이브러리 폴백"""
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    sheets_out: List[Tuple[str, List[List[str]]]] = []

    with zipfile.ZipFile(excel_path, "r") as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{{{ns_main}}}si"):
                txt = "".join(t.text or "" for t in si.iter(f"{{{ns_main}}}t"))
                shared_strings.append(txt)

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_map: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in zf.namelist():
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root:
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "").lstrip("/")
                if target and not target.startswith("xl/"):
                    target = f"xl/{target}"
                rels_map[rid] = target

        sheet_entries: List[Tuple[str, str]] = []
        for idx, sh in enumerate(wb_root.findall(f".//{{{ns_main}}}sheet"), start=1):
            name = sh.attrib.get("name", f"Sheet{idx}")
            rid = sh.attrib.get(f"{{{ns_rel}}}id", "")
            target = rels_map.get(rid, f"xl/worksheets/sheet{idx}.xml")
            if target in zf.namelist():
                sheet_entries.append((name, target))

        for name, target in sheet_entries:
            ws_root = ET.fromstring(zf.read(target))
            rows_parsed: List[List[str]] = []
            for row_el in ws_root.findall(f".//{{{ns_main}}}sheetData/{{{ns_main}}}row"):
                row_vals: Dict[int, str] = {}
                max_col = -1
                seq_col = 0
                for c_el in row_el.findall(f"{{{ns_main}}}c"):
                    ref = c_el.attrib.get("r", "")
                    col_idx = _col_letters_to_idx(ref) if ref else seq_col
                    seq_col = col_idx + 1
                    c_type = c_el.attrib.get("t", "")
                    val_str = ""
                    if c_type == "inlineStr":
                        val_str = "".join(t.text or "" for t in c_el.iter(f"{{{ns_main}}}t"))
                    else:
                        v_el = c_el.find(f"{{{ns_main}}}v")
                        if v_el is not None and v_el.text is not None:
                            if c_type == "s":
                                s_idx = int(v_el.text)
                                val_str = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                            else:
                                val_str = v_el.text
                    row_vals[col_idx] = val_str.strip()
                    if col_idx > max_col:
                        max_col = col_idx
                if max_col >= 0:
                    rows_parsed.append([row_vals.get(i, "") for i in range(max_col + 1)])
            grid = _trim_grid_rows(rows_parsed)
            if grid:
                sheets_out.append((name, grid))
    return sheets_out


def _read_xls_with_xlrd(excel_path: Path) -> List[Tuple[str, List[List[str]]]]:
    if xlrd is None:
        raise ImportError("'.xls' 구형 엑셀 파일을 읽으려면 xlrd>=2.0.1 패키지가 필요합니다.")
    wb = xlrd.open_workbook(str(excel_path))
    sheets: List[Tuple[str, List[List[str]]]] = []
    for sheet in wb.sheets():
        raw_rows: List[List[Any]] = []
        for r_idx in range(sheet.nrows):
            row_vals: List[Any] = []
            for c_idx in range(sheet.ncols):
                cell = sheet.cell(r_idx, c_idx)
                val = cell.value
                if cell.ctype == xlrd.XL_CELL_DATE:
                    try:
                        val = xlrd.xldate_as_datetime(val, wb.datemode).date().isoformat()
                    except Exception:
                        pass
                row_vals.append(val)
            raw_rows.append(row_vals)
        grid = _trim_grid_rows(raw_rows)
        if grid:
            sheets.append((sheet.name, grid))
    return sheets


def _read_excel_sheets(excel_path: Path) -> List[Tuple[str, List[List[str]]]]:
    ext = excel_path.suffix.lower()
    if ext == ".xls":
        return _read_xls_with_xlrd(excel_path)
    if openpyxl is not None:
        return _read_xlsx_with_openpyxl(excel_path)
    if pd is not None:
        xls = pd.ExcelFile(excel_path)
        out: List[Tuple[str, List[List[str]]]] = []
        for name in xls.sheet_names:
            df = xls.parse(name, header=None, dtype=object)
            grid = _trim_grid_rows(df.values.tolist())
            if grid:
                out.append((str(name), grid))
        return out
    return _read_xlsx_stdlib_fallback(excel_path)


def _parse_masterplan_grid(
    grid: List[List[str]],
    src_name: str,
    default_zone: str = "Zone_A",
) -> List[Dict[str, Any]]:
    weekly_header_idx = -1
    zone_label = default_zone
    start_str = DEFAULT_CONFIG["start"]

    for idx, cells in enumerate(grid):
        if not cells:
            continue
        if cells[0] == "지역" and len(cells) >= 4:
            city_name = cells[1] or "Unknown"
            scen_name = cells[3] if len(cells) > 3 else ""
            zone_label = f"{city_name} ({scen_name})" if scen_name else city_name
            crop_span = cells[5] if len(cells) > 5 else ""
            m_span = re.match(r"(\d{4}-\d{2}-\d{2})\s*~\s*(\d{4}-\d{2}-\d{2})", crop_span)
            if m_span:
                start_str = m_span.group(1)
        elif cells[0].startswith("[주별 세부 광량"):
            weekly_header_idx = idx + 1
            break

    if weekly_header_idx < 0:
        return []

    records: List[Dict[str, Any]] = []
    for cells in grid[weekly_header_idx + 1 :]:
        if len(cells) < 16:
            continue
        wk_no = to_float(cells[0])
        if wk_no is None:
            continue
        y_act = _sanitize_calib_numeric("y_actual", to_float(cells[15]))
        if y_act is None:
            continue
        s_date = normalize_weather_date(cells[1])
        if not s_date:
            s_date = (parse_date(str(start_str)) + timedelta(days=(int(wk_no) - 1) * 7)).isoformat()
        tk = extract_time_keys(raw_date=s_date, week_no=int(round(wk_no)))
        records.append({
            "zone_id": normalize_zone_id(zone_label, default_zone),
            "week_no": tk["week_no"],
            "date": tk["date"],
            "year": tk["year"],
            "month": tk["month"],
            "iso_week": tk["iso_week"],
            "y_actual": y_act,
            "mj_out": _sanitize_calib_numeric("mj_out", to_float(cells[4])),
            "t_mean": _sanitize_calib_numeric("t_mean", to_float(cells[5])),
            "dyn_lag": _sanitize_calib_numeric("dyn_lag", to_float(cells[6])),
            "eff_w": _sanitize_calib_numeric("eff_w", to_float(cells[7])),
            "_source_file": src_name,
            "_has_rich_features": False,
        })
    return records


def _parse_flexible_calib_grid(
    grid: List[List[str]],
    src_name: str,
    default_zone: str = "Zone_A",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    stats = {"source_file": src_name, "raw_rows": 0, "skipped_invalid": 0, "kind": "unknown"}
    if not grid:
        return [], stats

    head_preview = "\n".join(",".join(r) for r in grid[:35])
    if "[주별 세부 광량" in head_preview and "온실환경연구실 토마토" in head_preview:
        mp_records = _parse_masterplan_grid(grid, src_name=src_name, default_zone=default_zone)
        if mp_records:
            stats["kind"] = "masterplan_table"
            stats["raw_rows"] = len(mp_records)
            return mp_records, stats

    # Open-Meteo / ASOS 기상 관측 파일은 실측 수확량 폴더에서 오인 파싱되지 않도록 스킵
    first_cells = grid[0]
    first_cols_joined = ",".join(first_cells).lower()
    first_line_text = " ".join(first_cells)
    if ("latitude" in first_cols_joined and "longitude" in first_cols_joined) or (
        ("지점명" in first_line_text or "shortwave_radiation_sum" in first_cols_joined)
        and "수확" not in head_preview
        and "y_actual" not in head_preview.lower()
        and "obs_kg" not in head_preview.lower()
    ):
        stats["kind"] = "weather_file_skipped"
        return [], stats

    mapped_headers: List[Optional[str]] = [_resolve_calib_column_name(c) for c in first_cells]
    has_header = any(m is not None for m in mapped_headers)

    records_out: List[Dict[str, Any]] = []
    start_row_idx = 1 if has_header else 0
    if not has_header:
        p0 = first_cells[0] if first_cells else ""
        if to_float(re.sub(r"[^0-9.-]", "", p0)) is None and normalize_weather_date(p0) is None:
            start_row_idx = 1

    mapped_rich = set(m for m in mapped_headers if m in RICH_FEATURE_KEYS)
    stats["kind"] = "header_mapped" if has_header else "positional"

    for cells in grid[start_row_idx:]:
        if not cells or all(c == "" for c in cells):
            continue
        stats["raw_rows"] += 1
        rec: Dict[str, Any] = {
            "zone_id": None,
            "week_no": None,
            "date": None,
            "year": None,
            "month": None,
            "iso_week": None,
            "y_actual": None,
            "_source_file": src_name,
            "_has_rich_features": bool(mapped_rich),
        }

        if has_header:
            for col_idx, canon in enumerate(mapped_headers):
                if canon is None or col_idx >= len(cells):
                    continue
                raw_val = cells[col_idx].strip()
                if not raw_val:
                    continue
                if canon == "zone_id":
                    rec["zone_id"] = normalize_zone_id(raw_val, default_zone)
                elif canon == "timestamp":
                    rec["timestamp"] = raw_val
                    if not rec.get("date"):
                        d_norm = normalize_weather_date(raw_val[:10])
                        if d_norm:
                            rec["date"] = d_norm
                elif canon == "date":
                    d_norm = normalize_weather_date(raw_val)
                    if d_norm:
                        rec["date"] = d_norm
                elif canon in ("flower_date", "st_flower_date"):
                    d_norm = normalize_weather_date(raw_val)
                    rec[canon] = d_norm or raw_val
                elif canon == "year":
                    yr_num = to_float(re.sub(r"[^0-9.-]", "", raw_val))
                    if yr_num is not None and 1900 <= int(round(yr_num)) <= 2199:
                        rec["year"] = int(round(yr_num))
                elif canon == "month":
                    mo_num = to_float(re.sub(r"[^0-9.-]", "", raw_val))
                    if mo_num is not None and 1 <= int(round(mo_num)) <= 12:
                        rec["month"] = int(round(mo_num))
                elif canon == "iso_week":
                    iw_num = to_float(re.sub(r"[^0-9.-]", "", raw_val))
                    if iw_num is not None and 1 <= int(round(iw_num)) <= 53:
                        rec["iso_week"] = int(round(iw_num))
                elif canon == "week_no":
                    wn_num = to_float(re.sub(r"[^0-9.-]", "", raw_val))
                    if wn_num is not None and int(round(wn_num)) >= 1:
                        rec["week_no"] = int(round(wn_num))
                else:
                    num_val = _sanitize_calib_numeric(canon, to_float(raw_val))
                    if num_val is not None:
                        rec[canon] = num_val
        else:
            if len(cells) < 2:
                stats["skipped_invalid"] += 1
                continue
            p0 = cells[0]
            d_norm0 = normalize_weather_date(p0)
            if d_norm0:
                rec["date"] = d_norm0
            else:
                wn_str = re.sub(r"[^0-9-]", "", p0)
                wn_val = to_float(wn_str)
                if wn_val is not None and int(round(wn_val)) >= 1:
                    rec["week_no"] = int(round(wn_val))
            offset = 1 if (len(cells) >= 3 and normalize_weather_date(cells[1]) is not None) else 0
            if offset == 1 and rec["date"] is None:
                rec["date"] = normalize_weather_date(cells[1])
            pos_fields = ("y_actual", "w_avg", "mj_out", "t_mean")
            for k_offset, fname in enumerate(pos_fields):
                c_idx = 1 + offset + k_offset
                if c_idx < len(cells):
                    val = _sanitize_calib_numeric(fname, to_float(cells[c_idx]))
                    if val is not None:
                        rec[fname] = val

        # 공통 시간 키 파생(date -> year, month, iso_week)
        tk = extract_time_keys(
            raw_date=rec.get("date"),
            year=rec.get("year"),
            month=rec.get("month"),
            iso_week=rec.get("iso_week"),
            week_no=rec.get("week_no"),
        )
        rec["date"] = tk["date"]
        rec["year"] = tk["year"]
        rec["month"] = tk["month"]
        rec["iso_week"] = tk["iso_week"]
        if rec["week_no"] is None and tk["week_no"] is not None:
            rec["week_no"] = tk["week_no"]

        if rec["week_no"] is None and rec["date"] is None:
            stats["skipped_invalid"] += 1
            continue
        has_useful_val = any(
            rec.get(k) is not None
            for k in ("y_actual", "w_avg", "mj_out", "t_mean", "dli_daily", "adj_kg_sim", "orig_kg_sim")
        )
        if not has_useful_val:
            stats["skipped_invalid"] += 1
            continue

        rec["zone_id"] = normalize_zone_id(rec.get("zone_id"), default_zone)
        records_out.append(rec)

    return records_out, stats


def parse_flexible_calib_csv(
    csv_path: Path,
    source_label: Optional[str] = None,
    default_zone: str = "Zone_A",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    다중 실측 CSV 폴더 내 개별 CSV 파일을 유연하게 파싱한다.
    지원 형식:
      1) 헤더가 있는 실측/환경 CSV (영문/한글 별칭 컬럼 자동 매핑)
      2) HTML [CSV 양식 받기] 6컬럼 및 붙여넣기 2~5컬럼(헤더 유무 모두 지원)
      3) HTML [마스터플랜 CSV 다운로드] 파일
    기상청 ASOS / Open-Meteo 전용 파일처럼 수확 실측·주차 컬럼이 없는 파일은 안전하게 건너뛴다.
    """
    src_name = source_label or csv_path.name
    text = decode_text_auto(csv_path)
    raw_lines = [ln for ln in text.splitlines() if ln.strip()]
    if not raw_lines:
        return [], {"source_file": src_name, "raw_rows": 0, "skipped_invalid": 0, "kind": "empty"}

    grid = [_split_csv_row(ln) for ln in raw_lines]
    return _parse_flexible_calib_grid(grid, src_name=src_name, default_zone=default_zone)


def parse_flexible_calib_excel(
    excel_path: Path,
    source_label: Optional[str] = None,
    default_zone: str = "Zone_A",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    다중 시트 엑셀(.xlsx, .xls) 파일을 읽어 첫 번째 시트부터 순서대로 검사해
    유효 데이터가 포함된 시트를 안전하게 파싱한다.
    """
    src_name = source_label or excel_path.name
    sheets = _read_excel_sheets(excel_path)
    if not sheets:
        return [], {"source_file": src_name, "raw_rows": 0, "skipped_invalid": 0, "kind": "excel_empty"}

    last_stats = {"source_file": src_name, "raw_rows": 0, "skipped_invalid": 0, "kind": "excel_no_valid_sheet"}
    for sheet_idx, (sheet_name, grid) in enumerate(sheets):
        sheet_label = src_name if sheet_idx == 0 else f"{src_name}#{sheet_name}"
        recs, st = _parse_flexible_calib_grid(grid, src_name=sheet_label, default_zone=default_zone)
        last_stats = st
        if recs:
            st["sheet_name"] = sheet_name
            st["kind"] = f"excel_{st['kind']}"
            return recs, st
        if st.get("kind") == "weather_file_skipped" and len(sheets) == 1:
            return [], st

    return [], last_stats


def parse_flexible_calib_file(
    file_path: Path,
    source_label: Optional[str] = None,
    default_zone: str = "Zone_A",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    ext = file_path.suffix.lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        return parse_flexible_calib_excel(file_path, source_label=source_label, default_zone=default_zone)
    return parse_flexible_calib_csv(file_path, source_label=source_label, default_zone=default_zone)


def merge_and_deduplicate_calib_records(
    records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """
    다중 CSV/Excel에서 수집된 레코드를 표준 연결 키 (zone_id, date 또는 year+week_no)로 중복 정리한다.
    정렬 순서(파일명 순 -> 행 순) 기준 뒤쪽(최신) 파일 값으로 병합/갱신한다.
    """
    merged_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    ordered_keys: List[Tuple[str, str]] = []
    duplicate_count = 0

    for rec in records:
        z_norm = normalize_zone_id(rec.get("zone_id"), "Zone_A")
        z_key = z_norm.lower()
        tk = extract_time_keys(
            raw_date=rec.get("date"),
            year=rec.get("year"),
            month=rec.get("month"),
            iso_week=rec.get("iso_week"),
            week_no=rec.get("week_no"),
        )
        if tk["date"]:
            t_key = f"d:{tk['date']}"
        elif rec.get("week_no") is not None and tk.get("year") is not None:
            t_key = f"yw:{int(tk['year'])}-{int(rec['week_no'])}"
        elif rec.get("week_no") is not None:
            t_key = f"w:{int(rec['week_no'])}"
        else:
            continue

        rec_clean = dict(rec)
        rec_clean["zone_id"] = z_norm
        for k_fld in ("date", "year", "month", "iso_week"):
            if tk.get(k_fld) is not None:
                rec_clean[k_fld] = tk[k_fld]

        key = (z_key, t_key)
        if key not in merged_map:
            merged_map[key] = rec_clean
            ordered_keys.append(key)
        else:
            duplicate_count += 1
            existing = merged_map[key]
            for fld, val in rec_clean.items():
                if fld.startswith("_"):
                    continue
                if val is not None:
                    existing[fld] = val
            existing["_source_file"] = rec_clean.get("_source_file", existing.get("_source_file"))
            existing["_has_rich_features"] = bool(existing.get("_has_rich_features") or rec_clean.get("_has_rich_features"))

    merged_list = [merged_map[k] for k in ordered_keys]

    # 구역별로 날짜/주차 오름차순 정렬 및 누락 time key(week_no, year, month, iso_week) 보완
    by_zone: Dict[str, List[Dict[str, Any]]] = {}
    for item in merged_list:
        by_zone.setdefault(str(item["zone_id"]), []).append(item)

    final_sorted: List[Dict[str, Any]] = []
    for z_name in sorted(by_zone.keys()):
        z_items = by_zone[z_name]
        z_items.sort(key=lambda r: (
            str(r.get("date") or "9999-99-99"),
            int(r.get("year") if r.get("year") is not None else 9999),
            int(r.get("week_no") if r.get("week_no") is not None else 10**9),
        ))
        dated_vals = [parse_date(r["date"]) for r in z_items if r.get("date")]
        min_dt = min(dated_vals) if dated_vals else None
        for seq_idx, r in enumerate(z_items):
            if r.get("week_no") is None:
                if r.get("date") and min_dt is not None:
                    r["week_no"] = ((parse_date(r["date"]) - min_dt).days // 7) + 1
                else:
                    r["week_no"] = seq_idx + 1
            tk2 = extract_time_keys(
                raw_date=r.get("date"),
                year=r.get("year"),
                month=r.get("month"),
                iso_week=r.get("iso_week"),
                week_no=r.get("week_no"),
                default_start_date=min_dt.isoformat() if min_dt is not None else None,
            )
            for k_fld in ("date", "year", "month", "iso_week"):
                if r.get(k_fld) is None and tk2.get(k_fld) is not None:
                    r[k_fld] = tk2[k_fld]
            final_sorted.append(r)

    return final_sorted, duplicate_count


def load_calib_dir_records(
    calib_dir: Path,
    recursive: bool = False,
    default_zone: str = "Zone_A",
) -> Dict[str, Any]:
    """지정 폴더(기본: data/calib_csv/)의 모든 CSV 및 엑셀(.xlsx/.xls)을 정렬 순서로 스캔·병합한다."""
    if not calib_dir.exists() or not calib_dir.is_dir():
        return {
            "exists": False,
            "calib_dir": str(calib_dir),
            "files_found": [],
            "files_used": [],
            "csv_count": 0,
            "excel_count": 0,
            "records": [],
            "raw_rows": 0,
            "merged_rows": 0,
            "duplicates_merged": 0,
            "valid_obs_count": 0,
            "zones": [],
        }

    pattern_iter = calib_dir.rglob("*") if recursive else calib_dir.iterdir()
    data_files = sorted(
        [
            p for p in pattern_iter
            if p.is_file()
            and not p.name.startswith("~$")
            and p.suffix.lower() in SUPPORTED_CALIB_EXTS
        ],
        key=lambda p: p.relative_to(calib_dir).as_posix().lower(),
    )

    all_raw_records: List[Dict[str, Any]] = []
    files_used: List[str] = []
    csv_count = 0
    excel_count = 0
    raw_rows_total = 0

    for p in data_files:
        rel_name = p.relative_to(calib_dir).as_posix()
        try:
            recs, st = parse_flexible_calib_file(p, source_label=rel_name, default_zone=default_zone)
            raw_rows_total += st["raw_rows"]
            if recs:
                files_used.append(rel_name)
                if p.suffix.lower() == ".csv":
                    csv_count += 1
                else:
                    excel_count += 1
                all_raw_records.extend(recs)
        except Exception as exc:
            print(f"[경고] '{rel_name}' 파싱 중 오류가 발생하여 건너뜁니다: {exc}")

    merged_records, dup_cnt = merge_and_deduplicate_calib_records(all_raw_records)
    valid_obs_cnt = sum(1 for r in merged_records if r.get("y_actual") is not None)
    zones = sorted({str(r["zone_id"]) for r in merged_records if r.get("zone_id")})

    return {
        "exists": True,
        "calib_dir": str(calib_dir),
        "files_found": [p.relative_to(calib_dir).as_posix() for p in data_files],
        "files_used": files_used,
        "csv_count": csv_count,
        "excel_count": excel_count,
        "records": merged_records,
        "raw_rows": raw_rows_total,
        "merged_rows": len(merged_records),
        "duplicates_merged": dup_cnt,
        "valid_obs_count": valid_obs_cnt,
        "zones": zones,
    }


def apply_calib_records_to_periods(
    records: List[Dict[str, Any]],
    config: Dict[str, Any],
    base_calib_rows: Optional[List[Dict[str, Optional[float]]]] = None,
    match_stats: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Optional[float]]], List[Dict[str, Any]]]:
    """
    수집·병합된 실측 레코드를 표준 시간 키(1순위 date 구간, 2순위 week_no)로 계획 작기(periods)에 매칭하고,
    타 구역/타 시점 레코드는 별도 리스트(unmatched)로 반환한다.
    """
    periods = plan_periods(str(config["start"]), str(config["harvestEnd"]))
    out = _normalize_calib_rows(base_calib_rows, len(periods))
    unmatched: List[Dict[str, Any]] = []
    date_matched = 0
    week_fallback_matched = 0

    for rec in records:
        w_idx = -1
        matched_by = ""
        if rec.get("date"):
            dt = parse_date(str(rec["date"]))
            for idx, p in enumerate(periods):
                if p["at"] <= dt < p["at"] + timedelta(days=p["days"]):
                    w_idx = idx
                    matched_by = "date"
                    break
        elif rec.get("week_no") is not None:
            wn = int(rec["week_no"])
            if 1 <= wn <= len(periods):
                w_idx = wn - 1
                matched_by = "week_no"

        if w_idx < 0 or w_idx >= len(periods):
            unmatched.append(rec)
            continue

        if matched_by == "date":
            date_matched += 1
        elif matched_by == "week_no":
            week_fallback_matched += 1

        if rec.get("y_actual") is not None:
            out[w_idx]["obsKg"] = float(rec["y_actual"])
        if rec.get("w_avg") is not None or rec.get("obs_mass") is not None:
            out[w_idx]["obsMass"] = float(rec.get("w_avg") if rec.get("w_avg") is not None else rec["obs_mass"])
        if rec.get("mj_out") is not None:
            out[w_idx]["obsMj"] = float(rec["mj_out"])
        if rec.get("t_mean") is not None:
            out[w_idx]["obsT24"] = float(rec["t_mean"])

    if match_stats is not None:
        match_stats["plan_date_matched"] = match_stats.get("plan_date_matched", 0) + date_matched
        match_stats["plan_week_fallback"] = match_stats.get("plan_week_fallback", 0) + week_fallback_matched
        match_stats["plan_matched_rows"] = match_stats.get("plan_matched_rows", 0) + date_matched + week_fallback_matched
        match_stats["unmatched_to_extra"] = len(unmatched)

    return out, unmatched


def _lookup_weather_values(
    weather_ds: Optional[Dict[str, Any]],
    wk_date: str,
    m_idx: int,
    match_stats: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """기상 DB에서 (date 1:1 -> year+iso_week -> MM-DD 평년 -> 월평균) 순서로 일사량·기온·상대습도 조회"""
    if weather_ds is None:
        return None, None, None

    mmdd = wk_date[5:]
    ic = parse_date(wk_date).isocalendar()
    yw_key = f"{ic[0]}-W{ic[1]:02d}"

    mj_out: Optional[float] = None
    if wk_date in weather_ds.get("daily", {}):
        mj_out = weather_ds["daily"][wk_date]
        if match_stats is not None:
            match_stats["exact_date_matches"] = match_stats.get("exact_date_matches", 0) + 1
    elif yw_key in weather_ds.get("isoWeekly", {}):
        mj_out = weather_ds["isoWeekly"][yw_key]
        if match_stats is not None:
            match_stats["exact_date_matches"] = match_stats.get("exact_date_matches", 0) + 1
            match_stats["iso_week_matches"] = match_stats.get("iso_week_matches", 0) + 1
    elif mmdd in weather_ds.get("calFallback", {}):
        mj_out = weather_ds["calFallback"][mmdd]
        if match_stats is not None:
            match_stats["mmdd_fallback_matches"] = match_stats.get("mmdd_fallback_matches", 0) + 1
    elif 0 <= m_idx < len(weather_ds.get("monthly", [])):
        mj_out = weather_ds["monthly"][m_idx]
        if match_stats is not None:
            match_stats["monthly_fallback_matches"] = match_stats.get("monthly_fallback_matches", 0) + 1

    t_val: Optional[float] = None
    if wk_date in weather_ds.get("dailyTemp", {}):
        t_val = weather_ds["dailyTemp"][wk_date]
    elif yw_key in weather_ds.get("isoWeeklyTemp", {}):
        t_val = weather_ds["isoWeeklyTemp"][yw_key]
    elif mmdd in weather_ds.get("calTempFallback", {}):
        t_val = weather_ds["calTempFallback"][mmdd]
    elif 0 <= m_idx < len(weather_ds.get("monthlyTemp", [])):
        t_val = weather_ds["monthlyTemp"][m_idx]

    rh_val: Optional[float] = None
    if wk_date in weather_ds.get("dailyRh", {}):
        rh_val = weather_ds["dailyRh"][wk_date]
    elif yw_key in weather_ds.get("isoWeeklyRh", {}):
        rh_val = weather_ds["isoWeeklyRh"][yw_key]
    elif mmdd in weather_ds.get("calRhFallback", {}):
        rh_val = weather_ds["calRhFallback"][mmdd]
    elif 0 <= m_idx < len(weather_ds.get("monthlyRh", [])):
        rh_val = weather_ds["monthlyRh"][m_idx]

    return mj_out, t_val, rh_val


def build_tabular_ml_rows(
    records: List[Dict[str, Any]],
    default_start_date: str = "2027-01-01",
    weather_ds: Optional[Dict[str, Any]] = None,
    match_stats: Optional[Dict[str, Any]] = None,
    standards_ds: Optional[Dict[str, Any]] = None,
    steering_ctx: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    다중 실측 CSV(환경·수확량 로그) 레코드를 구역(zone_id)별로 그룹핑하여
    표준 조인 키(zone_id, week_no, date, timestamp)와 4.6·4.8 마스터 변수코드 및
    cold_start_standards.csv(st_*) 폴백을 반영한 ML 피처 테이블로 변환한다.
    """
    by_zone: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        z_name = normalize_zone_id(rec.get("zone_id"), "Zone_A")
        by_zone.setdefault(z_name, []).append(rec)

    all_out: List[Dict[str, Any]] = []
    for z_name in sorted(by_zone.keys()):
        z_recs = sorted(
            by_zone[z_name],
            key=lambda r: (str(r.get("date") or "9999-99-99"), int(r.get("week_no") or 0)),
        )
        start_dt = parse_date(str(z_recs[0]["date"])) if z_recs and z_recs[0].get("date") else parse_date(default_start_date)
        y_hist: List[float] = []
        pn_hist: List[float] = []
        dli_hist: List[float] = []
        temp_hist: List[float] = []

        for idx, r in enumerate(z_recs):
            wk = int(r.get("week_no") or (idx + 1))
            std_row = _lookup_standard_row(standards_ds, z_name, wk)
            st_ctx = (steering_ctx or {}).get((z_name.lower(), wk), {})
            tk = extract_time_keys(
                raw_date=r.get("date"),
                year=r.get("year"),
                month=r.get("month"),
                iso_week=r.get("iso_week"),
                week_no=wk,
                default_start_date=start_dt.isoformat(),
            )
            wk_date = str(tk["date"] or (start_dt + timedelta(days=max(wk - 1, 0) * 7)).isoformat())
            dt_obj = parse_date(wk_date)
            iso_cal = dt_obj.isocalendar()
            m_idx = dt_obj.month - 1
            env_fb = STANDARD_ENV_MONTHS[m_idx] if 0 <= m_idx < 12 else STANDARD_ENV_MONTHS[0]

            w_mj, w_temp, w_rh = _lookup_weather_values(weather_ds, wk_date, m_idx, match_stats=match_stats)

            mj_out = to_float(r.get("mj_out"))
            if mj_out is None and w_mj is not None:
                mj_out = w_mj

            dli_daily = to_float(r.get("dli_daily") if r.get("dli_daily") is not None else std_row.get("st_dli_daily"))
            if dli_daily is None and mj_out is not None:
                dli_daily = mj_out * PAR_FACTOR_DEFAULT * 0.70
            if dli_daily is None:
                mj_fb = DEFAULT_MONTHLY_MJ[m_idx] if 0 <= m_idx < 12 else 12.0
                mj_out = mj_fb
                dli_daily = mj_fb * PAR_FACTOR_DEFAULT * 0.70
            if mj_out is None:
                mj_out = dli_daily / (PAR_FACTOR_DEFAULT * 0.70)

            t_mean = to_float(r.get("t_mean"))
            if t_mean is None:
                t_mean = w_temp if w_temp is not None else to_float(std_row.get("st_t_mean"), env_fb["temp"])
            if t_mean is None:
                t_mean = env_fb["temp"]
            dif_fb = to_float(st_ctx.get("dif"), 4.5) or 4.5
            t_day = to_float(r.get("t_day"), round(t_mean + dif_fb / 2.0, 1)) or round(t_mean + dif_fb / 2.0, 1)
            t_night = to_float(r.get("t_night"), round(t_mean - dif_fb / 2.0, 1)) or round(t_mean - dif_fb / 2.0, 1)
            dif = to_float(r.get("dif"), st_ctx.get("dif") if st_ctx.get("dif") is not None else (t_day - t_night)) or (t_day - t_night)

            rh_mean = to_float(r.get("rh_mean"))
            if rh_mean is None:
                rh_mean = w_rh if w_rh is not None else env_fb["rh"]
            co2_ppm = to_float(
                r.get("co2_ppm") if r.get("co2_ppm") is not None else r.get("co2_mean"),
                to_float(std_row.get("st_co2_ppm"), env_fb["co2"]),
            ) or env_fb["co2"]

            phys = calc_physiology(t_mean, rh_mean, co2_ppm, dif=dif, dli=dli_daily)
            vpd_mean = to_float(r.get("vpd_mean"), phys["vpd"]) or phys["vpd"]
            eff_w = to_float(r.get("eff_w"), DEFAULT_BASE_EFF) or DEFAULT_BASE_EFF
            sink_part = to_float(r.get("sink_part"), 1.0) or 1.0
            orig_sim = to_float(r.get("orig_kg_sim"), dli_daily * 7.0 * (eff_w / 1000.0) * sink_part) or 0.0
            adj_sim = to_float(r.get("adj_kg_sim"), orig_sim * phys["ktotal"]) or 0.0

            y_act = to_float(r.get("y_actual"))
            y_target_val = to_float(
                r.get("y_target") if r.get("y_target") is not None else std_row.get("st_y_target"),
                adj_sim,
            ) or adj_sim

            ma_3 = to_float(r.get("ma_3week"))
            if ma_3 is None:
                ma_3 = sum(y_hist[-3:]) / len(y_hist[-3:]) if y_hist else to_float(std_row.get("st_ma_3week"), float(adj_sim)) or float(adj_sim)

            pn_daily = to_float(
                r.get("cum_pn_daily") if r.get("cum_pn_daily") is not None else std_row.get("st_cum_pn_daily"),
                dli_daily * 0.65,
            ) or (dli_daily * 0.65)
            pn_hist.append(pn_daily)
            dli_hist.append(dli_daily)
            temp_hist.append(t_mean)

            cum_pn_raw = r.get("cum_pn_8w") if r.get("cum_pn_8w") is not None else r.get("cum_p_n_8w")
            cum_pn_8w = to_float(
                cum_pn_raw if cum_pn_raw is not None else std_row.get("st_cum_pn_8w"),
                sum(pn_hist[-8:]),
            ) or sum(pn_hist[-8:])
            lagged_dli_7w = to_float(
                r.get("lagged_dli_7w") if r.get("lagged_dli_7w") is not None else std_row.get("st_lagged_dli_7w"),
                dli_hist[-8] if len(dli_hist) >= 8 else dli_hist[0],
            ) or dli_daily
            lagged_temp_7w = to_float(
                r.get("lagged_temp_7w") if r.get("lagged_temp_7w") is not None else std_row.get("st_lagged_temp_7w"),
                temp_hist[-8] if len(temp_hist) >= 8 else temp_hist[0],
            ) or t_mean

            y_hist.append(y_act if y_act is not None else float(adj_sim))

            tr_default = clamp(0.75 + (vpd_mean - 0.95) * 0.08, 0.50, 1.00)
            tr_raw = r.get("tr_index") if r.get("tr_index") is not None else r.get("tr_ratio")
            if tr_raw is None:
                tr_raw = st_ctx.get("tr_index") if st_ctx.get("tr_index") is not None else std_row.get("st_tr_index")
            tr_index_val = to_float(tr_raw, tr_default) or tr_default

            w_avg_raw = r.get("w_avg") if r.get("w_avg") is not None else r.get("obs_mass")
            w_avg_val = to_float(
                w_avg_raw if w_avg_raw is not None else std_row.get("st_w_avg"),
                DEFAULT_CONFIG["mass"],
            ) or DEFAULT_CONFIG["mass"]

            ts_str = str(r.get("timestamp") or f"{wk_date}T00:00:00")
            all_out.append({
                "zone_id": z_name,
                "_source_file": r.get("_source_file", ""),
                "week": wk,
                "week_no": wk,
                "start": wk_date,
                "date": wk_date,
                "timestamp": ts_str,
                "year": dt_obj.year,
                "month": dt_obj.month,
                "iso_week": int(iso_cal[1]),
                "y_actual": y_act,
                "y_target": float(y_target_val),
                "w_avg": float(w_avg_val),
                "orig_kg_sim": float(orig_sim),
                "adj_kg_sim": float(adj_sim),
                "has_harvest_potential": True,
                "ma_3week": float(ma_3),
                "dli_daily": float(dli_daily),
                "nat_dli": float(to_float(r.get("nat_dli"), dli_daily) or dli_daily),
                "add_dli": float(to_float(r.get("add_dli"), 0.0) or 0.0),
                "mj_out": float(mj_out),
                "eff_w": float(eff_w),
                "t_day": float(t_day),
                "t_night": float(t_night),
                "t_mean": float(t_mean),
                "dif": float(dif),
                "rh_mean": float(rh_mean),
                "vpd_mean": float(vpd_mean),
                "co2_ppm": float(co2_ppm),
                "rtr": float(to_float(r.get("rtr") if r.get("rtr") is not None else st_ctx.get("rtr"), phys["rtr"]) or phys["rtr"]),
                "k_vpd": float(to_float(r.get("k_vpd"), phys["kvpd"]) or phys["kvpd"]),
                "k_temp": float(to_float(r.get("k_temp"), phys["ktemp"]) or phys["ktemp"]),
                "k_co2": float(to_float(r.get("k_co2"), phys["kco2"]) or phys["kco2"]),
                "k_light": float(to_float(r.get("k_light"), phys["klight"]) or phys["klight"]),
                "k_total": float(to_float(r.get("k_total"), phys["ktotal"]) or phys["ktotal"]),
                "dyn_lag": float(to_float(r.get("dyn_lag"), 45.0) or 45.0),
                "sink_part": float(sink_part),
                "ss_ratio": float(to_float(r.get("ss_ratio"), 1.0) or 1.0),
                "fruit_load": float(to_float(r.get("fruit_load") if r.get("fruit_load") is not None else std_row.get("st_fruit_load"), 1.0) or 1.0),
                "cum_pn_8w": float(cum_pn_8w),
                "cum_pn_daily": float(pn_daily),
                "tr_index": float(tr_index_val),
                "lagged_dli_7w": float(lagged_dli_7w),
                "lagged_temp_7w": float(lagged_temp_7w),
            })

    return all_out


# ==============================================================================
# 6. HTML 시뮬레이터 결과 -> ML 피처 테이블 구축 (+ 기존 SQLite/CSV 폴백 지원)
# ==============================================================================
def build_ml_rows_from_simulation(
    sim: Dict[str, Any],
    calib_rows: List[Dict[str, Optional[float]]],
    zone_id: str = "Zone_A",
    standards_ds: Optional[Dict[str, Any]] = None,
    steering_ctx: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    harvest = sim["harvest"]
    obs_history: List[float] = []
    pn_history: List[float] = []
    dli_history: List[float] = []
    temp_history: List[float] = []
    rows_ml: List[Dict[str, Any]] = []
    z_clean = normalize_zone_id(zone_id, "Zone_A")

    for hi, h in enumerate(harvest):
        ob = calib_rows[hi] if hi < len(calib_rows) else {}
        y_actual = to_float(ob.get("obsKg")) if isinstance(ob, dict) else None
        wk_no = int(h["week"])
        std_row = _lookup_standard_row(standards_ds, z_clean, wk_no)
        st_ctx = (steering_ctx or {}).get((z_clean.lower(), wk_no), {})

        ma_3 = sum(obs_history[-3:]) / len(obs_history[-3:]) if obs_history else float(h["adjKg"])
        pn_daily = float(h["dli_daily"]) * 0.65
        pn_history.append(pn_daily)
        dli_history.append(float(h["dli_daily"]))
        temp_history.append(float(h["t_mean"]))
        cum_pn_8w = sum(pn_history[-8:])
        lagged_dli_7w = dli_history[-8] if len(dli_history) >= 8 else dli_history[0]
        lagged_temp_7w = temp_history[-8] if len(temp_history) >= 8 else temp_history[0]

        # 과거 실측치가 있으면 이동평균 이력에 반영, 없으면 물리 모델 기반 값으로 연속성 유지
        obs_history.append(y_actual if y_actual is not None else float(h["adjKg"]))

        has_harvest_potential = (float(h["adjKg"]) > 1e-6) or (float(h["origKg"]) > 1e-6) or (y_actual is not None)
        dt_at: date = h["at"]
        iso_cal = dt_at.isocalendar()
        w_avg_obs = to_float(ob.get("obsMass")) if isinstance(ob, dict) else None
        w_avg_val = w_avg_obs if w_avg_obs is not None else float(h.get("predMass", DEFAULT_CONFIG["mass"]) or DEFAULT_CONFIG["mass"])
        y_target_val = to_float(std_row.get("st_y_target"), float(h["adjKg"])) or float(h["adjKg"])
        tr_default = clamp(0.75 + (float(h["vpd_mean"]) - 0.95) * 0.08, 0.50, 1.00)
        tr_index_val = to_float(
            st_ctx.get("tr_index") if st_ctx.get("tr_index") is not None else std_row.get("st_tr_index"),
            tr_default,
        ) or tr_default
        co2_val = float(h.get("co2_ppm", h.get("co2_mean", 400.0)))

        rows_ml.append({
            "zone_id": z_clean,
            "week": wk_no,
            "week_no": wk_no,
            "start": dt_at.isoformat(),
            "date": dt_at.isoformat(),
            "timestamp": f"{dt_at.isoformat()}T00:00:00",
            "year": dt_at.year,
            "month": dt_at.month,
            "iso_week": int(iso_cal[1]),
            "y_actual": y_actual,
            "y_target": float(y_target_val),
            "w_avg": float(w_avg_val),
            "orig_kg_sim": float(h["origKg"]),
            "adj_kg_sim": float(h["adjKg"]),
            "has_harvest_potential": has_harvest_potential,
            # HTML-동기화 + 4.6·4.8 피처
            "ma_3week": float(ma_3),
            "dli_daily": float(h["dli_daily"]),
            "nat_dli": float(h["nat_dli"]),
            "add_dli": float(h["add_dli"]),
            "mj_out": float(h["mj_out"]),
            "eff_w": float(h["eff_w"]),
            "t_day": float(h["t_day"]),
            "t_night": float(h["t_night"]),
            "t_mean": float(h["t_mean"]),
            "dif": float(to_float(st_ctx.get("dif"), h["dif"]) or h["dif"]),
            "rh_mean": float(h["rh_mean"]),
            "vpd_mean": float(h["vpd_mean"]),
            "co2_ppm": co2_val,
            "rtr": float(to_float(st_ctx.get("rtr"), h["rtr"]) or h["rtr"]),
            "k_vpd": float(h["k_vpd"]),
            "k_temp": float(h["k_temp"]),
            "k_co2": float(h["k_co2"]),
            "k_light": float(h["k_light"]),
            "k_total": float(h["k_total"]),
            "dyn_lag": float(h["avgLag"]),
            "sink_part": float(h["avgSink"]),
            "ss_ratio": float(h["ss_ratio"]),
            "fruit_load": float(h["fruit_load"]),
            "cum_pn_8w": float(cum_pn_8w),
            "cum_pn_daily": float(pn_daily),
            "tr_index": float(tr_index_val),
            "lagged_dli_7w": float(lagged_dli_7w),
            "lagged_temp_7w": float(lagged_temp_7w),
        })

    return rows_ml


def load_legacy_tabular_records(
    db_path: str = "smartfarm_yield_swing.db",
    csv_path: str = "raw_yield_source.csv",
    zone_id: str = "Zone_A",
    season_start_date: str = "2026-09-01",
    standards_ds: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """기존 SQLite DB 또는 raw_yield_source.csv를 로드하고 누락된 HTML/4.6·4.8 피처를 보완"""
    raw_records: List[Dict[str, Any]] = []
    src_name = ""

    if Path(db_path).exists():
        conn = sqlite3.connect(db_path)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.execute("SELECT * FROM weekly_yield_data")
            raw_records = [dict(r) for r in cur.fetchall()]
            src_name = f"sqlite:{db_path}"
        finally:
            conn.close()
    elif Path(csv_path).exists():
        text = decode_text_auto(Path(csv_path))
        reader = csv.DictReader(text.splitlines())
        raw_records = [dict(r) for r in reader]
        src_name = f"csv:{csv_path}"
    else:
        raise FileNotFoundError(
            "입력 데이터를 찾을 수 없습니다. HTML에서 내보낸 JSON/CSV(--plan, --masterplan-csv, --calib-csv) "
            f"또는 '{db_path}' / '{csv_path}' 파일을 준비해 주세요."
        )

    zone_rows = [r for r in raw_records if str(r.get("zone_id", zone_id)) == zone_id]
    if not zone_rows and raw_records:
        zone_rows = raw_records
    zone_rows.sort(key=lambda r: int(to_float(r.get("week_no") or r.get("week"), 0) or 0))

    start_dt = parse_date(season_start_date)
    y_hist: List[float] = []
    pn_hist: List[float] = []
    dli_hist: List[float] = []
    temp_hist: List[float] = []
    out: List[Dict[str, Any]] = []

    for idx, r in enumerate(zone_rows):
        wk = int(to_float(r.get("week_no") or r.get("week"), idx + 1) or (idx + 1))
        std_row = _lookup_standard_row(standards_ds, zone_id, wk)
        wk_date = str(r.get("date") or (start_dt + timedelta(days=max(wk - 1, 0) * 7)).isoformat())
        y_act = to_float(r.get(TARGET) or r.get("obsKg") or r.get("obs_kg"))

        mj_out = to_float(r.get("rad_mj") or r.get("mj_out"))
        dli_daily = to_float(r.get("dli_daily") or r.get("dli") or r.get("solar_dli") or std_row.get("st_dli_daily"))
        if dli_daily is None and mj_out is not None:
            dli_daily = mj_out * PAR_FACTOR_DEFAULT * 0.70
        if dli_daily is None:
            dli_daily = 18.0
        if mj_out is None:
            mj_out = dli_daily / (PAR_FACTOR_DEFAULT * 0.70)

        t_mean = to_float(
            r.get("t_mean") or r.get("t_avg") or r.get("temp_mean") or r.get("T24") or std_row.get("st_t_mean"),
            21.5,
        ) or 21.5
        t_day = to_float(r.get("t_day"), round(t_mean + 2.25, 1)) or round(t_mean + 2.25, 1)
        t_night = to_float(r.get("t_night"), round(t_mean - 2.25, 1)) or round(t_mean - 2.25, 1)
        dif = to_float(r.get("dif") or r.get("dif_temp"), t_day - t_night) or (t_day - t_night)
        rh_mean = to_float(r.get("rh_mean") or r.get("rh"), 72.0) or 72.0
        co2_ppm = to_float(r.get("co2_ppm") or r.get("co2_mean") or r.get("co2") or std_row.get("st_co2_ppm"), 600.0) or 600.0

        phys = calc_physiology(t_mean, rh_mean, co2_ppm, dif=dif, dli=dli_daily)
        vpd_mean = to_float(r.get("vpd_mean"), phys["vpd"]) or phys["vpd"]
        eff_w = to_float(r.get("eff_w"), DEFAULT_BASE_EFF) or DEFAULT_BASE_EFF
        sink_part = to_float(r.get("sink_part"), 1.0) or 1.0
        orig_sim = to_float(r.get("orig_kg_sim"), dli_daily * 7.0 * (eff_w / 1000.0) * sink_part) or 0.0
        adj_sim = to_float(r.get("adj_kg_sim"), orig_sim * phys["ktotal"]) or 0.0

        ma_3 = to_float(r.get("ma_3week"))
        if ma_3 is None:
            ma_3 = sum(y_hist[-3:]) / len(y_hist[-3:]) if y_hist else 0.0

        pn_daily = to_float(r.get("cum_pn_daily") or std_row.get("st_cum_pn_daily"), dli_daily * 0.65) or (dli_daily * 0.65)
        pn_hist.append(pn_daily)
        dli_hist.append(dli_daily)
        temp_hist.append(t_mean)
        cum_pn_8w = to_float(
            r.get("cum_pn_8w") if r.get("cum_pn_8w") is not None else r.get("cum_p_n_8w"),
            sum(pn_hist[-8:]),
        ) or sum(pn_hist[-8:])
        lagged_dli_7w = to_float(r.get("lagged_dli_7w") or std_row.get("st_lagged_dli_7w"), dli_hist[-8] if len(dli_hist) >= 8 else dli_hist[0]) or dli_daily
        lagged_temp_7w = to_float(r.get("lagged_temp_7w") or std_row.get("st_lagged_temp_7w"), temp_hist[-8] if len(temp_hist) >= 8 else temp_hist[0]) or t_mean
        if y_act is not None:
            y_hist.append(y_act)

        w_avg_val = to_float(
            r.get("w_avg") or r.get("fruit_weight_avg") or r.get("avg_fruit_weight") or r.get("obs_mass") or std_row.get("st_w_avg"),
            DEFAULT_CONFIG["mass"],
        ) or DEFAULT_CONFIG["mass"]
        tr_idx_val = to_float(
            r.get("tr_index") if r.get("tr_index") is not None else r.get("tr_ratio"),
            to_float(std_row.get("st_tr_index"), 0.75),
        ) or 0.75
        y_target_val = to_float(r.get("y_target") or std_row.get("st_y_target"), adj_sim) or adj_sim

        out.append({
            "zone_id": normalize_zone_id(zone_id, "Zone_A"),
            "week": wk,
            "week_no": wk,
            "start": wk_date,
            "date": wk_date,
            "timestamp": str(r.get("timestamp") or f"{wk_date}T00:00:00"),
            "y_actual": y_act,
            "y_target": float(y_target_val),
            "w_avg": float(w_avg_val),
            "orig_kg_sim": float(orig_sim),
            "adj_kg_sim": float(adj_sim),
            "has_harvest_potential": True,
            "ma_3week": float(ma_3),
            "dli_daily": float(dli_daily),
            "nat_dli": float(to_float(r.get("nat_dli"), dli_daily) or dli_daily),
            "add_dli": float(to_float(r.get("add_dli"), 0.0) or 0.0),
            "mj_out": float(mj_out),
            "eff_w": float(eff_w),
            "t_day": float(t_day),
            "t_night": float(t_night),
            "t_mean": float(t_mean),
            "dif": float(dif),
            "rh_mean": float(rh_mean),
            "vpd_mean": float(vpd_mean),
            "co2_ppm": float(co2_ppm),
            "rtr": float(phys["rtr"]),
            "k_vpd": float(phys["kvpd"]),
            "k_temp": float(phys["ktemp"]),
            "k_co2": float(phys["kco2"]),
            "k_light": float(phys["klight"]),
            "k_total": float(phys["ktotal"]),
            "dyn_lag": float(to_float(r.get("dyn_lag"), 45.0) or 45.0),
            "sink_part": float(sink_part),
            "ss_ratio": float(to_float(r.get("ss_ratio"), 1.0) or 1.0),
            "fruit_load": float(to_float(r.get("fruit_load") or std_row.get("st_fruit_load"), 1.0) or 1.0),
            "cum_pn_8w": float(cum_pn_8w),
            "cum_pn_daily": float(pn_daily),
            "tr_index": float(tr_idx_val),
            "lagged_dli_7w": float(lagged_dli_7w),
            "lagged_temp_7w": float(lagged_temp_7w),
        })

    return out, src_name


# ==============================================================================
# 7. 머신러닝 모델 (scikit-learn RandomForest 우선 · 미설치 환경용 순수 Python 폴백)
# ==============================================================================
class _PureDecisionTree:
    """scikit-learn 미설치 환경에서도 동작하는 경량 회귀 의사결정나무"""

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 2, max_features: Optional[int] = None, rng: Optional[random.Random] = None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng or random.Random(42)
        self.tree: Any = 0.0

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        indices = list(range(len(X)))
        self.tree = self._build(X, y, indices, depth=0)

    def _build(self, X: List[List[float]], y: List[float], idxs: List[int], depth: int) -> Any:
        n = len(idxs)
        mean_y = sum(y[i] for i in idxs) / n
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return mean_y
        first_y = y[idxs[0]]
        if all(abs(y[i] - first_y) < 1e-12 for i in idxs):
            return mean_y

        n_feats = len(X[0])
        feat_pool = list(range(n_feats))
        if self.max_features and self.max_features < n_feats:
            feat_pool = self.rng.sample(feat_pool, self.max_features)

        total_sum = sum(y[i] for i in idxs)
        total_sq = sum(y[i] * y[i] for i in idxs)
        best_sse = total_sq - (total_sum * total_sum) / n
        best_feat = -1
        best_thr = 0.0
        best_left: List[int] = []
        best_right: List[int] = []

        for f in feat_pool:
            sorted_idx = sorted(idxs, key=lambda i: X[i][f])
            left_sum = 0.0
            left_sq = 0.0
            for pos in range(n - 1):
                idx_cur = sorted_idx[pos]
                yv = y[idx_cur]
                left_sum += yv
                left_sq += yv * yv
                left_cnt = pos + 1
                right_cnt = n - left_cnt
                if left_cnt < self.min_samples_leaf or right_cnt < self.min_samples_leaf:
                    continue
                v_cur = X[idx_cur][f]
                v_nxt = X[sorted_idx[pos + 1]][f]
                if v_cur == v_nxt:
                    continue
                right_sum = total_sum - left_sum
                right_sq = total_sq - left_sq
                sse = (left_sq - (left_sum * left_sum) / left_cnt) + (right_sq - (right_sum * right_sum) / right_cnt)
                if sse < best_sse - 1e-12:
                    best_sse = sse
                    best_feat = f
                    best_thr = 0.5 * (v_cur + v_nxt)
                    best_left = sorted_idx[:left_cnt]
                    best_right = sorted_idx[left_cnt:]

        if best_feat < 0:
            return mean_y
        return (
            best_feat,
            best_thr,
            self._build(X, y, best_left, depth + 1),
            self._build(X, y, best_right, depth + 1),
        )

    def predict_one(self, row: List[float]) -> float:
        node = self.tree
        while isinstance(node, tuple):
            feat, thr, left, right = node
            node = left if row[feat] <= thr else right
        return float(node)


class PureRandomForestRegressor:
    """scikit-learn 미설치 환경용 Bagging 회귀 포레스트 폴백"""

    def __init__(self, n_estimators: int = 80, max_depth: int = 5, min_samples_leaf: int = 2, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees: List[_PureDecisionTree] = []

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        rng = random.Random(self.random_state)
        n = len(X)
        m_feat = max(1, int(math.sqrt(len(X[0])) * 1.5)) if X else 1
        self.trees = []
        for _ in range(self.n_estimators):
            sample_idx = [rng.randrange(n) for _ in range(n)]
            Xs = [X[i] for i in sample_idx]
            ys = [y[i] for i in sample_idx]
            t = _PureDecisionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=m_feat,
                rng=rng,
            )
            t.fit(Xs, ys)
            self.trees.append(t)

    def predict(self, X: List[List[float]]) -> List[float]:
        return [sum(t.predict_one(row) for t in self.trees) / len(self.trees) for row in X]


def _clip_ml_pred(val: float, max_bound: float) -> float:
    if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
        return 0.0
    return min(max_bound, max(0.0, float(val)))


def _make_kfold_indices(n: int, n_splits: int, seed: int = 42) -> List[Tuple[List[int], List[int]]]:
    if n < 2 or n_splits < 2:
        return []
    k = min(n, max(2, int(n_splits)))
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    folds: List[List[int]] = [indices[i::k] for i in range(k)]
    splits: List[Tuple[List[int], List[int]]] = []
    for i in range(k):
        val_idx = folds[i]
        tr_idx = [idx for j, f in enumerate(folds) if j != i for idx in f]
        if tr_idx and val_idx:
            splits.append((tr_idx, val_idx))
    return splits


def _build_rf_model_fn(
    X_sub: List[List[float]],
    y_sub: List[float],
    max_bound: float,
    features_used: Optional[List[str]] = None,
    rf_hyper: Optional[Dict[str, Any]] = None,
) -> Tuple[Callable[[List[List[float]]], List[float]], str, str]:
    feats = features_used or FEATURES
    hp = rf_hyper or {}
    n = len(X_sub)
    leaf_max = int(hp.get("min_samples_leaf_max", 2))
    leaf_sz = max(1, min(leaf_max, n // 2))
    n_est = int(hp.get("n_estimators", 200))
    m_depth = int(hp.get("max_depth", 6))
    r_state = int(hp.get("random_state", 42))

    use_sklearn = SklearnRandomForestRegressor is not None and pd is not None and np is not None
    if use_sklearn:
        X_df = pd.DataFrame(X_sub, columns=feats).fillna(0.0)
        y_ser = pd.Series(y_sub, dtype=float)
        rf = SklearnRandomForestRegressor(
            n_estimators=n_est,
            max_depth=m_depth,
            min_samples_leaf=leaf_sz,
            random_state=r_state,
        )
        rf.fit(X_df, y_ser)

        def predict_batch(rows_x: List[List[float]]) -> List[float]:
            q_df = pd.DataFrame(rows_x, columns=feats).fillna(0.0)
            preds = rf.predict(q_df)
            return [_clip_ml_pred(float(v), max_bound) for v in preds]

        return (
            predict_batch,
            "RandomForestRegressor (HTML-Physics Sync)",
            f"n_estimators={n_est}, max_depth={m_depth}, min_samples_leaf={leaf_sz}",
        )

    pure_hp = hp.get("pure_py_fallback") or {}
    pure_n = int(pure_hp.get("n_estimators", 80))
    pure_d = int(pure_hp.get("max_depth", 5))
    rf_pure = PureRandomForestRegressor(
        n_estimators=pure_n,
        max_depth=pure_d,
        min_samples_leaf=leaf_sz,
        random_state=r_state,
    )
    rf_pure.fit(X_sub, y_sub)

    def predict_batch_pure(rows_x: List[List[float]]) -> List[float]:
        preds = rf_pure.predict(rows_x)
        return [_clip_ml_pred(float(v), max_bound) for v in preds]

    return (
        predict_batch_pure,
        "RandomForestRegressor-PurePy (HTML-Physics Sync)",
        f"PurePy Bagging(n={pure_n}, max_depth={pure_d}, min_samples_leaf={leaf_sz})",
    )


def _build_hgb_model_fn(
    X_sub: List[List[float]],
    y_sub: List[float],
    max_bound: float,
    min_safe_samples: int = MIN_HGB_SAFE_SAMPLES,
    features_used: Optional[List[str]] = None,
    hgb_hyper: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Callable[[List[List[float]]], List[float]]], str, str]:
    feats = features_used or FEATURES
    hp = hgb_hyper or {}
    n = len(X_sub)
    if SklearnHistGradientBoostingRegressor is None or pd is None or np is None:
        return (
            None,
            "HistGradientBoostingRegressor",
            "scikit-learn HistGradientBoostingRegressor 미지원 환경 -> RF 폴백",
        )
    if n < min_safe_samples:
        return (
            None,
            "HistGradientBoostingRegressor",
            f"소표본 안전장치 적용 (샘플 {n}건 < 최소 {min_safe_samples}건 -> RF 폴백)",
        )

    small_thr = int(hp.get("small_sample_threshold", 20))
    r_state = int(hp.get("random_state", 42))
    # 소표본 구간에서는 과적합/발산·상수 예측(기본 min_samples_leaf=20) 방지를 위해 얕은 트리 + L2 정규화 적용
    if n < small_thr:
        cfg_s = hp.get("small_sample") or {}
        max_iter = int(cfg_s.get("max_iter", 60))
        learning_rate = float(cfg_s.get("learning_rate", 0.06))
        max_depth = int(cfg_s.get("max_depth", 3))
        max_leaf_nodes = int(cfg_s.get("max_leaf_nodes", 7))
        min_samples_leaf = max(
            int(cfg_s.get("min_samples_leaf_min", 2)),
            min(int(cfg_s.get("min_samples_leaf_max", 5)), n // 3),
        )
        l2_reg = float(cfg_s.get("l2_regularization", 2.0))
        max_bins = min(int(cfg_s.get("max_bins_max", 64)), max(8, n * 2))
        regime_note = f"소표본 안전 정규화(n={n}, depth={max_depth}, leaf={min_samples_leaf}, l2={l2_reg})"
    else:
        cfg_l = hp.get("standard") or {}
        max_iter = int(cfg_l.get("max_iter", 120))
        learning_rate = float(cfg_l.get("learning_rate", 0.06))
        max_depth = int(cfg_l.get("max_depth", 4))
        max_leaf_nodes = int(cfg_l.get("max_leaf_nodes", 15))
        min_samples_leaf = max(
            int(cfg_l.get("min_samples_leaf_min", 3)),
            min(int(cfg_l.get("min_samples_leaf_max", 10)), n // 5),
        )
        l2_reg = float(cfg_l.get("l2_regularization", 1.0))
        max_bins = min(int(cfg_l.get("max_bins_max", 128)), max(16, n * 2))
        regime_note = f"표준 정규화(n={n}, depth={max_depth}, leaf={min_samples_leaf}, l2={l2_reg})"

    try:
        X_df = pd.DataFrame(X_sub, columns=feats).fillna(0.0)
        y_ser = pd.Series(y_sub, dtype=float)
        hgb = SklearnHistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_reg,
            max_bins=max_bins,
            early_stopping=False,
            random_state=r_state,
        )
        hgb.fit(X_df, y_ser)

        def predict_batch(rows_x: List[List[float]]) -> List[float]:
            q_df = pd.DataFrame(rows_x, columns=feats).fillna(0.0)
            preds = hgb.predict(q_df)
            return [_clip_ml_pred(float(v), max_bound) for v in preds]

        return (
            predict_batch,
            "HistGradientBoostingRegressor (HTML-Physics Sync)",
            regime_note,
        )
    except Exception as exc:
        return (
            None,
            "HistGradientBoostingRegressor",
            f"HGB 학습 예외({exc}) -> RF 폴백",
        )


def _compute_regression_metrics(y_true: List[float], y_pred: List[float]) -> Tuple[float, float, float]:
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0
    abs_sum = 0.0
    sq_sum = 0.0
    bias_sum = 0.0
    for yt, yp in zip(y_true, y_pred):
        err = round(float(yp), 3) - float(yt)
        abs_sum += abs(err)
        sq_sum += err * err
        bias_sum += err
    return round(abs_sum / n, 4), round(math.sqrt(sq_sum / n), 4), round(bias_sum / n, 4)


def _rollout_timeline_predictions(
    rows_ml: List[Dict[str, Any]],
    train_rows: List[Dict[str, Any]],
    train_target: List[Dict[str, Any]],
    obs_target: List[Dict[str, Any]],
    resolved_base_week: int,
    predict_batch_fn: Callable[[List[List[float]]], List[float]],
    features_used: Optional[List[str]] = None,
) -> Tuple[List[float], float, float, float, int]:
    feats = features_used or FEATURES
    last_train = train_rows[-1]
    history_y = [float(r["y_actual"]) for r in (train_target if train_target else train_rows)]
    y_hats: List[float] = []
    obs_y_true: List[float] = []
    obs_y_pred: List[float] = []

    def predict_one(feat_map: Dict[str, float]) -> float:
        return float(predict_batch_fn([[feat_map[f] for f in feats]])[0])

    for r in rows_ml:
        wk = int(r["week"])
        if not r.get("has_harvest_potential", True) and r["y_actual"] is None:
            y_hat = 0.0
        elif wk <= resolved_base_week or not obs_target:
            feat_map = {f: float(r.get(f, 0.0) or 0.0) for f in feats}
            y_hat = max(0.0, predict_one(feat_map))
        else:
            steps = wk - resolved_base_week
            decay = math.exp(-0.25 * steps)
            ma3 = sum(history_y[-3:]) / len(history_y[-3:]) if history_y else float(r["adj_kg_sim"])
            feat_map = {f: float(r.get(f, 0.0) or 0.0) for f in feats}
            if "ma_3week" in feat_map:
                feat_map["ma_3week"] = ma3
            for blend_col in ("dli_daily", "t_mean", "vpd_mean"):
                if blend_col in feat_map and blend_col in last_train:
                    feat_map[blend_col] = float(r[blend_col]) * (1.0 - 0.35 * decay) + float(last_train[blend_col]) * (0.35 * decay)
            y_hat = max(0.0, predict_one(feat_map))
            history_y.append(y_hat)

        y_hat_round = round(y_hat, 3)
        y_hats.append(y_hat_round)
        if r["y_actual"] is not None:
            obs_y_true.append(float(r["y_actual"]))
            obs_y_pred.append(y_hat_round)

    if obs_y_true:
        mae, rmse, bias = _compute_regression_metrics(obs_y_true, obs_y_pred)
        eval_cnt = len(obs_y_true)
    else:
        tr_x = [[float(tr_r.get(f, 0.0) or 0.0) for f in feats] for tr_r in train_rows]
        tr_y = [float(tr_r["y_actual"]) for tr_r in train_rows]
        tr_pred = predict_batch_fn(tr_x)
        mae, rmse, bias = _compute_regression_metrics(tr_y, tr_pred)
        eval_cnt = len(train_rows)

    return y_hats, mae, rmse, bias, eval_cnt


def fit_and_predict_ml(
    rows_ml: List[Dict[str, Any]],
    base_week: Optional[int],
    min_weeks: int,
    extra_train_rows: Optional[List[Dict[str, Any]]] = None,
    model_choice: str = DEFAULT_MODEL_CHOICE,
    select_metric: str = DEFAULT_SELECT_METRIC,
    registry: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    실측 주차(+ 다중 폴더의 타 구역/타 시점 학습 데이터)로 RandomForestRegressor 및
    HistGradientBoostingRegressor를 비교 학습한 뒤 검증 오차(MAE/RMSE) 또는 사용자 지정 기준으로
    대표 모델을 선택하고 전체 작기(과거 적합 + 단기 3~4주 및 시즌 전체 롤아웃) 예측 및 오차 지표를 산출한다.
    """
    reg = registry or default_yield_model_registry()
    features_used = list(reg.get("features_order") or FEATURES)
    holdout_cfg = reg.get("holdout_window") or {}
    hyper_cfg = reg.get("hyperparameters") or {}
    rf_hyper = hyper_cfg.get("RandomForestRegressor") or {}
    hgb_hyper = hyper_cfg.get("HistGradientBoostingRegressor") or {}

    obs_target = [r for r in rows_ml if r["y_actual"] is not None]
    extra_obs = [r for r in (extra_train_rows or []) if r.get("y_actual") is not None]
    if not obs_target and not extra_obs:
        raise ValueError("학습에 사용할 실측 수확량(y_actual / obsKg / 실측수확량) 데이터가 없습니다.")

    if base_week is not None:
        resolved_base_week = base_week
    elif obs_target:
        resolved_base_week = max(r["week"] for r in obs_target)
    else:
        resolved_base_week = max(r["week"] for r in extra_obs)

    train_target = [r for r in obs_target if r["week"] <= resolved_base_week]
    train_rows = train_target + extra_obs
    if len(train_rows) < min_weeks:
        raise ValueError(
            f"학습 데이터가 부족합니다 ({len(train_rows)}건, 기준 주차 {resolved_base_week}주 이하). "
            f"최소 {min_weeks}개 이상의 실측 데이터가 필요합니다 (--min-weeks 옵션으로 조정 가능)."
        )

    req_model = str(model_choice or DEFAULT_MODEL_CHOICE).strip().lower()
    if req_model not in SUPPORTED_MODEL_CHOICES:
        req_model = DEFAULT_MODEL_CHOICE
    sel_metric = str(select_metric or DEFAULT_SELECT_METRIC).strip().lower()
    if sel_metric not in SUPPORTED_SELECT_METRICS:
        sel_metric = DEFAULT_SELECT_METRIC

    X_train_list = [[float(it.get(f, 0.0) or 0.0) for f in features_used] for it in train_rows]
    y_train_list = [float(r["y_actual"]) for r in train_rows]
    n_train = len(train_rows)
    max_y_train = max(y_train_list) if y_train_list else 0.0
    max_pred_bound = max(max_y_train * 1.65, max_y_train + 1.5) if max_y_train > 0.0 else 10.0

    min_hgb_safe = int(holdout_cfg.get("min_hgb_safe_samples", hgb_hyper.get("min_safe_samples", MIN_HGB_SAFE_SAMPLES)))
    cv_seed = int(holdout_cfg.get("random_state", 42))
    small_cv_thr = int(holdout_cfg.get("small_sample_cv_threshold", 10))
    cv_small_k = int(holdout_cfg.get("cv_folds_small", 3))
    cv_std_k = int(holdout_cfg.get("cv_folds_standard", 5))
    short_horizon = max(3, int(holdout_cfg.get("short_term_horizon_weeks", 4)))

    # 1) 두 모델 전체 학습셋 학습 + 소표본 안전장치 체크
    rf_predict_fn, rf_name, rf_note = _build_rf_model_fn(
        X_train_list, y_train_list, max_pred_bound, features_used=features_used, rf_hyper=rf_hyper
    )
    hgb_predict_fn, hgb_name, hgb_note = _build_hgb_model_fn(
        X_train_list, y_train_list, max_pred_bound,
        min_safe_samples=min_hgb_safe, features_used=features_used, hgb_hyper=hgb_hyper,
    )

    # 2) 교차검증(K-Fold OOF) 오차 산출
    cv_splits: List[Tuple[List[int], List[int]]] = []
    if n_train >= 4:
        k_folds = cv_small_k if n_train < small_cv_thr else cv_std_k
        cv_splits = _make_kfold_indices(n_train, k_folds, seed=cv_seed)

    # RF 검증 오차
    if cv_splits:
        rf_oof_true: List[float] = []
        rf_oof_pred: List[float] = []
        for tr_idx, va_idx in cv_splits:
            fold_fn, _, _ = _build_rf_model_fn(
                [X_train_list[i] for i in tr_idx],
                [y_train_list[i] for i in tr_idx],
                max_pred_bound,
                features_used=features_used,
                rf_hyper=rf_hyper,
            )
            preds_va = fold_fn([X_train_list[i] for i in va_idx])
            rf_oof_true.extend(y_train_list[i] for i in va_idx)
            rf_oof_pred.extend(preds_va)
        rf_cv_mae, rf_cv_rmse, _ = _compute_regression_metrics(rf_oof_true, rf_oof_pred)
        rf_eval_method = f"{len(cv_splits)}-Fold CV"
    else:
        rf_in_pred = rf_predict_fn(X_train_list)
        rf_cv_mae, rf_cv_rmse, _ = _compute_regression_metrics(y_train_list, rf_in_pred)
        rf_eval_method = "학습셋 적합(초소표본)"

    # RF 타임라인 롤아웃
    rf_preds, rf_mae, rf_rmse, rf_bias, obs_eval_cnt = _rollout_timeline_predictions(
        rows_ml, train_rows, train_target, obs_target, resolved_base_week, rf_predict_fn, features_used=features_used
    )

    # HGB 검증 오차 & 타임라인 롤아웃
    hgb_preds: Optional[List[float]] = None
    hgb_cv_mae: Optional[float] = None
    hgb_cv_rmse: Optional[float] = None
    hgb_mae: Optional[float] = None
    hgb_rmse: Optional[float] = None
    hgb_bias: Optional[float] = None
    hgb_eval_method = "미실행(소표본·안전폴백)"
    hgb_status = "fallback_skipped"

    if hgb_predict_fn is not None:
        hgb_status = "trained"
        if cv_splits:
            hgb_oof_true: List[float] = []
            hgb_oof_pred: List[float] = []
            hgb_cv_ok = True
            for tr_idx, va_idx in cv_splits:
                fold_hgb_fn, _, _ = _build_hgb_model_fn(
                    [X_train_list[i] for i in tr_idx],
                    [y_train_list[i] for i in tr_idx],
                    max_pred_bound,
                    min_safe_samples=4,
                    features_used=features_used,
                    hgb_hyper=hgb_hyper,
                )
                if fold_hgb_fn is None:
                    hgb_cv_ok = False
                    break
                preds_va = fold_hgb_fn([X_train_list[i] for i in va_idx])
                hgb_oof_true.extend(y_train_list[i] for i in va_idx)
                hgb_oof_pred.extend(preds_va)
            if hgb_cv_ok and hgb_oof_true:
                hgb_cv_mae, hgb_cv_rmse, _ = _compute_regression_metrics(hgb_oof_true, hgb_oof_pred)
                hgb_eval_method = f"{len(cv_splits)}-Fold CV"
            else:
                hgb_in_pred = hgb_predict_fn(X_train_list)
                hgb_cv_mae, hgb_cv_rmse, _ = _compute_regression_metrics(y_train_list, hgb_in_pred)
                hgb_eval_method = "학습셋 적합(폴백)"
        else:
            hgb_in_pred = hgb_predict_fn(X_train_list)
            hgb_cv_mae, hgb_cv_rmse, _ = _compute_regression_metrics(y_train_list, hgb_in_pred)
            hgb_eval_method = "학습셋 적합(초소표본)"

        hgb_preds, hgb_mae, hgb_rmse, hgb_bias, _ = _rollout_timeline_predictions(
            rows_ml, train_rows, train_target, obs_target, resolved_base_week, hgb_predict_fn, features_used=features_used
        )

    # 3) 대표 모델 선택 로직
    if hgb_status != "trained" or hgb_preds is None or hgb_cv_mae is None or hgb_cv_rmse is None:
        selected_key = "rf"
        if req_model == "hgb":
            selection_reason = f"HistGradientBoostingRegressor 요청되었으나 {hgb_note}"
        else:
            selection_reason = f"HistGradientBoostingRegressor 미적용 ({hgb_note}) -> RandomForestRegressor 자동 선택"
    elif req_model == "rf":
        selected_key = "rf"
        score_v = rf_cv_mae if sel_metric == "mae" else rf_cv_rmse
        selection_reason = f"사용자 지정 모델: RandomForestRegressor (검증 {sel_metric.upper()}={score_v:.4f} kg/㎡)"
    elif req_model == "hgb":
        selected_key = "hgb"
        score_v = hgb_cv_mae if sel_metric == "mae" else hgb_cv_rmse
        selection_reason = f"사용자 지정 모델: HistGradientBoostingRegressor (검증 {sel_metric.upper()}={score_v:.4f} kg/㎡)"
    else:
        rf_primary = rf_cv_mae if sel_metric == "mae" else rf_cv_rmse
        hgb_primary = hgb_cv_mae if sel_metric == "mae" else hgb_cv_rmse
        rf_secondary = rf_cv_rmse if sel_metric == "mae" else rf_cv_mae
        hgb_secondary = hgb_cv_rmse if sel_metric == "mae" else hgb_cv_mae
        if (hgb_primary, hgb_secondary) < (rf_primary, rf_secondary):
            selected_key = "hgb"
            selection_reason = (
                f"검증 {sel_metric.upper()} 기준 자동 선택: HistGradientBoostingRegressor "
                f"({hgb_primary:.4f} < RF {rf_primary:.4f} kg/㎡)"
            )
        else:
            selected_key = "rf"
            selection_reason = (
                f"검증 {sel_metric.upper()} 기준 자동 선택: RandomForestRegressor "
                f"({rf_primary:.4f} <= HGB {hgb_primary:.4f} kg/㎡)"
            )

    selected_preds = hgb_preds if (selected_key == "hgb" and hgb_preds is not None) else rf_preds
    selected_name = hgb_name if selected_key == "hgb" else rf_name
    selected_mae = hgb_mae if (selected_key == "hgb" and hgb_mae is not None) else rf_mae
    selected_rmse = hgb_rmse if (selected_key == "hgb" and hgb_rmse is not None) else rf_rmse
    selected_bias = hgb_bias if (selected_key == "hgb" and hgb_bias is not None) else rf_bias
    selected_cv_mae = hgb_cv_mae if (selected_key == "hgb" and hgb_cv_mae is not None) else rf_cv_mae
    selected_cv_rmse = hgb_cv_rmse if (selected_key == "hgb" and hgb_cv_rmse is not None) else rf_cv_rmse
    selected_fn = hgb_predict_fn if (selected_key == "hgb" and hgb_predict_fn is not None) else rf_predict_fn

    # bias_factor 계산 (실측 / 생리보정 시뮬레이션 비율 또는 예측 보정계수)
    obs_pairs = [
        (float(r["y_actual"]), float(r["adj_kg_sim"]))
        for r in train_rows
        if r.get("y_actual") is not None and float(r.get("adj_kg_sim") or 0.0) > 0.05
    ]
    if obs_pairs:
        sum_obs = sum(a for a, _ in obs_pairs)
        sum_sim = sum(b for _, b in obs_pairs)
        bias_factor = round(clamp(sum_obs / max(sum_sim, 1e-6), 0.50, 1.80), 4)
    else:
        bias_factor = 1.0

    predictions: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows_ml):
        wk = int(r["week"])
        y_hat_round = selected_preds[idx]
        y_rf_round = rf_preds[idx]
        y_hgb_round = hgb_preds[idx] if hgb_preds is not None else None
        y_act = r["y_actual"]
        y_target_v = float(r.get("y_target", r["adj_kg_sim"]) or r["adj_kg_sim"])
        ref_val = float(y_act) if y_act is not None else y_hat_round
        swing_delta = round(ref_val - y_target_v, 4)
        swing_idx = round((ref_val - y_target_v) / max(y_target_v, 0.1), 4) if y_target_v > 0.05 else 0.0

        future_slice = selected_preds[idx + 1 : idx + 1 + short_horizon]
        y_pred_3_4w = round(sum(future_slice) / len(future_slice), 3) if future_slice else y_hat_round

        tk_row = extract_time_keys(raw_date=r.get("date"), week_no=wk)
        predictions.append({
            "zone_id": r.get("zone_id", "Zone_A"),
            "week": wk,
            "week_no": wk,
            "start": r["start"],
            "date": r["date"],
            "timestamp": r.get("timestamp") or f"{r['date']}T00:00:00",
            "year": r.get("year") or tk_row.get("year"),
            "month": r.get("month") or tk_row.get("month"),
            "iso_week": r.get("iso_week") or tk_row.get("iso_week"),
            "y_pred": y_hat_round,
            "pred": y_hat_round,
            "yield": y_hat_round,
            "y_pred_3_4w": y_pred_3_4w,
            "y_pred_rf": y_rf_round,
            "y_pred_hgb": y_hgb_round,
            "y_actual": round(float(y_act), 3) if y_act is not None else None,
            "y_target": round(y_target_v, 3),
            "orig_kg": round(float(r["orig_kg_sim"]), 3),
            "adj_kg": round(float(r["adj_kg_sim"]), 3),
            "w_avg": round(float(r.get("w_avg", DEFAULT_CONFIG["mass"])), 2),
            "t_mean": round(float(r.get("t_mean", 21.0)), 2),
            "co2_ppm": round(float(r.get("co2_ppm", 400.0)), 1),
            "dli_daily": round(float(r.get("dli_daily", 0.0)), 3),
            "cum_pn_8w": round(float(r.get("cum_pn_8w", 0.0)), 3),
            "cum_pn_daily": round(float(r.get("cum_pn_daily", 0.0)), 3),
            "tr_index": round(float(r.get("tr_index", 0.75)), 3),
            "lagged_dli_7w": round(float(r.get("lagged_dli_7w", 0.0)), 3),
            "lagged_temp_7w": round(float(r.get("lagged_temp_7w", 21.0)), 2),
            "ma_3week": round(float(r.get("ma_3week", 0.0)), 3),
            "yield_swing_delta": swing_delta,
            "swing_index": swing_idx,
            "k_total": round(float(r["k_total"]), 4),
            "dyn_lag": round(float(r["dyn_lag"]), 1),
        })

    # 단기 3~4주 예측(short_term_forecast): base_week 이후 1~4주 슬라이스 또는 부족 시 롤아웃 보완
    short_term_forecast = [
        dict(p) for p in predictions if resolved_base_week < int(p["week_no"]) <= resolved_base_week + short_horizon
    ]
    if len(short_term_forecast) < short_horizon and rows_ml:
        last_row = dict(rows_ml[-1])
        last_dt = parse_date(str(last_row.get("date") or "2027-01-01"))
        hist_ext = list(selected_preds[-3:]) if selected_preds else [0.0]
        existing_wks = {int(x["week_no"]) for x in short_term_forecast}
        for step_k in range(1, short_horizon + 1):
            target_wk = resolved_base_week + step_k
            if target_wk in existing_wks:
                continue
            ext_dt = last_dt + timedelta(days=7 * (target_wk - int(last_row["week"])))
            ext_feat = {f: float(last_row.get(f, 0.0) or 0.0) for f in features_used}
            if "ma_3week" in ext_feat:
                ext_feat["ma_3week"] = sum(hist_ext[-3:]) / len(hist_ext[-3:])
            y_ext = round(max(0.0, float(selected_fn([[ext_feat[f] for f in features_used]])[0])), 3)
            hist_ext.append(y_ext)
            y_targ_ext = round(float(last_row.get("y_target", last_row.get("adj_kg_sim", y_ext)) or y_ext), 3)
            iso_ext = ext_dt.isocalendar()
            short_term_forecast.append({
                "zone_id": last_row.get("zone_id", "Zone_A"),
                "week": target_wk,
                "week_no": target_wk,
                "start": ext_dt.isoformat(),
                "date": ext_dt.isoformat(),
                "timestamp": f"{ext_dt.isoformat()}T00:00:00",
                "year": ext_dt.year,
                "month": ext_dt.month,
                "iso_week": int(iso_ext[1]),
                "y_pred": y_ext,
                "pred": y_ext,
                "yield": y_ext,
                "y_pred_3_4w": y_ext,
                "y_actual": None,
                "y_target": y_targ_ext,
                "w_avg": round(float(last_row.get("w_avg", DEFAULT_CONFIG["mass"])), 2),
                "t_mean": round(float(last_row.get("t_mean", 21.0)), 2),
                "co2_ppm": round(float(last_row.get("co2_ppm", 400.0)), 1),
                "dli_daily": round(float(last_row.get("dli_daily", 0.0)), 3),
                "cum_pn_8w": round(float(last_row.get("cum_pn_8w", 0.0)), 3),
                "cum_pn_daily": round(float(last_row.get("cum_pn_daily", 0.0)), 3),
                "tr_index": round(float(last_row.get("tr_index", 0.75)), 3),
                "lagged_dli_7w": round(float(last_row.get("lagged_dli_7w", 0.0)), 3),
                "lagged_temp_7w": round(float(last_row.get("lagged_temp_7w", 21.0)), 2),
                "ma_3week": round(ext_feat.get("ma_3week", y_ext), 3),
                "yield_swing_delta": round(y_ext - y_targ_ext, 4),
                "swing_index": round((y_ext - y_targ_ext) / max(y_targ_ext, 0.1), 4) if y_targ_ext > 0.05 else 0.0,
            })

    season_summary = {
        "zone_id": str(rows_ml[0].get("zone_id", "Zone_A")) if rows_ml else "Zone_A",
        "crop_start": str(predictions[0]["date"]) if predictions else "",
        "harvest_end": str(predictions[-1]["date"]) if predictions else "",
        "total_weeks": len(predictions),
        "observed_weeks": obs_eval_cnt,
        "total_y_pred_kg_m2": round(sum(float(p["y_pred"]) for p in predictions), 3),
        "total_y_target_kg_m2": round(sum(float(p["y_target"]) for p in predictions), 3),
        "total_adj_sim_kg_m2": round(sum(float(p["adj_kg"]) for p in predictions), 3),
        "total_orig_sim_kg_m2": round(sum(float(p["orig_kg"]) for p in predictions), 3),
        "season_yield_swing_delta": round(sum(float(p["yield_swing_delta"]) for p in predictions), 3),
        "mean_swing_index": round(
            sum(float(p["swing_index"]) for p in predictions) / max(1, len(predictions)), 4
        ),
        "avg_w_avg_g": round(sum(float(p["w_avg"]) for p in predictions) / max(1, len(predictions)), 2),
        "avg_tr_index": round(sum(float(p["tr_index"]) for p in predictions) / max(1, len(predictions)), 3),
        "short_term_total_kg_m2": round(sum(float(p["y_pred"]) for p in short_term_forecast), 3),
    }

    model_comparison = {
        "rf": {
            "key": "rf",
            "name": rf_name,
            "status": "trained",
            "selected": selected_key == "rf",
            "cv_mae": rf_cv_mae,
            "cv_rmse": rf_cv_rmse,
            "mae": rf_mae,
            "rmse": rf_rmse,
            "bias": rf_bias,
            "eval_method": rf_eval_method,
            "note": rf_note,
        },
        "hgb": {
            "key": "hgb",
            "name": hgb_name,
            "status": hgb_status,
            "selected": selected_key == "hgb",
            "cv_mae": hgb_cv_mae,
            "cv_rmse": hgb_cv_rmse,
            "mae": hgb_mae,
            "rmse": hgb_rmse,
            "bias": hgb_bias,
            "eval_method": hgb_eval_method,
            "note": hgb_note,
        },
    }

    metrics = {
        "model_name": selected_name,
        "rep_model": selected_name,
        "model_key": selected_key,
        "requested_model": req_model,
        "selection_metric": sel_metric,
        "selection_reason": selection_reason,
        "base_week": resolved_base_week,
        "matched_obs_weeks": obs_eval_cnt,
        "train_samples": n_train,
        "mae": selected_mae,
        "rmse": selected_rmse,
        "bias": selected_bias,
        "bias_factor": bias_factor,
        "cv_mae": selected_cv_mae,
        "cv_rmse": selected_cv_rmse,
        "features_used": features_used,
        "holdout_window": holdout_cfg,
        "model_comparison": model_comparison,
        "season_summary": season_summary,
        "short_term_forecast": short_term_forecast,
    }
    return predictions, metrics


# ==============================================================================
# 8. 통합 실행 파이프라인 & CLI
# ==============================================================================
def resolve_default_output_path() -> str:
    """Vite 정적 서빙 구조(public/simulator.html) 감지 시 public/ml_pred.json 기본 반환"""
    if Path("public").is_dir() and Path("public/simulator.html").exists():
        return "public/ml_pred.json"
    if Path("public").is_dir():
        return "public/ml_pred.json"
    return "ml_pred.json"


def export_ml_predictions_json(payload: Dict[str, Any], output_json: Optional[str] = None) -> Path:
    """
    public/simulator.html의 parseMlPredictionsJson() / mlPredState 규격에 맞춰
    ML 예측 결과를 JSON 파일로 저장한다.
    """
    target_path = Path(output_json or resolve_default_output_path())
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target_path


def auto_discover_weather_csv(weather_dir: Optional[str] = DEFAULT_WEATHER_DIR) -> Optional[Path]:
    """누적 기상 폴더(기본: data/weather/)에서 기상 관측 CSV 자동 탐색"""
    if weather_dir:
        wdir = Path(weather_dir)
        if wdir.is_dir():
            csvs = sorted(
                [p for p in wdir.iterdir() if p.is_file() and not p.name.startswith("~$") and p.suffix.lower() == ".csv"],
                key=lambda p: p.name.lower(),
            )
            if csvs:
                return csvs[0]
    return None


def auto_discover_input(plan_dir: Optional[str] = DEFAULT_PLAN_DIR) -> Tuple[Optional[str], Optional[Path]]:
    search_dirs: List[Path] = []
    if plan_dir and Path(plan_dir).is_dir():
        search_dirs.append(Path(plan_dir))
    search_dirs.extend([Path("."), Path("public")])

    for base in search_dirs:
        if not base.is_dir():
            continue
        for cand in (
            "LMH-Tomato-Calibrated-Preset.json",
            "LMH-Tomato-Physiology-Plan-v3.json",
            "plan.json",
        ):
            p = base / cand
            if p.exists():
                return "plan", p
        if plan_dir and base == Path(plan_dir):
            jsons = sorted(
                [p for p in base.iterdir() if p.is_file() and not p.name.startswith("~$") and p.suffix.lower() == ".json"],
                key=lambda p: p.name.lower(),
            )
            if jsons:
                return "plan", jsons[0]

    for base in search_dirs:
        if not base.is_dir():
            continue
        mp_csvs = sorted(glob.glob(str(base / "토마토_마스터플랜_v3_*.csv")))
        if mp_csvs:
            return "masterplan_csv", Path(mp_csvs[0])
        if plan_dir and base == Path(plan_dir):
            csvs = sorted(
                [p for p in base.iterdir() if p.is_file() and not p.name.startswith("~$") and p.suffix.lower() == ".csv"],
                key=lambda p: p.name.lower(),
            )
            if csvs:
                return "masterplan_csv", csvs[0]

    if Path("smartfarm_yield_swing.db").exists() or Path("raw_yield_source.csv").exists():
        return "legacy", None

    for base in search_dirs:
        p = base / "토마토_실측데이터_입력양식.csv"
        if p.exists():
            return "calib_csv", p

    return None, None


# ==============================================================================
# 7.5 누적 데이터 스냅샷 · 지문(Fingerprint) · 체크포인트 · 조건부 자동학습
# ==============================================================================
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_data_snapshot(
    calib_dir: Optional[str] = DEFAULT_CALIB_DIR,
    no_calib_dir: bool = False,
    calib_dir_recursive: bool = False,
    calib_csv_path: Optional[str] = None,
    weather_csv_path: Optional[str] = None,
    plan_path: Optional[str] = None,
    masterplan_csv_path: Optional[str] = None,
    weather_dir: Optional[str] = DEFAULT_WEATHER_DIR,
    plan_dir: Optional[str] = DEFAULT_PLAN_DIR,
    db_path: str = "smartfarm_yield_swing.db",
    csv_path: str = "raw_yield_source.csv",
    min_weeks: int = 4,
    zone_id: Optional[str] = None,
    base_week: Optional[int] = None,
    model_choice: str = DEFAULT_MODEL_CHOICE,
    select_metric: str = DEFAULT_SELECT_METRIC,
    dir_scan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    실측 폴더/파일, 기상 CSV, 계획 파일 및 학습 설정 기준으로
    현재 누적 데이터 상태와 내용 기반 지문(SHA-256)을 계산한다.
    """
    calib_files_meta: List[Dict[str, Any]] = []
    scan_res = dir_scan

    if not no_calib_dir and calib_dir:
        cdir = Path(calib_dir)
        if scan_res is None:
            scan_res = load_calib_dir_records(cdir, recursive=calib_dir_recursive, default_zone=zone_id or "Zone_A")
        if cdir.is_dir():
            pattern_iter = cdir.rglob("*") if calib_dir_recursive else cdir.iterdir()
            data_files = sorted(
                [
                    p for p in pattern_iter
                    if p.is_file() and not p.name.startswith("~$") and p.suffix.lower() in SUPPORTED_CALIB_EXTS
                ],
                key=lambda p: p.relative_to(cdir).as_posix().lower(),
            )
            for p in data_files:
                st = p.stat()
                calib_files_meta.append({
                    "name": p.relative_to(cdir).as_posix(),
                    "size": int(st.st_size),
                    "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "sha256": _sha256_file(p),
                })

    if scan_res is None:
        scan_res = {
            "exists": False,
            "calib_dir": calib_dir or "",
            "files_found": [],
            "files_used": [],
            "csv_count": 0,
            "excel_count": 0,
            "records": [],
            "raw_rows": 0,
            "merged_rows": 0,
            "duplicates_merged": 0,
            "valid_obs_count": 0,
            "zones": [],
        }

    valid_obs_rows = int(scan_res.get("valid_obs_count") or 0)
    merged_rows = int(scan_res.get("merged_rows") or 0)
    raw_rows = int(scan_res.get("raw_rows") or 0)
    files_used = list(scan_res.get("files_used") or [])
    zones = list(scan_res.get("zones") or [])

    if calib_csv_path and Path(calib_csv_path).is_file():
        cp = Path(calib_csv_path)
        st = cp.stat()
        calib_files_meta.append({
            "name": f"explicit:{cp.name}",
            "size": int(st.st_size),
            "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "sha256": _sha256_file(cp),
        })
        if cp.name not in files_used:
            files_used.append(cp.name)
        try:
            c_recs, c_st = parse_flexible_calib_file(cp, source_label=cp.name, default_zone=zone_id or "Zone_A")
            combined = list(scan_res.get("records") or []) + c_recs
            merged_c, _ = merge_and_deduplicate_calib_records(combined)
            raw_rows += int(c_st.get("raw_rows") or 0)
            merged_rows = len(merged_c)
            valid_obs_rows = sum(1 for r in merged_c if r.get("y_actual") is not None)
            zones = sorted({str(r["zone_id"]) for r in merged_c if r.get("zone_id")})
        except Exception:
            pass

    resolved_weather: Optional[Path] = Path(weather_csv_path) if (weather_csv_path and Path(weather_csv_path).is_file()) else None
    if resolved_weather is None:
        resolved_weather = auto_discover_weather_csv(weather_dir)

    weather_hash = _sha256_file(resolved_weather) if (resolved_weather and resolved_weather.is_file()) else None
    weather_name = resolved_weather.name if (resolved_weather and resolved_weather.is_file()) else None

    resolved_plan: Optional[Path] = None
    if plan_path and Path(plan_path).is_file():
        resolved_plan = Path(plan_path)
    elif masterplan_csv_path and Path(masterplan_csv_path).is_file():
        resolved_plan = Path(masterplan_csv_path)
    else:
        _, found_plan = auto_discover_input(plan_dir=plan_dir)
        if found_plan and found_plan.is_file():
            resolved_plan = found_plan

    plan_hash = _sha256_file(resolved_plan) if (resolved_plan and resolved_plan.is_file()) else None
    plan_name = resolved_plan.name if (resolved_plan and resolved_plan.is_file()) else None

    legacy_hash = None
    if not calib_files_meta:
        if Path(db_path).is_file():
            legacy_hash = f"db:{_sha256_file(Path(db_path))}"
        elif Path(csv_path).is_file():
            legacy_hash = f"csv:{_sha256_file(Path(csv_path))}"

    data_fp_payload = {
        "calib_files": [{"name": x["name"], "size": x["size"], "sha256": x["sha256"]} for x in calib_files_meta],
        "weather_hash": weather_hash,
        "plan_hash": plan_hash,
        "legacy_hash": legacy_hash,
    }
    data_fingerprint = hashlib.sha256(
        json.dumps(data_fp_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    norm_model = str(model_choice or DEFAULT_MODEL_CHOICE).strip().lower()
    norm_metric = str(select_metric or DEFAULT_SELECT_METRIC).strip().lower()

    full_fp_payload = {
        **data_fp_payload,
        "min_weeks": int(min_weeks),
        "zone_id": str(zone_id or "").strip(),
        "base_week": int(base_week) if base_week else 0,
        "model_choice": norm_model,
        "select_metric": norm_metric,
    }
    fingerprint = hashlib.sha256(
        json.dumps(full_fp_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return {
        "calib_dir": str(calib_dir or ""),
        "files": calib_files_meta,
        "files_used": files_used,
        "file_count": len(calib_files_meta),
        "raw_rows": raw_rows,
        "merged_rows": merged_rows,
        "duplicates_merged": int(scan_res.get("duplicates_merged") or 0),
        "valid_obs_rows": valid_obs_rows,
        "zones": zones,
        "weather_file": weather_name,
        "weather_hash": weather_hash,
        "plan_file": plan_name,
        "plan_hash": plan_hash,
        "data_fingerprint": data_fingerprint,
        "fingerprint": fingerprint,
        "min_weeks": int(min_weeks),
        "zone_id": str(zone_id or "").strip() or None,
        "base_week": int(base_week) if base_week else None,
        "model_choice": norm_model,
        "select_metric": norm_metric,
    }


def load_train_state(
    state_path: Path,
    fallback_state_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], str]:
    """저장된 학습 체크포인트(.ml_train_state.json)를 기본 경로 -> 폴백 경로 순으로 로드"""
    candidates: List[Tuple[Path, str]] = [(state_path, "primary")]
    if fallback_state_path is not None and fallback_state_path != state_path:
        candidates.append((fallback_state_path, "fallback"))

    for path, label in candidates:
        if path.exists() and path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    raw.setdefault("schema_version", 1)
                    raw.setdefault("history", [])
                    return raw, label
            except Exception:
                continue

    return {"schema_version": 1, "history": []}, "empty"


def reconstruct_state_from_payload(
    payload: Optional[Dict[str, Any]],
    snapshot: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Streamlit Cloud 재시작/절전 해제로 체크포인트 파일이 사라졌을 때,
    기존 ml_pred.json 메타와 현재 데이터 스냅샷을 대조하여 체크포인트를 복원한다.
    """
    if not isinstance(payload, dict) or not (payload.get("predictions") or payload.get("season_forecast")):
        return None

    snap_meta = payload.get("data_snapshot")
    gen_at = str(payload.get("generated_at") or "-")
    top_metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    mae_v = payload.get("mae", top_metrics.get("mae"))
    rmse_v = payload.get("rmse", top_metrics.get("rmse"))
    train_samples = int(
        payload.get("train_samples")
        or top_metrics.get("train_samples")
        or payload.get("matched_obs_weeks")
        or top_metrics.get("matched_obs_weeks")
        or 0
    )

    if isinstance(snap_meta, dict) and snap_meta.get("fingerprint"):
        return {
            "schema_version": 1,
            "last_trained_at": gen_at,
            "last_mode": "복구(ml_pred.json)",
            "last_trigger_reason": "저장된 ml_pred.json 스냅샷에서 체크포인트 복원",
            "last_fingerprint": str(snap_meta.get("fingerprint") or ""),
            "last_data_fingerprint": str(snap_meta.get("data_fingerprint") or ""),
            "last_valid_obs_rows": int(snap_meta.get("valid_obs_rows") or train_samples),
            "last_merged_rows": int(snap_meta.get("merged_rows") or train_samples),
            "last_train_samples": train_samples,
            "last_file_count": int(snap_meta.get("file_count") or len(payload.get("calib_files_used") or [])),
            "last_files": list(snap_meta.get("files_used") or payload.get("calib_files_used") or []),
            "last_weather_hash": snap_meta.get("weather_hash"),
            "last_plan_hash": snap_meta.get("plan_hash"),
            "last_mae": mae_v,
            "last_rmse": rmse_v,
            "recovered_from": "ml_pred.json",
            "history": [],
        }

    # 레거시 ml_pred.json(data_snapshot 필드 없음) 호환 복원
    payload_files = sorted(str(f) for f in (payload.get("calib_files_used") or []))
    snap_files = sorted(str(f) for f in (snapshot.get("files_used") or []))
    obs_ref = int(payload.get("matched_obs_weeks") or train_samples)
    cur_obs = int(snapshot.get("valid_obs_rows") or 0)
    same_legacy_set = bool(payload_files) and (payload_files == snap_files) and (cur_obs <= obs_ref)

    return {
        "schema_version": 1,
        "last_trained_at": gen_at,
        "last_mode": "복구(기존 ml_pred.json)",
        "last_trigger_reason": "기존 ml_pred.json 메타 정보로 체크포인트 재계산",
        "last_fingerprint": str(snapshot.get("fingerprint") or "") if same_legacy_set else "",
        "last_data_fingerprint": str(snapshot.get("data_fingerprint") or "") if same_legacy_set else "",
        "last_valid_obs_rows": cur_obs if same_legacy_set else obs_ref,
        "last_merged_rows": int(snapshot.get("merged_rows") or obs_ref),
        "last_train_samples": train_samples,
        "last_file_count": len(payload_files),
        "last_files": payload_files,
        "last_mae": mae_v,
        "last_rmse": rmse_v,
        "recovered_from": "legacy_ml_pred.json",
        "history": [],
    }


def evaluate_auto_train_trigger(
    snapshot: Dict[str, Any],
    state: Optional[Dict[str, Any]],
    min_weeks: int = 4,
    min_new_obs: int = 1,
    auto_enabled: bool = True,
) -> Dict[str, Any]:
    """누적 실측 샘플 수 변화와 지문 비교를 통해 조건부 자동학습 트리거 여부를 판정한다."""
    cur_obs = int(snapshot.get("valid_obs_rows") or 0)
    cur_fp = str(snapshot.get("fingerprint") or "")
    min_w = max(1, int(min_weeks))
    min_new = max(1, int(min_new_obs))

    st = state if isinstance(state, dict) else {}
    has_prior = bool(st.get("last_fingerprint") or st.get("last_trained_at"))
    last_obs = int(st.get("last_valid_obs_rows") or 0) if has_prior else 0
    last_fp = str(st.get("last_fingerprint") or "")
    delta_obs = cur_obs - last_obs

    base_res = {
        "auto_enabled": bool(auto_enabled),
        "should_train": False,
        "status_code": "idle",
        "reason": "",
        "current_valid_obs": cur_obs,
        "last_valid_obs": last_obs,
        "delta_obs": delta_obs,
        "min_weeks": min_w,
        "min_new_obs": min_new,
        "file_count": int(snapshot.get("file_count") or 0),
        "fingerprint": cur_fp,
        "has_prior_state": has_prior,
    }

    if not auto_enabled:
        return {
            **base_res,
            "status_code": "disabled",
            "reason": "자동학습 비활성 상태 (수동 실행 버튼만 사용)",
        }

    if cur_obs <= 0:
        return {
            **base_res,
            "status_code": "no_data",
            "reason": "유효 실측 수확량(y_actual) 데이터 없음 — 대기",
        }

    if cur_obs < min_w:
        return {
            **base_res,
            "status_code": "insufficient_min_weeks",
            "reason": f"최소 학습 샘플 수 미달 ({cur_obs}/{min_w}건) — 추가 누적 대기",
        }

    if has_prior and last_fp and cur_fp == last_fp:
        return {
            **base_res,
            "status_code": "no_change",
            "reason": f"데이터·설정 변동 없음 — 중복 학습 방지 ({cur_obs}건 유지)",
        }

    if delta_obs >= min_new:
        reason = (
            f"신규 실측 +{delta_obs}건 누적 감지 (기준: {min_new}건 이상 · 총 {cur_obs}건)"
            if has_prior
            else f"초기 누적 데이터 학습 조건 충족 (+{delta_obs}건 · 최소 {min_w}건 이상)"
        )
        return {
            **base_res,
            "should_train": True,
            "status_code": "triggered",
            "reason": reason,
        }

    if delta_obs < 0:
        return {
            **base_res,
            "status_code": "obs_decreased",
            "reason": f"실측 샘플 감소 ({delta_obs}건, {last_obs}→{cur_obs}건) — 자동 재학습 보류 (수동 실행 권장)",
        }

    return {
        **base_res,
        "status_code": "below_new_obs_threshold",
        "reason": f"신규 실측 증가분 기준 미달 (+{delta_obs}건 / 기준 {min_new}건 이상 · 수동 재학습 가능)",
    }


def save_train_state(
    state: Dict[str, Any],
    state_path: Path,
    fallback_state_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """체크포인트(.ml_train_state.json)를 기본 경로 및 폴백 경로에 안전하게 저장"""
    text = json.dumps(state, ensure_ascii=False, indent=2)
    saved_primary = False
    saved_loc = ""

    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(text, encoding="utf-8")
        saved_primary = True
        saved_loc = str(state_path)
    except Exception:
        saved_primary = False

    if fallback_state_path is not None and fallback_state_path != state_path:
        try:
            fallback_state_path.parent.mkdir(parents=True, exist_ok=True)
            fallback_state_path.write_text(text, encoding="utf-8")
            if not saved_loc:
                saved_loc = str(fallback_state_path)
        except Exception:
            pass

    return saved_primary, saved_loc


def record_train_run_in_state(
    state: Optional[Dict[str, Any]],
    snapshot: Dict[str, Any],
    payload: Optional[Dict[str, Any]],
    mode_label: str,
    trigger_reason: str,
    delta_obs: int,
    status: str = "성공",
    error_msg: str = "",
    max_history: int = 30,
) -> Dict[str, Any]:
    """학습 실행 결과(성공/실패)와 체크포인트 지문을 상태 객체에 기록"""
    cur_state = dict(state) if isinstance(state, dict) else {"schema_version": 1, "history": []}
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history = list(cur_state.get("history") or [])

    train_samples = 0
    mae_v = None
    rmse_v = None
    model_v = None
    model_key_v = None
    if isinstance(payload, dict):
        top_m = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
        train_samples = int(payload.get("train_samples") or top_m.get("train_samples") or payload.get("matched_obs_weeks") or 0)
        mae_v = payload.get("mae", top_m.get("mae"))
        rmse_v = payload.get("rmse", top_m.get("rmse"))
        model_v = payload.get("rep_model") or payload.get("model") or top_m.get("rep_model")
        model_key_v = payload.get("model_key") or top_m.get("model_key")

    entry = {
        "timestamp": now_str,
        "mode": mode_label,
        "status": status,
        "trigger_reason": trigger_reason,
        "model": str(model_v or "-"),
        "model_key": str(model_key_v or "-"),
        "file_count": int(snapshot.get("file_count") or 0),
        "valid_obs_rows": int(snapshot.get("valid_obs_rows") or 0),
        "train_samples": train_samples,
        "delta_obs": int(delta_obs),
        "mae": round(float(mae_v), 4) if isinstance(mae_v, (int, float)) else None,
        "rmse": round(float(rmse_v), 4) if isinstance(rmse_v, (int, float)) else None,
        "error": error_msg[:240] if error_msg else "",
    }
    history.insert(0, entry)
    cur_state["schema_version"] = 1
    cur_state["history"] = history[:max_history]

    if status == "성공":
        cur_state.update({
            "last_trained_at": now_str,
            "last_mode": mode_label,
            "last_trigger_reason": trigger_reason,
            "last_model": str(model_v or "-"),
            "last_model_key": str(model_key_v or "-"),
            "last_fingerprint": str(snapshot.get("fingerprint") or ""),
            "last_data_fingerprint": str(snapshot.get("data_fingerprint") or ""),
            "last_valid_obs_rows": int(snapshot.get("valid_obs_rows") or 0),
            "last_merged_rows": int(snapshot.get("merged_rows") or 0),
            "last_train_samples": train_samples,
            "last_file_count": int(snapshot.get("file_count") or 0),
            "last_files": list(snapshot.get("files_used") or []),
            "last_weather_hash": snapshot.get("weather_hash"),
            "last_plan_hash": snapshot.get("plan_hash"),
            "last_mae": mae_v,
            "last_rmse": rmse_v,
            "recovered_from": None,
        })
    return cur_state


def _select_target_zone_from_records(records: List[Dict[str, Any]], requested_zone: Optional[str]) -> str:
    zones = sorted({normalize_zone_id(r.get("zone_id"), "Zone_A") for r in records})
    if not zones:
        return normalize_zone_id(requested_zone, "Zone_A")
    if requested_zone:
        req_norm = normalize_zone_id(requested_zone, "Zone_A").lower()
        for z in zones:
            if z.lower() == req_norm:
                return z
        return normalize_zone_id(requested_zone, "Zone_A")
    if len(zones) == 1:
        return zones[0]

    def zone_rank(z: str) -> Tuple[str, int, int, str]:
        zr = [r for r in records if normalize_zone_id(r.get("zone_id"), "Zone_A").lower() == z.lower()]
        max_dt = max((str(r.get("date") or "") for r in zr), default="")
        obs_cnt = sum(1 for r in zr if r.get("y_actual") is not None)
        return (max_dt, obs_cnt, len(zr), z)

    return max(zones, key=zone_rank)


def run_pipeline(
    plan_path: Optional[str] = None,
    masterplan_csv_path: Optional[str] = None,
    calib_csv_path: Optional[str] = None,
    calib_dir: Optional[str] = DEFAULT_CALIB_DIR,
    no_calib_dir: bool = False,
    calib_dir_recursive: bool = False,
    weather_csv_path: Optional[str] = None,
    weather_db_path: Optional[str] = None,
    weather_dir: Optional[str] = DEFAULT_WEATHER_DIR,
    plan_dir: Optional[str] = DEFAULT_PLAN_DIR,
    station: Optional[str] = None,
    db_path: str = "smartfarm_yield_swing.db",
    csv_path: str = "raw_yield_source.csv",
    zone_id: Optional[str] = None,
    base_week: Optional[int] = None,
    min_weeks: int = 4,
    output_json: Optional[str] = None,
    season_start_date: str = "2027-01-01",
    harvest_end_date: str = "2027-12-31",
    auto_train: bool = False,
    min_new_obs: int = 1,
    state_file: Optional[str] = None,
    model_choice: str = DEFAULT_MODEL_CHOICE,
    select_metric: str = DEFAULT_SELECT_METRIC,
    standards_csv_path: Optional[str] = None,
    registry_path: Optional[str] = None,
    steering_plan_path: Optional[str] = None,
) -> Dict[str, Any]:
    plan_data: Optional[Dict[str, Any]] = None
    extra_train_rows: List[Dict[str, Any]] = []
    registry = load_yield_model_registry(registry_path=registry_path)
    resolved_standards_path = auto_discover_standards_csv(standards_csv_path)
    standards_ds = load_cold_start_standards(resolved_standards_path) if resolved_standards_path else None
    resolved_steering_path = auto_discover_steering_plan_json(steering_plan_path)
    steering_ctx = load_steering_plan_context(resolved_steering_path) if resolved_steering_path else None

    # 1) 다중 실측 CSV/Excel 폴더 스캔 (--no-calib-dir 미지정 시)
    dir_scan: Dict[str, Any] = {
        "exists": False,
        "calib_dir": calib_dir or "",
        "files_found": [],
        "files_used": [],
        "csv_count": 0,
        "excel_count": 0,
        "records": [],
        "raw_rows": 0,
        "merged_rows": 0,
        "duplicates_merged": 0,
        "valid_obs_count": 0,
        "zones": [],
    }
    if not no_calib_dir and calib_dir:
        dir_scan = load_calib_dir_records(
            Path(calib_dir),
            recursive=calib_dir_recursive,
            default_zone=zone_id or "Zone_A",
        )
        if dir_scan["files_used"]:
            print(
                f"[실측 폴더 스캔] '{dir_scan['calib_dir']}' | 사용 파일 {len(dir_scan['files_used'])}개 "
                f"(CSV {dir_scan['csv_count']}개, Excel {dir_scan['excel_count']}개: {', '.join(dir_scan['files_used'])}) | "
                f"원본 {dir_scan['raw_rows']}행 -> 병합 {dir_scan['merged_rows']}행 "
                f"(중복 정리 {dir_scan['duplicates_merged']}건, 유효 실측 {dir_scan['valid_obs_count']}건, 구역: {', '.join(dir_scan['zones'])})"
            )
        elif dir_scan["exists"] and not dir_scan["files_found"]:
            print(f"[안내] 지정된 실측 폴더 '{dir_scan['calib_dir']}'가 비어 있어 기존 입력/폴백 경로를 확인합니다.")

    # 2) 명시 입력이 없고 다중 폴더에도 데이터가 없으면 기존/누적 폴더 자동 탐색 수행
    has_dir_records = bool(dir_scan["records"])
    if not any([plan_path, masterplan_csv_path, calib_csv_path]) and not has_dir_records and not (
        Path(db_path).exists() or Path(csv_path).exists()
    ):
        kind, found = auto_discover_input(plan_dir=plan_dir)
        if kind == "plan" and found:
            plan_path = str(found)
        elif kind == "masterplan_csv" and found:
            masterplan_csv_path = str(found)
        elif kind == "calib_csv" and found:
            calib_csv_path = str(found)

    # plan / masterplan 이 있는 경우 자동 탐색 보조 로드 (폴더 파일과 병합)
    if not any([plan_path, masterplan_csv_path]) and has_dir_records:
        kind, found = auto_discover_input(plan_dir=plan_dir)
        if kind == "plan" and found:
            plan_path = str(found)
        elif kind == "masterplan_csv" and found:
            masterplan_csv_path = str(found)

    if not weather_csv_path:
        discovered_weather = auto_discover_weather_csv(weather_dir)
        if discovered_weather is not None:
            weather_csv_path = str(discovered_weather)

    # 스냅샷 계산 및 --auto 조건부 자동학습 트리거 평가
    snapshot = inspect_data_snapshot(
        calib_dir=calib_dir,
        no_calib_dir=no_calib_dir,
        calib_dir_recursive=calib_dir_recursive,
        calib_csv_path=calib_csv_path,
        weather_csv_path=weather_csv_path,
        plan_path=plan_path,
        masterplan_csv_path=masterplan_csv_path,
        weather_dir=weather_dir,
        plan_dir=plan_dir,
        db_path=db_path,
        csv_path=csv_path,
        min_weeks=min_weeks,
        zone_id=zone_id,
        base_week=base_week,
        model_choice=model_choice,
        select_metric=select_metric,
        dir_scan=dir_scan,
    )
    resolved_state_path = Path(state_file or DEFAULT_TRAIN_STATE_FILE)
    resolved_out_path = Path(output_json or resolve_default_output_path())
    prior_state: Optional[Dict[str, Any]] = None
    auto_eval: Optional[Dict[str, Any]] = None

    if auto_train or state_file:
        prior_state, state_src = load_train_state(resolved_state_path)
        if state_src == "empty" and resolved_out_path.exists():
            try:
                existing_payload = json.loads(resolved_out_path.read_text(encoding="utf-8"))
                recovered = reconstruct_state_from_payload(existing_payload, snapshot)
                if recovered is not None:
                    prior_state = recovered
            except Exception:
                pass
        auto_eval = evaluate_auto_train_trigger(
            snapshot=snapshot,
            state=prior_state,
            min_weeks=min_weeks,
            min_new_obs=min_new_obs,
            auto_enabled=True,
        )
        if auto_train and not auto_eval["should_train"]:
            print(f"[자동학습 대기] {auto_eval['reason']}")
            return {
                "skipped": True,
                "auto_eval": auto_eval,
                "data_snapshot": snapshot,
                "output_json": str(resolved_out_path),
            }

    if plan_path:
        plan_data = load_html_plan_json(
            Path(plan_path),
            weather_db_path=Path(weather_db_path) if weather_db_path else None,
        )
    elif masterplan_csv_path:
        plan_data = load_masterplan_csv(Path(masterplan_csv_path))

    weather_ds: Optional[Dict[str, Any]] = None
    if weather_csv_path:
        stations = load_weather_csv(Path(weather_csv_path))
        weather_ds = stations.get(station) if (station and station in stations) else next(iter(stations.values()))

    weather_match_stats: Dict[str, Any] = {
        "exact_date_matches": 0,
        "iso_week_matches": 0,
        "mmdd_fallback_matches": 0,
        "monthly_fallback_matches": 0,
    }
    calib_match_stats: Dict[str, Any] = {
        "plan_matched_rows": 0,
        "plan_date_matched": 0,
        "plan_week_fallback": 0,
        "unmatched_to_extra": 0,
    }
    plan_meta: Dict[str, Any] = {
        "source": "tabular_or_legacy",
        "zone_label": None,
        "crop_start": season_start_date,
        "harvest_end": harvest_end_date,
        "plan_weeks": 0,
    }

    # 3) 파이프라인 분기 (공통 연결 키 기반 기상 · 계획 · 실적 통합)
    if plan_data is not None:
        config = plan_data["config"]
        week_rows = plan_data["week_rows"]
        env_months = plan_data["env_months"]
        calib_rows = plan_data["calib_rows"]
        resolved_zone = normalize_zone_id(zone_id, plan_data["zone_label"]) if zone_id else plan_data["zone_label"]
        source_kind = plan_data["source"]
        plan_meta = {
            "source": plan_data["source"],
            "zone_label": plan_data["zone_label"],
            "crop_start": str(config["start"]),
            "harvest_end": str(config["harvestEnd"]),
            "plan_weeks": len(week_rows),
        }

        if weather_ds is not None:
            week_rows = apply_weather_dataset_to_plan(weather_ds, config, week_rows, match_stats=weather_match_stats)
            if not zone_id:
                resolved_zone = weather_ds["name"]
            source_kind += "+weather_csv"

        if has_dir_records:
            single_dir_zone = len(dir_scan["zones"]) <= 1 and not zone_id
            target_dir_recs = [
                r for r in dir_scan["records"]
                if (
                    single_dir_zone
                    or is_default_zone_label(r.get("zone_id"))
                    or zones_match(r.get("zone_id"), resolved_zone, allow_default_fallback=False)
                    or zones_match(r.get("zone_id"), plan_data["zone_label"], allow_default_fallback=False)
                )
            ]
            other_dir_recs = [r for r in dir_scan["records"] if r not in target_dir_recs]
            calib_rows, unmatched_target = apply_calib_records_to_periods(
                target_dir_recs, config, calib_rows, match_stats=calib_match_stats
            )
            extra_raw = other_dir_recs + unmatched_target
            if extra_raw:
                extra_train_rows = build_tabular_ml_rows(
                    extra_raw,
                    default_start_date=str(config["start"]),
                    weather_ds=weather_ds,
                    match_stats=weather_match_stats if weather_ds is not None and not weather_match_stats else None,
                    standards_ds=standards_ds,
                    steering_ctx=steering_ctx,
                )
            source_kind += f"+calib_dir({len(dir_scan['files_used'])}files)"

        if calib_csv_path:
            c_path = Path(calib_csv_path)
            if c_path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
                c_recs, _ = parse_flexible_calib_file(c_path, source_label=c_path.name, default_zone=resolved_zone)
                calib_rows, c_unmatched = apply_calib_records_to_periods(
                    c_recs, config, calib_rows, match_stats=calib_match_stats
                )
                if c_unmatched:
                    extra_train_rows.extend(
                        build_tabular_ml_rows(
                            c_unmatched,
                            default_start_date=str(config["start"]),
                            weather_ds=weather_ds,
                            standards_ds=standards_ds,
                            steering_ctx=steering_ctx,
                        )
                    )
            else:
                calib_rows = parse_calib_csv_into_rows(c_path, config, calib_rows)
            source_kind += "+calib_file"

        sim = simulate_masterplan(config, week_rows, env_months, calib_rows)
        rows_ml = build_ml_rows_from_simulation(
            sim, calib_rows, zone_id=resolved_zone, standards_ds=standards_ds, steering_ctx=steering_ctx
        )

    elif has_dir_records or calib_csv_path:
        combined_recs: List[Dict[str, Any]] = list(dir_scan["records"])
        used_files_cnt = len(dir_scan["files_used"])
        if calib_csv_path:
            explicit_recs, _ = parse_flexible_calib_file(
                Path(calib_csv_path),
                source_label=Path(calib_csv_path).name,
                default_zone=zone_id or "Zone_A",
            )
            combined_recs.extend(explicit_recs)
            combined_recs, _ = merge_and_deduplicate_calib_records(combined_recs)
            used_files_cnt += 1

        if not combined_recs:
            raise ValueError(
                f"'{calib_dir}' 폴더와 지정 파일에서 유효한 실측 수확량 데이터를 찾지 못했습니다."
            )

        resolved_zone = _select_target_zone_from_records(combined_recs, zone_id)
        target_recs = [r for r in combined_recs if zones_match(r.get("zone_id"), resolved_zone, allow_default_fallback=False)]
        other_recs = [r for r in combined_recs if not zones_match(r.get("zone_id"), resolved_zone, allow_default_fallback=False)]

        # 풍부한 환경 피처가 있거나 1~5주차부터 즉시 수확 실측이 시작되는 표 형식 데이터 여부 판별
        obs_wks = [int(r["week_no"]) for r in target_recs if r.get("y_actual") is not None and r.get("week_no") is not None]
        is_tabular_style = any(r.get("_has_rich_features") for r in target_recs) or (bool(obs_wks) and min(obs_wks) <= 5)

        if is_tabular_style:
            rows_ml = build_tabular_ml_rows(
                target_recs,
                default_start_date=season_start_date,
                weather_ds=weather_ds,
                match_stats=weather_match_stats if weather_ds is not None else None,
                standards_ds=standards_ds,
                steering_ctx=steering_ctx,
            )
            if other_recs:
                extra_train_rows = build_tabular_ml_rows(
                    other_recs,
                    default_start_date=season_start_date,
                    weather_ds=weather_ds,
                    standards_ds=standards_ds,
                    steering_ctx=steering_ctx,
                )
            if weather_ds is not None:
                weather_match_stats.setdefault("station", weather_ds.get("name", "-"))
                weather_match_stats.setdefault("source_type", weather_ds.get("sourceType", "기상 CSV"))
                weather_match_stats.setdefault("date_range", weather_ds.get("dateRange", []))
                weather_match_stats.setdefault("daily_days", weather_ds.get("dailyDays", 0))
            plan_meta = {
                "source": "tabular_calib",
                "zone_label": resolved_zone,
                "crop_start": str(rows_ml[0]["date"]) if rows_ml else season_start_date,
                "harvest_end": str(rows_ml[-1]["date"]) if rows_ml else harvest_end_date,
                "plan_weeks": len(rows_ml),
            }
            calib_match_stats["plan_matched_rows"] = len(target_recs)
            calib_match_stats["plan_date_matched"] = sum(1 for r in target_recs if r.get("date"))
            calib_match_stats["unmatched_to_extra"] = len(other_recs)
            source_kind = f"calib_dir_tabular({used_files_cnt}files)" if has_dir_records else "calib_csv_tabular"
            if weather_ds is not None:
                source_kind += "+weather_csv"
        else:
            # HTML [CSV 양식 받기] 형식: 날짜가 기본 작기와 다르면 관측 기간에 맞춰 시뮬레이션 작기 자동 정렬
            dated = sorted(r["date"] for r in target_recs if r.get("date"))
            sim_start = season_start_date
            sim_end = harvest_end_date
            if dated and season_start_date == "2027-01-01" and harvest_end_date == "2027-12-31":
                min_dt = parse_date(dated[0])
                max_dt = parse_date(dated[-1])
                if min_dt < parse_date("2027-01-01") or max_dt > parse_date("2027-12-31"):
                    sim_start = min_dt.isoformat()
                    span_end = max(max_dt, min_dt + timedelta(days=364))
                    if (span_end - min_dt).days > 730:
                        span_end = min_dt + timedelta(days=730)
                    sim_end = span_end.isoformat()

            config = {**DEFAULT_CONFIG, "start": sim_start, "harvestEnd": sim_end}
            periods = plan_periods(config["start"], config["harvestEnd"])
            env_months = [dict(x) for x in STANDARD_ENV_MONTHS]
            week_rows = [
                {
                    "mj": DEFAULT_MONTHLY_MJ[p["at"].month - 1],
                    "lag": int(config["cropLag"]),
                    "eff": float(config["eff"]),
                }
                for p in periods
            ]
            if weather_ds is not None:
                week_rows = apply_weather_dataset_to_plan(weather_ds, config, week_rows, match_stats=weather_match_stats)
                if not zone_id and resolved_zone == "Zone_A":
                    resolved_zone = weather_ds["name"]

            calib_rows, unmatched_target = apply_calib_records_to_periods(
                target_recs, config, None, match_stats=calib_match_stats
            )
            extra_raw = other_recs + unmatched_target
            if extra_raw:
                extra_train_rows = build_tabular_ml_rows(
                    extra_raw,
                    default_start_date=sim_start,
                    weather_ds=weather_ds,
                    standards_ds=standards_ds,
                    steering_ctx=steering_ctx,
                )

            plan_meta = {
                "source": "auto_sim_periods",
                "zone_label": resolved_zone,
                "crop_start": str(config["start"]),
                "harvest_end": str(config["harvestEnd"]),
                "plan_weeks": len(periods),
            }
            sim = simulate_masterplan(config, week_rows, env_months, calib_rows)
            rows_ml = build_ml_rows_from_simulation(
                sim, calib_rows, zone_id=resolved_zone, standards_ds=standards_ds, steering_ctx=steering_ctx
            )
            source_kind = f"calib_dir_sim({used_files_cnt}files)" if has_dir_records else "html_calib_csv"
            if weather_ds is not None:
                source_kind += "+weather_csv"

        if calib_csv_path and has_dir_records:
            source_kind += "+calib_csv"

    else:
        resolved_zone = zone_id or "Zone_A"
        try:
            rows_ml, source_kind = load_legacy_tabular_records(
                db_path=db_path,
                csv_path=csv_path,
                zone_id=resolved_zone,
                season_start_date=season_start_date,
                standards_ds=standards_ds,
            )
            plan_meta = {
                "source": source_kind,
                "zone_label": resolved_zone,
                "crop_start": str(rows_ml[0]["date"]) if rows_ml else season_start_date,
                "harvest_end": str(rows_ml[-1]["date"]) if rows_ml else harvest_end_date,
                "plan_weeks": len(rows_ml),
            }
        except FileNotFoundError as exc:
            calib_dir_note = f"'{calib_dir}' 폴더 내 *.csv/*.xlsx/*.xls 파일, " if not no_calib_dir and calib_dir else ""
            raise FileNotFoundError(
                f"학습할 실측 데이터를 찾을 수 없습니다. {calib_dir_note}"
                f"HTML 내보내기 파일(--plan, --masterplan-csv, --calib-csv) 또는 '{db_path}' / '{csv_path}'를 확인해 주세요."
            ) from exc

    predictions, metrics = fit_and_predict_ml(
        rows_ml,
        base_week=base_week,
        min_weeks=min_weeks,
        extra_train_rows=extra_train_rows,
        model_choice=model_choice,
        select_metric=select_metric,
        registry=registry,
    )

    features_used = list(metrics.get("features_used") or FEATURES)
    matching_summary: Dict[str, Any] = {
        "common_keys": COMMON_KEY_FIELDS,
        "schema_version": SCHEMA_VERSION,
        "registry_file": str(registry.get("_path") or DEFAULT_MODEL_REGISTRY_FILE),
        "standards_csv": str(resolved_standards_path) if resolved_standards_path else None,
        "steering_plan": str(resolved_steering_path) if resolved_steering_path else None,
        "input_order": {
            "weather": WEATHER_INPUT_COLS,
            "plan": PLAN_INPUT_COLS,
            "calib": CALIB_INPUT_COLS,
            "standards_st": ST_46_48_COLS,
            "model_features": features_used,
            "target": TARGET,
        },
        "weather": weather_match_stats if weather_ds is not None else {"enabled": False},
        "plan": plan_meta,
        "calib": {
            "files_used_count": len(dir_scan["files_used"]),
            "raw_rows": dir_scan["raw_rows"],
            "merged_rows": dir_scan["merged_rows"],
            "duplicates_merged": dir_scan["duplicates_merged"],
            "valid_obs_rows": dir_scan["valid_obs_count"],
            "zones_detected": dir_scan["zones"],
            "target_zone": resolved_zone,
            "plan_matched_rows": calib_match_stats["plan_matched_rows"],
            "plan_date_matched": calib_match_stats["plan_date_matched"],
            "plan_week_fallback": calib_match_stats["plan_week_fallback"],
            "extra_train_rows": len(extra_train_rows),
        },
    }

    print(f"[공통 연결 키] {', '.join(COMMON_KEY_FIELDS)} (schema_version={SCHEMA_VERSION})")
    if weather_ds is not None:
        print(
            f"[기상 매칭 진단] 지점={weather_match_stats.get('station', '-')} "
            f"| 정확 일자(date 1:1)={weather_match_stats.get('exact_date_matches', 0)}일 "
            f"| 평년 동일일(MM-DD)={weather_match_stats.get('mmdd_fallback_matches', 0)}일 "
            f"| 월평균 폴백={weather_match_stats.get('monthly_fallback_matches', 0)}일"
        )
    print(
        f"[계획·실적 매칭 진단] 대상 구역={resolved_zone} | 계획 작기={plan_meta['crop_start']}~{plan_meta['harvest_end']}({plan_meta['plan_weeks']}주) "
        f"| 실적 매칭={calib_match_stats['plan_matched_rows']}건(date={calib_match_stats['plan_date_matched']}, week={calib_match_stats['plan_week_fallback']}) "
        f"| 타 구역/기간 추가 학습={len(extra_train_rows)}건"
    )
    print(f"[입력 변수 순서] 피처 {len(features_used)}개: {', '.join(features_used)} -> 타깃: {TARGET}")
    comp = metrics["model_comparison"]
    rf_c, hgb_c = comp["rf"], comp["hgb"]
    hgb_cv_str = (
        f"CV_MAE={hgb_c['cv_mae']:.4f}, CV_RMSE={hgb_c['cv_rmse']:.4f}"
        if hgb_c["status"] == "trained" and hgb_c["cv_mae"] is not None
        else f"미적용({hgb_c['note']})"
    )
    print(
        f"[모델 비교] RF(CV_MAE={rf_c['cv_mae']:.4f}, CV_RMSE={rf_c['cv_rmse']:.4f}) vs "
        f"HGB({hgb_cv_str}) -> 선택: {metrics['model_name']} | {metrics['selection_reason']}"
    )

    metrics_block = {
        "rep_model": metrics["rep_model"],
        "model_key": metrics["model_key"],
        "requested_model": metrics["requested_model"],
        "selection_metric": metrics["selection_metric"],
        "selection_reason": metrics["selection_reason"],
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "bias": metrics["bias"],
        "bias_factor": metrics["bias_factor"],
        "cv_mae": metrics["cv_mae"],
        "cv_rmse": metrics["cv_rmse"],
        "train_samples": metrics["train_samples"],
        "matched_obs_weeks": metrics["matched_obs_weeks"],
        "holdout_window": metrics["holdout_window"],
        "model_comparison": metrics["model_comparison"],
    }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "source_app": SOURCE_APP,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "zone_id": resolved_zone,
        "zone": resolved_zone,
        "base_week": metrics["base_week"],
        "rep_model": metrics["rep_model"],
        "model": metrics["model_name"],
        "model_key": metrics["model_key"],
        "requested_model": metrics["requested_model"],
        "selection_metric": metrics["selection_metric"],
        "selection_reason": metrics["selection_reason"],
        "bias_factor": metrics["bias_factor"],
        "bias": metrics["bias"],
        "features_used": features_used,
        "features": features_used,
        "metrics": metrics_block,
        "model_comparison": metrics["model_comparison"],
        "matched_obs_weeks": metrics["matched_obs_weeks"],
        "train_samples": metrics["train_samples"],
        "calib_files_used": dir_scan["files_used"],
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "cv_mae": metrics["cv_mae"],
        "cv_rmse": metrics["cv_rmse"],
        "source": source_kind,
        "registry_file": matching_summary["registry_file"],
        "standards_csv": matching_summary["standards_csv"],
        "season_summary": metrics["season_summary"],
        "short_term_forecast": metrics["short_term_forecast"],
        "season_forecast": predictions,
        "matching_summary": matching_summary,
        "data_snapshot": {
            "fingerprint": snapshot["fingerprint"],
            "data_fingerprint": snapshot["data_fingerprint"],
            "file_count": snapshot["file_count"],
            "files_used": snapshot["files_used"],
            "merged_rows": snapshot["merged_rows"],
            "valid_obs_rows": snapshot["valid_obs_rows"],
            "weather_file": snapshot["weather_file"],
            "weather_hash": snapshot["weather_hash"],
            "plan_file": snapshot["plan_file"],
            "plan_hash": snapshot["plan_hash"],
        },
        "predictions": predictions,
    }

    export_ml_predictions_json(payload, output_json=output_json)
    if auto_train or state_file:
        next_state = record_train_run_in_state(
            state=prior_state,
            snapshot=snapshot,
            payload=payload,
            mode_label="자동학습" if auto_train else "수동 CLI 학습",
            trigger_reason=(auto_eval["reason"] if auto_eval else "CLI 수동 학습 실행"),
            delta_obs=(auto_eval["delta_obs"] if auto_eval else snapshot["valid_obs_rows"]),
            status="성공",
        )
        save_train_state(next_state, resolved_state_path)
    return payload


def train_and_export_json(
    zone_id: str = "Zone_A",
    base_week: Optional[int] = None,
    min_weeks: int = 4,
    output_json: Optional[str] = None,
    season_start_date: str = "2027-01-01",
    **kwargs: Any,
) -> Dict[str, Any]:
    """기존 호출부 호환용 래퍼 함수"""
    return run_pipeline(
        zone_id=zone_id,
        base_week=base_week,
        min_weeks=min_weeks,
        output_json=output_json,
        season_start_date=season_start_date,
        **kwargs,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    default_out = resolve_default_output_path()
    parser = argparse.ArgumentParser(
        description="LMH-Tomato-Planner v4.0 (public/simulator.html) 연동 ML 학습 및 ml_pred.json 생성기",
    )
    parser.add_argument("--plan", help="HTML [계획 저장(JSON)] / [캘리브레이션 프리셋 저장] / localStorage JSON 파일 경로")
    parser.add_argument("--masterplan-csv", help="HTML [마스터플랜 CSV 다운로드] (토마토_마스터플랜_v3_*.csv) 경로")
    parser.add_argument("--calib-csv", help="HTML [CSV 양식 받기] 실측 데이터 CSV/Excel(.xlsx/.xls) 경로")
    parser.add_argument(
        "--calib-dir",
        default=DEFAULT_CALIB_DIR,
        help=f"다중 실측 CSV/Excel(.csv, .xlsx, .xls) 파일 자동 수집·병합 폴더 경로 (기본: {DEFAULT_CALIB_DIR})",
    )
    parser.add_argument(
        "--no-calib-dir",
        action="store_true",
        help="실측 파일 폴더(--calib-dir) 자동 스캔 비활성화",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="--calib-dir 하위 디렉터리의 *.csv, *.xlsx, *.xls 파일까지 재귀 스캔",
    )
    parser.add_argument("--weather-csv", help="기상청 ASOS 일자료 또는 Open-Meteo 기상 관측 CSV 경로")
    parser.add_argument("--weather-db", help="localStorage(LMH_TOMATO_PLANNER_V3_WEATHER_DB) JSON 파일 경로")
    parser.add_argument("--weather-dir", default=DEFAULT_WEATHER_DIR, help=f"누적 기상 관측 CSV 폴더 경로 (기본: {DEFAULT_WEATHER_DIR})")
    parser.add_argument("--plan-dir", default=DEFAULT_PLAN_DIR, help=f"누적 기준 계획(JSON/CSV) 폴더 경로 (기본: {DEFAULT_PLAN_DIR})")
    parser.add_argument("--station", help="다중 지점 ASOS CSV에서 사용할 지점명 (예: 논산, 대전, 수원)")
    parser.add_argument("--db", default="smartfarm_yield_swing.db", help="레거시 SQLite DB 경로")
    parser.add_argument("--csv", default="raw_yield_source.csv", help="레거시 원천 CSV 경로")
    parser.add_argument("--zone", default=None, help="출력 JSON에 기록할 구역/품종 라벨")
    parser.add_argument("--base-week", type=int, default=None, help="학습 기준 마지막 주차 (미지정 시 실측 마지막 주차 자동 사용)")
    parser.add_argument("--min-weeks", type=int, default=4, help="학습에 필요한 최소 실측 샘플 수 (기본: 4)")
    parser.add_argument(
        "--model",
        choices=list(SUPPORTED_MODEL_CHOICES),
        default=DEFAULT_MODEL_CHOICE,
        help="대표 예측 모델 선택 (auto: RF vs HGB 검증 오차 비교 후 자동 선택, rf: RandomForest, hgb: HistGradientBoosting)",
    )
    parser.add_argument(
        "--select-metric",
        choices=list(SUPPORTED_SELECT_METRICS),
        default=DEFAULT_SELECT_METRIC,
        help="auto 모델 선택 기준 검증 지표 (mae 또는 rmse, 기본: mae)",
    )
    parser.add_argument("--auto", action="store_true", help="누적 데이터 증가·조건 충족 시에만 자동 재학습 실행 (중복 학습 방지)")
    parser.add_argument("--min-new-obs", type=int, default=1, help="--auto 실행에 필요한 최소 신규 실측 증가 건수 (기본: 1)")
    parser.add_argument("--state-file", default=None, help=f"학습 체크포인트 JSON 저장 경로 (기본: {DEFAULT_TRAIN_STATE_FILE})")
    parser.add_argument("--standards-csv", default=None, help=f"st_ 1:1 기준선 CSV 경로 (기본: {DEFAULT_COLD_START_STANDARDS_FILE})")
    parser.add_argument("--registry", default=None, help=f"모델 레지스트리 JSON 경로 (기본: {DEFAULT_MODEL_REGISTRY_FILE})")
    parser.add_argument("--steering-plan", default=None, help="CropSteering 4.2 연계 steering_plan.json 경로 (선택)")
    parser.add_argument("--start", default="2027-01-01", help="작기 시작일 YYYY-MM-DD (단독 CSV 실행 시)")
    parser.add_argument("--harvest-end", default="2027-12-31", help="수확 종료일 YYYY-MM-DD (단독 CSV 실행 시)")
    parser.add_argument(
        "-o",
        "--output",
        default=default_out,
        help=f"출력 ML 예측 JSON 경로 (기본: {default_out})",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    result = run_pipeline(
        plan_path=args.plan,
        masterplan_csv_path=args.masterplan_csv,
        calib_csv_path=args.calib_csv,
        calib_dir=args.calib_dir,
        no_calib_dir=args.no_calib_dir,
        calib_dir_recursive=args.recursive,
        weather_csv_path=args.weather_csv,
        weather_db_path=args.weather_db,
        weather_dir=args.weather_dir,
        plan_dir=args.plan_dir,
        station=args.station,
        db_path=args.db,
        csv_path=args.csv,
        zone_id=args.zone,
        base_week=args.base_week,
        min_weeks=args.min_weeks,
        output_json=args.output,
        season_start_date=args.start,
        harvest_end_date=args.harvest_end,
        auto_train=args.auto,
        min_new_obs=args.min_new_obs,
        state_file=args.state_file,
        model_choice=args.model,
        select_metric=args.select_metric,
        standards_csv_path=args.standards_csv,
        registry_path=args.registry,
        steering_plan_path=args.steering_plan,
    )

    if result.get("skipped"):
        ev = result.get("auto_eval") or {}
        print(f"[건너뜀] 자동학습 조건 미충족: {ev.get('reason', '-')}")
        return

    out_saved = args.output or resolve_default_output_path()
    mae_str = f"{result['mae']:.4f}" if result["mae"] is not None else "-"
    rmse_str = f"{result['rmse']:.4f}" if result["rmse"] is not None else "-"
    files_cnt = len(result.get("calib_files_used") or [])
    train_samples = result.get("train_samples", result["matched_obs_weeks"])
    print(
        f"[완료] {out_saved} 저장됨 | schema={result.get('schema_version', SCHEMA_VERSION)} | "
        f"구역: {result['zone_id']} | 모델: {result['rep_model']} | "
        f"폴더 파일: {files_cnt}개 | 학습 샘플: {train_samples}건 | "
        f"총 {len(result['season_forecast'])}주 예측 (단기 {len(result['short_term_forecast'])}주, 실측 매칭 {result['matched_obs_weeks']}주, "
        f"MAE={mae_str} kg/㎡, RMSE={rmse_str} kg/㎡)"
    )


if __name__ == "__main__":
    main()
