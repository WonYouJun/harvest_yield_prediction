#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
토마토 스마트팜 마스터플랜 · 머신러닝 학습 통합 Streamlit 웹 앱 (app.py)

- 다중 CSV(.csv) 및 엑셀(.xlsx, .xls) 실측 파일 업로드·미리보기·개별 제외/초기화
- 버튼 클릭으로 train_export_ml.py 실행 및 학습 로그·MAE/RMSE·예측 차트·ml_pred.json 확인/다운로드
- 기존 public/simulator.html을 Streamlit 내부에 임베드하고 생성된 ml_pred.json을 자동 연동
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import train_export_ml as ml_engine

ROOT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT_DIR / "train_export_ml.py"
SIMULATOR_HTML = ROOT_DIR / "public" / "simulator.html"
REPO_DATA_DIR = ROOT_DIR / "data"
REPO_CALIB_DIR = REPO_DATA_DIR / "calib_csv"
REPO_WEATHER_DIR = REPO_DATA_DIR / "weather"
REPO_PLAN_DIR = REPO_DATA_DIR / "plan"
REPO_STATE_FILE = REPO_DATA_DIR / ".ml_train_state.json"
DEFAULT_REGISTRY_FILE = ROOT_DIR / "yield_model_registry.json"
DEFAULT_STANDARDS_CSV = ROOT_DIR / "cold_start_standards.csv"
PUBLIC_ML_PRED = ROOT_DIR / "public" / "ml_pred.json"
SUPPORTED_EXTS = (".csv", ".xlsx", ".xls")


# ==============================================================================
# 유틸리티: 인코딩 감지 CSV/Excel 미리보기 · 작업 폴더 관리 · HTML ML 주입
# ==============================================================================
def decode_bytes_auto(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return raw.decode(enc).lstrip("\ufeff")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").lstrip("\ufeff")


def inspect_uploaded_table(filename: str, raw: bytes) -> Dict[str, Any]:
    """업로드된 CSV/Excel 파일의 행 수, 컬럼 목록, 시트 정보, 상위 미리보기를 안전하게 추출"""
    ext = Path(filename).suffix.lower()
    info: Dict[str, Any] = {
        "file_type": "CSV" if ext == ".csv" else f"Excel ({ext})",
        "sheet_names": [],
        "active_sheet": None,
        "row_count": 0,
        "col_count": 0,
        "columns": [],
        "preview_df": None,
        "error": None,
    }
    try:
        if ext == ".csv":
            text = decode_bytes_auto(raw)
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if not lines:
                info["error"] = "파일이 비어 있습니다."
                return info
            # 구분자 추정(탭/세미콜론/쉼표)
            sample_head = lines[0]
            sep = "\t" if "\t" in sample_head else (";" if ";" in sample_head and "," not in sample_head else ",")
            try:
                df = pd.read_csv(io.StringIO(text), sep=sep)
            except Exception:
                # 마스터플랜 CSV 등 다단 헤더 fallback
                df = pd.DataFrame([ln.split(sep) for ln in lines[:20]])
            info["row_count"] = int(len(df))
            info["col_count"] = int(len(df.columns))
            info["columns"] = [str(c) for c in df.columns]
            info["preview_df"] = df.head(5)
            return info

        # Excel (.xlsx / .xls)
        engine = "xlrd" if ext == ".xls" else "openpyxl"
        bio = io.BytesIO(raw)
        xls = pd.ExcelFile(bio, engine=engine)
        info["sheet_names"] = [str(s) for s in xls.sheet_names]
        chosen_df: Optional[pd.DataFrame] = None
        chosen_sheet: Optional[str] = None
        for s_name in xls.sheet_names:
            df_s = xls.parse(s_name)
            if not df_s.dropna(how="all").empty:
                chosen_df = df_s.dropna(how="all")
                chosen_sheet = str(s_name)
                break
        if chosen_df is None and xls.sheet_names:
            chosen_sheet = str(xls.sheet_names[0])
            chosen_df = xls.parse(chosen_sheet)

        if chosen_df is not None:
            info["active_sheet"] = chosen_sheet
            info["row_count"] = int(len(chosen_df))
            info["col_count"] = int(len(chosen_df.columns))
            info["columns"] = [str(c) for c in chosen_df.columns]
            info["preview_df"] = chosen_df.head(5)
        else:
            info["error"] = "유효한 시트 데이터를 찾지 못했습니다."
    except Exception as exc:
        info["error"] = f"미리보기 파싱 실패: {exc}"
    return info


def sanitize_filename(name: str) -> str:
    safe = Path(name).name.strip()
    safe = re.sub(r'[\\/:*?"<>|]+', "_", safe)
    return safe or "uploaded_data.csv"


def validate_ml_payload(data: Any) -> Optional[Dict[str, Any]]:
    """ml_pred.json 구조가 유효한지 안전하게 검증 (schema_version 4.8.1 및 레거시 호환)"""
    if not isinstance(data, dict):
        return None
    preds = data.get("predictions") or data.get("season_forecast")
    if not isinstance(preds, list) or len(preds) == 0:
        return None
    valid_points = 0
    for row in preds:
        if not isinstance(row, dict):
            continue
        w_val = row.get("week_no", row.get("week"))
        y_val = row.get("y_pred", row.get("pred", row.get("yield")))
        try:
            if w_val is not None and y_val is not None and float(w_val) >= 1 and float(y_val) == float(y_val):
                valid_points += 1
        except (TypeError, ValueError):
            continue
    return data if valid_points > 0 else None


def build_ml_meta_from_payload(payload: Dict[str, Any], source_label: str, updated_at: Optional[str] = None) -> Dict[str, Any]:
    files_used = payload.get("calib_files_used") or []
    preds = payload.get("predictions") or payload.get("season_forecast") or []
    metrics_obj = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    return {
        "schema_version": str(payload.get("schema_version") or "4.8.1"),
        "source_app": str(payload.get("source_app") or "YieldPrediction"),
        "source_label": source_label,
        "updated_at": updated_at or str(payload.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "zone": str(payload.get("zone_id") or payload.get("zone") or "-"),
        "model": str(payload.get("rep_model") or payload.get("model") or metrics_obj.get("rep_model") or "RandomForestRegressor"),
        "model_key": str(payload.get("model_key") or metrics_obj.get("model_key") or "rf"),
        "selection_metric": str(payload.get("selection_metric") or metrics_obj.get("selection_metric") or "mae"),
        "selection_reason": str(payload.get("selection_reason") or metrics_obj.get("selection_reason") or ""),
        "model_comparison": payload.get("model_comparison") or metrics_obj.get("model_comparison") or {},
        "pred_weeks": len(preds),
        "train_samples": payload.get("train_samples", metrics_obj.get("train_samples", payload.get("matched_obs_weeks", 0))),
        "files_used": [str(f) for f in files_used],
        "mae": payload.get("mae", metrics_obj.get("mae")),
        "rmse": payload.get("rmse", metrics_obj.get("rmse")),
        "bias_factor": payload.get("bias_factor", metrics_obj.get("bias_factor")),
        "season_summary": payload.get("season_summary") or {},
        "short_term_forecast": payload.get("short_term_forecast") or [],
        "matching_summary": payload.get("matching_summary") or {},
        "features": payload.get("features_used") or payload.get("features") or [],
    }


def resolve_active_ml_state() -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """세션 메모리 -> 세션 작업 폴더 ml_pred.json -> 저장소 기본 public/ml_pred.json 순으로 안전하게 최신 ML 결과 로드"""
    mem_payload = validate_ml_payload(st.session_state.get("ml_pred_payload"))
    if mem_payload is not None:
        meta = st.session_state.get("ml_pred_meta") or build_ml_meta_from_payload(mem_payload, "세션 학습 결과")
        return mem_payload, meta

    session_json = Path(st.session_state["session_work_dir"]) / "ml_pred.json"
    if session_json.exists():
        try:
            loaded = validate_ml_payload(json.loads(session_json.read_text(encoding="utf-8")))
            if loaded is not None:
                mtime_str = datetime.fromtimestamp(session_json.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                meta = build_ml_meta_from_payload(loaded, "수동 ML 학습", updated_at=mtime_str)
                st.session_state["ml_pred_payload"] = loaded
                st.session_state["ml_pred_meta"] = meta
                return loaded, meta
        except Exception:
            pass

    if PUBLIC_ML_PRED.exists():
        try:
            loaded = validate_ml_payload(json.loads(PUBLIC_ML_PRED.read_text(encoding="utf-8")))
            if loaded is not None:
                mtime_str = datetime.fromtimestamp(PUBLIC_ML_PRED.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                meta = build_ml_meta_from_payload(loaded, "저장소 기본 ml_pred.json", updated_at=mtime_str)
                st.session_state["ml_pred_payload"] = loaded
                st.session_state["ml_pred_meta"] = meta
                return loaded, meta
        except Exception:
            pass

    return None, {}


def ensure_session_state() -> None:
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0
    if "managed_files" not in st.session_state:
        st.session_state["managed_files"] = {}
    if "session_work_dir" not in st.session_state:
        st.session_state["session_work_dir"] = tempfile.mkdtemp(prefix="tomato_ml_")
    if "cfg_min_weeks" not in st.session_state:
        st.session_state["cfg_min_weeks"] = 4
    if "cfg_zone_opt" not in st.session_state:
        st.session_state["cfg_zone_opt"] = ""
    if "cfg_base_week_opt" not in st.session_state:
        st.session_state["cfg_base_week_opt"] = 0
    if "cfg_model_choice" not in st.session_state:
        st.session_state["cfg_model_choice"] = "auto"
    if "cfg_select_metric" not in st.session_state:
        st.session_state["cfg_select_metric"] = "mae"
    if "auto_train_enabled" not in st.session_state:
        st.session_state["auto_train_enabled"] = True
    if "auto_min_new_obs" not in st.session_state:
        st.session_state["auto_min_new_obs"] = 1
    if "seeded_repo_files" not in st.session_state:
        st.session_state["seeded_repo_files"] = True
        if REPO_CALIB_DIR.is_dir():
            for p in sorted(REPO_CALIB_DIR.iterdir(), key=lambda x: x.name.lower()):
                if p.is_file() and not p.name.startswith("~$") and p.suffix.lower() in SUPPORTED_EXTS:
                    raw = p.read_bytes()
                    meta = inspect_uploaded_table(p.name, raw)
                    st.session_state["managed_files"][p.name] = {
                        "name": p.name,
                        "bytes": raw,
                        "size_kb": round(len(raw) / 1024.0, 1),
                        "origin": "저장소 누적 파일",
                        "added_at": datetime.now().strftime("%H:%M:%S"),
                        "meta": meta,
                    }
    if "ml_pred_payload" not in st.session_state:
        st.session_state["ml_pred_payload"] = None
    if "ml_pred_meta" not in st.session_state:
        st.session_state["ml_pred_meta"] = {}
    if st.session_state["ml_pred_payload"] is None and PUBLIC_ML_PRED.exists():
        try:
            loaded = validate_ml_payload(json.loads(PUBLIC_ML_PRED.read_text(encoding="utf-8")))
            if loaded is not None:
                mtime_str = datetime.fromtimestamp(PUBLIC_ML_PRED.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                st.session_state["ml_pred_payload"] = loaded
                st.session_state["ml_pred_meta"] = build_ml_meta_from_payload(
                    loaded, "저장소 기본 ml_pred.json", updated_at=mtime_str
                )
        except Exception:
            st.session_state["ml_pred_payload"] = None
    if "last_run_log" not in st.session_state:
        st.session_state["last_run_log"] = ""
    if "last_run_error" not in st.session_state:
        st.session_state["last_run_error"] = ""
    if "last_run_cmd" not in st.session_state:
        st.session_state["last_run_cmd"] = ""
    if "just_trained_ok" not in st.session_state:
        st.session_state["just_trained_ok"] = False
    if "just_auto_trained_msg" not in st.session_state:
        st.session_state["just_auto_trained_msg"] = ""
    if "attempted_auto_fp" not in st.session_state:
        st.session_state["attempted_auto_fp"] = ""
    if "prev_weather_sig" not in st.session_state:
        st.session_state["prev_weather_sig"] = ""
    if "prev_plan_sig" not in st.session_state:
        st.session_state["prev_plan_sig"] = ""
    if "train_state" not in st.session_state:
        st.session_state["train_state"] = {"schema_version": 1, "history": []}
    if "state_source" not in st.session_state:
        st.session_state["state_source"] = "empty"
    if "state_saved_primary" not in st.session_state:
        st.session_state["state_saved_primary"] = False
    if "last_snapshot" not in st.session_state:
        st.session_state["last_snapshot"] = {}
    if "last_auto_eval" not in st.session_state:
        st.session_state["last_auto_eval"] = {}


def get_session_state_file() -> Path:
    return Path(st.session_state["session_work_dir"]) / ".ml_train_state.json"


def sync_managed_files_to_workdir() -> Path:
    """세션에 관리 중인 파일들을 학습 전용 작업 폴더(calib_csv)로 깨끗하게 동기화"""
    work_calib_dir = Path(st.session_state["session_work_dir"]) / "calib_csv"
    if work_calib_dir.exists():
        shutil.rmtree(work_calib_dir, ignore_errors=True)
    work_calib_dir.mkdir(parents=True, exist_ok=True)

    for fname, item in st.session_state["managed_files"].items():
        target = work_calib_dir / sanitize_filename(fname)
        target.write_bytes(item["bytes"])
    return work_calib_dir


def resolve_aux_paths(
    plan_file: Optional[Any],
    weather_file: Optional[Any],
) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    """업로드된 계획/기상 파일 또는 저장소 누적 폴더(data/plan, data/weather)의 파일 경로를 결정"""
    aux_dir = Path(st.session_state["session_work_dir"]) / "aux_inputs"
    if aux_dir.exists():
        shutil.rmtree(aux_dir, ignore_errors=True)
    aux_dir.mkdir(parents=True, exist_ok=True)

    plan_json_path: Optional[Path] = None
    masterplan_csv_path: Optional[Path] = None
    weather_csv_path: Optional[Path] = None

    if plan_file is not None:
        plan_name = sanitize_filename(plan_file.name)
        p_path = aux_dir / plan_name
        p_path.write_bytes(plan_file.getvalue())
        if plan_name.lower().endswith(".csv"):
            masterplan_csv_path = p_path
        else:
            plan_json_path = p_path
    else:
        kind, found_plan = ml_engine.auto_discover_input(plan_dir=str(REPO_PLAN_DIR))
        if kind == "plan" and found_plan is not None:
            plan_json_path = found_plan
        elif kind == "masterplan_csv" and found_plan is not None:
            masterplan_csv_path = found_plan

    if weather_file is not None:
        w_path = aux_dir / sanitize_filename(weather_file.name)
        w_path.write_bytes(weather_file.getvalue())
        weather_csv_path = w_path
    else:
        found_weather = ml_engine.auto_discover_weather_csv(str(REPO_WEATHER_DIR))
        if found_weather is not None:
            weather_csv_path = found_weather

    return plan_json_path, masterplan_csv_path, weather_csv_path


def run_training_subprocess(
    calib_dir: Path,
    out_json_path: Path,
    min_weeks: int,
    zone_opt: str,
    base_week_opt: int,
    plan_file: Optional[Any],
    weather_file: Optional[Any],
    model_choice: str = "auto",
    select_metric: str = "mae",
) -> Tuple[bool, str, str, Optional[Dict[str, Any]]]:
    """train_export_ml.py를 서브프로세스로 실행하고 로그 및 결과 JSON을 반환"""
    plan_json_path, masterplan_csv_path, weather_csv_path = resolve_aux_paths(plan_file, weather_file)

    cmd: List[str] = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--calib-dir",
        str(calib_dir),
        "--min-weeks",
        str(int(min_weeks)),
        "--model",
        str(model_choice or "auto"),
        "--select-metric",
        str(select_metric or "mae"),
        "--output",
        str(out_json_path),
    ]
    if REPO_WEATHER_DIR.is_dir():
        cmd.extend(["--weather-dir", str(REPO_WEATHER_DIR)])
    if REPO_PLAN_DIR.is_dir():
        cmd.extend(["--plan-dir", str(REPO_PLAN_DIR)])
    if DEFAULT_REGISTRY_FILE.is_file():
        cmd.extend(["--registry", str(DEFAULT_REGISTRY_FILE)])
    if DEFAULT_STANDARDS_CSV.is_file():
        cmd.extend(["--standards-csv", str(DEFAULT_STANDARDS_CSV)])
    if zone_opt.strip():
        cmd.extend(["--zone", zone_opt.strip()])
    if base_week_opt > 0:
        cmd.extend(["--base-week", str(int(base_week_opt))])

    if plan_json_path is not None:
        cmd.extend(["--plan", str(plan_json_path)])
    elif masterplan_csv_path is not None:
        cmd.extend(["--masterplan-csv", str(masterplan_csv_path)])

    if weather_csv_path is not None:
        cmd.extend(["--weather-csv", str(weather_csv_path)])

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.run(
        cmd,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    combined_log = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
    cmd_str = " ".join(cmd)

    if proc.returncode != 0:
        return False, cmd_str, combined_log or "알 수 없는 실행 오류가 발생했습니다.", None

    if not out_json_path.exists():
        return False, cmd_str, combined_log + "\n결과 파일(ml_pred.json)이 생성되지 않았습니다.", None

    raw_payload = json.loads(out_json_path.read_text(encoding="utf-8"))
    payload = validate_ml_payload(raw_payload)
    if payload is None:
        return False, cmd_str, combined_log + "\n생성된 ml_pred.json 형식이 올바르지 않거나 예측 데이터가 비어 있습니다.", None
    # 로컬/단일 실행 환경 호환을 위해 public/ml_pred.json에도 동기화 시도
    try:
        PUBLIC_ML_PRED.parent.mkdir(parents=True, exist_ok=True)
        PUBLIC_ML_PRED.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return True, cmd_str, combined_log, payload


def evaluate_and_maybe_auto_train() -> None:
    """
    현재 누적 데이터·체크포인트 상태를 평가하고,
    조건(자동학습 활성 · 최소 샘플 충족 · 신규 실측 N건 이상 증가 · 지문 변동)이 맞을 때만 자동학습을 1회 실행한다.
    """
    st.session_state["just_auto_trained_msg"] = ""
    work_calib_dir = sync_managed_files_to_workdir()
    plan_file = st.session_state.get("tab2_plan_upload")
    weather_file = st.session_state.get("tab2_weather_upload")
    plan_json_path, masterplan_csv_path, weather_csv_path = resolve_aux_paths(plan_file, weather_file)

    min_weeks = int(st.session_state.get("cfg_min_weeks", 4))
    zone_opt = str(st.session_state.get("cfg_zone_opt", "") or "")
    base_week_opt = int(st.session_state.get("cfg_base_week_opt", 0))
    model_choice = str(st.session_state.get("cfg_model_choice", "auto") or "auto")
    select_metric = str(st.session_state.get("cfg_select_metric", "mae") or "mae")
    auto_enabled = bool(st.session_state.get("auto_train_enabled", True))
    min_new_obs = int(st.session_state.get("auto_min_new_obs", 1))

    snapshot = ml_engine.inspect_data_snapshot(
        calib_dir=str(work_calib_dir),
        weather_csv_path=str(weather_csv_path) if weather_csv_path else None,
        plan_path=str(plan_json_path) if plan_json_path else None,
        masterplan_csv_path=str(masterplan_csv_path) if masterplan_csv_path else None,
        weather_dir=str(REPO_WEATHER_DIR),
        plan_dir=str(REPO_PLAN_DIR),
        min_weeks=min_weeks,
        zone_id=zone_opt.strip() or None,
        base_week=base_week_opt if base_week_opt > 0 else None,
        model_choice=model_choice,
        select_metric=select_metric,
    )

    session_state_path = get_session_state_file()
    train_state, state_src = ml_engine.load_train_state(REPO_STATE_FILE, fallback_state_path=session_state_path)

    # 세션 메모리 내 기존 history가 더 최신이면 병합 유지
    mem_state = st.session_state.get("train_state")
    if isinstance(mem_state, dict) and (mem_state.get("history") or mem_state.get("last_fingerprint")):
        if state_src == "empty":
            train_state = mem_state
            state_src = "session_memory"
        elif len(mem_state.get("history") or []) > len(train_state.get("history") or []):
            train_state["history"] = mem_state["history"]

    # 체크포인트 파일이 비어 있으면 ml_pred.json에서 안전 복구 (Streamlit Cloud 재시작 대응)
    if state_src == "empty" and not train_state.get("last_fingerprint"):
        active_payload, _ = resolve_active_ml_state()
        recovered = ml_engine.reconstruct_state_from_payload(active_payload, snapshot)
        if recovered is not None:
            train_state = recovered
            state_src = "recovered_ml_pred"
            ml_engine.save_train_state(train_state, REPO_STATE_FILE, fallback_state_path=session_state_path)

    auto_eval = ml_engine.evaluate_auto_train_trigger(
        snapshot=snapshot,
        state=train_state,
        min_weeks=min_weeks,
        min_new_obs=min_new_obs,
        auto_enabled=auto_enabled,
    )

    cur_fp = str(snapshot.get("fingerprint") or "")
    if auto_eval["should_train"] and cur_fp != st.session_state.get("attempted_auto_fp", ""):
        st.session_state["attempted_auto_fp"] = cur_fp
        session_out_json = Path(st.session_state["session_work_dir"]) / "ml_pred.json"
        with st.spinner(f"🔄 자동학습 실행 중... ({auto_eval['reason']})"):
            ok, cmd_str, log_text, payload = run_training_subprocess(
                calib_dir=work_calib_dir,
                out_json_path=session_out_json,
                min_weeks=min_weeks,
                zone_opt=zone_opt,
                base_week_opt=base_week_opt,
                plan_file=plan_file,
                weather_file=weather_file,
                model_choice=model_choice,
                select_metric=select_metric,
            )
        st.session_state["last_run_cmd"] = cmd_str
        st.session_state["last_run_log"] = log_text
        if ok and payload is not None:
            trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["ml_pred_payload"] = payload
            st.session_state["ml_pred_meta"] = build_ml_meta_from_payload(
                payload, "조건부 자동학습", updated_at=trained_at
            )
            st.session_state["last_run_error"] = ""
            st.session_state["just_auto_trained_msg"] = (
                f"🔄 자동학습 완료 ({trained_at} · 대표 모델: {payload.get('rep_model') or payload.get('model') or '-'}): "
                f"{auto_eval['reason']} — 1번 시뮬레이터 탭과 ml_pred.json이 최신 예측으로 갱신되었습니다."
            )
            train_state = ml_engine.record_train_run_in_state(
                state=train_state,
                snapshot=snapshot,
                payload=payload,
                mode_label="자동학습",
                trigger_reason=auto_eval["reason"],
                delta_obs=auto_eval["delta_obs"],
                status="성공",
            )
            saved_primary, _ = ml_engine.save_train_state(
                train_state, REPO_STATE_FILE, fallback_state_path=session_state_path
            )
            st.session_state["state_saved_primary"] = saved_primary
            auto_eval = ml_engine.evaluate_auto_train_trigger(
                snapshot=snapshot,
                state=train_state,
                min_weeks=min_weeks,
                min_new_obs=min_new_obs,
                auto_enabled=auto_enabled,
            )
        else:
            st.session_state["last_run_error"] = log_text
            st.session_state["just_auto_trained_msg"] = ""
            train_state = ml_engine.record_train_run_in_state(
                state=train_state,
                snapshot=snapshot,
                payload=None,
                mode_label="자동학습",
                trigger_reason=auto_eval["reason"],
                delta_obs=auto_eval["delta_obs"],
                status="실패",
                error_msg=log_text,
            )
            saved_primary, _ = ml_engine.save_train_state(
                train_state, REPO_STATE_FILE, fallback_state_path=session_state_path
            )
            st.session_state["state_saved_primary"] = saved_primary

    st.session_state["train_state"] = train_state
    st.session_state["state_source"] = state_src
    st.session_state["last_snapshot"] = snapshot
    st.session_state["last_auto_eval"] = auto_eval


def build_simulator_embed_html(
    ml_payload: Optional[Dict[str, Any]],
    ml_meta: Optional[Dict[str, Any]] = None,
) -> str:
    """public/simulator.html을 읽고 생성된 ml_pred.json을 window.__PRELOADED_ML_PRED__로 안전 주입"""
    if not SIMULATOR_HTML.exists():
        return "<h3>public/simulator.html 파일을 찾을 수 없습니다.</h3>"
    html_text = SIMULATOR_HTML.read_text(encoding="utf-8")
    valid_payload = validate_ml_payload(ml_payload)
    if valid_payload is None:
        return html_text

    safe_json = json.dumps(valid_payload, ensure_ascii=False).replace("</", "<\\/")
    source_desc = "ml_pred.json (Streamlit 학습 결과)"
    stamp = ""
    if isinstance(ml_meta, dict) and ml_meta.get("updated_at"):
        source_desc = f"ml_pred.json ({ml_meta.get('source_label', 'ML 학습')} · {ml_meta['updated_at']})"
        stamp = str(ml_meta["updated_at"])
    safe_label = json.dumps(source_desc, ensure_ascii=False).replace("</", "<\\/")

    inject_script = (
        f"<!-- ml-preload-stamp: {stamp} -->\n"
        f"<script>\n"
        f"window.__PRELOADED_ML_PRED__ = {safe_json};\n"
        f"window.__PRELOADED_ML_PRED_NAME__ = {safe_label};\n"
        f"</script>\n"
    )
    if "</head>" in html_text:
        return html_text.replace("</head>", inject_script + "</head>", 1)
    return inject_script + html_text


def apply_light_blue_theme_css() -> None:
    """깔끔한 흰 배경(#FFFFFF)과 채도를 맞춘 파란 계열(#2563EB / #1D4ED8 / #EFF6FF) 포인트 테마 적용"""
    st.markdown(
        """
        <style>
        :root {
            --ui-bg: #FFFFFF;
            --ui-bg-soft: #F8FAFC;
            --ui-surface: #FFFFFF;
            --ui-surface-alt: #EFF6FF;
            --ui-border: #E2E8F0;
            --ui-border-strong: #CBD5E1;
            --ui-ink: #0F172A;
            --ui-ink-sub: #334155;
            --ui-muted: #64748B;
            --ui-navy: #1E40AF;
            --ui-blue: #2563EB;
            --ui-blue-hover: #1D4ED8;
            --ui-blue-tint: #DBEAFE;
        }

        /* 1. 전체 메인 배경 및 상단 헤더/데코레이션 */
        html, body, .stApp,
        [data-testid="stApp"],
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewBlockContainer"],
        [data-testid="stMain"],
        .main {
            background-color: var(--ui-bg) !important;
            color: var(--ui-ink);
        }

        header[data-testid="stHeader"] {
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            right: 0 !important;
            height: 3.1rem !important;
            min-height: 3.1rem !important;
            background-color: rgba(255, 255, 255, 0.96) !important;
            backdrop-filter: blur(6px);
            border-bottom: 1px solid var(--ui-border);
            z-index: 999990 !important;
        }

        [data-testid="stDecoration"] {
            background-image: linear-gradient(90deg, #1D4ED8, #2563EB, #3B82F6) !important;
            height: 3px !important;
            z-index: 999992 !important;
        }

        [data-testid="stMainBlockContainer"],
        .main .block-container {
            padding-top: 3.45rem !important;
            padding-bottom: 1.25rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
        }

        [data-testid="stTabs"] {
            margin-top: 0 !important;
        }

        /* 2. 타이포그래피 및 구분선 */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
            color: var(--ui-ink);
            letter-spacing: -0.015em;
        }
        .stApp h4 {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--ui-navy);
            margin-top: 0.1rem;
            margin-bottom: 0.6rem;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid var(--ui-border);
        }
        .stApp p, .stApp li, .stApp label,
        [data-testid="stMarkdownContainer"] {
            color: var(--ui-ink-sub);
        }
        [data-testid="stCaptionContainer"], .stApp small {
            color: var(--ui-muted) !important;
        }
        .stApp hr {
            border-color: var(--ui-border) !important;
        }

        /* 3. 사이드바 영역 */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div:first-child,
        [data-testid="stSidebarContent"] {
            background-color: var(--ui-surface) !important;
            border-right: 1px solid var(--ui-border);
            color: var(--ui-ink);
        }

        /* 4. 입력 위젯 (number_input, text_input 등) */
        [data-baseweb="input"],
        [data-baseweb="base-input"],
        [data-testid="stNumberInputContainer"] {
            background-color: var(--ui-surface) !important;
            border: 1px solid var(--ui-border-strong) !important;
            border-radius: 8px !important;
            color: var(--ui-ink) !important;
        }
        [data-baseweb="input"]:focus-within,
        [data-baseweb="base-input"]:focus-within,
        [data-testid="stNumberInputContainer"]:focus-within {
            border-color: var(--ui-blue) !important;
            box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.15) !important;
        }
        [data-baseweb="input"] input,
        [data-baseweb="base-input"] input {
            background-color: transparent !important;
            color: var(--ui-ink) !important;
        }
        [data-testid="stNumberInputStepDown"],
        [data-testid="stNumberInputStepUp"] {
            background-color: var(--ui-bg) !important;
            color: var(--ui-ink-sub) !important;
            border-left: 1px solid var(--ui-border) !important;
        }
        [data-testid="stNumberInputStepDown"]:hover,
        [data-testid="stNumberInputStepUp"]:hover {
            background-color: var(--ui-surface-alt) !important;
            color: var(--ui-blue) !important;
        }

        /* 5. 탭(st.tabs) */
        [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid var(--ui-border-strong);
            padding-bottom: 0;
        }
        [data-baseweb="tab"] {
            background-color: var(--ui-bg-soft) !important;
            color: var(--ui-ink-sub) !important;
            border: 1px solid var(--ui-border) !important;
            border-bottom: none !important;
            border-radius: 10px 10px 0 0 !important;
            padding: 8px 16px !important;
            font-weight: 600 !important;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        [data-baseweb="tab"]:hover {
            background-color: var(--ui-surface-alt) !important;
            color: var(--ui-blue-hover) !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background-color: var(--ui-surface) !important;
            color: var(--ui-blue-hover) !important;
            border-color: var(--ui-border-strong) !important;
            font-weight: 700 !important;
        }
        [data-baseweb="tab-highlight"] {
            background-color: var(--ui-blue) !important;
            height: 3px !important;
        }
        [data-baseweb="tab-border"] {
            background-color: var(--ui-border) !important;
        }

        /* 6. Expander (안내 박스, 상세 미리보기, 로그, 테이블) */
        [data-testid="stExpander"],
        [data-testid="stExpander"] details {
            background-color: var(--ui-surface) !important;
            border: 1px solid var(--ui-border) !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stExpander"] summary {
            background-color: var(--ui-surface) !important;
            color: var(--ui-ink) !important;
            border-radius: 12px !important;
            font-weight: 600;
        }
        [data-testid="stExpander"] summary:hover {
            background-color: var(--ui-surface-alt) !important;
            color: var(--ui-blue-hover) !important;
        }

        /* 7. 파일 업로더 (st.file_uploader) */
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--ui-bg) !important;
            border: 1.5px dashed #93C5FD !important;
            border-radius: 12px !important;
            color: var(--ui-ink) !important;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            background-color: var(--ui-surface-alt) !important;
            border-color: var(--ui-blue) !important;
        }
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] span {
            color: var(--ui-muted) !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: var(--ui-surface) !important;
            color: var(--ui-blue-hover) !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background-color: var(--ui-blue-tint) !important;
            border-color: var(--ui-blue) !important;
            color: var(--ui-navy) !important;
        }
        [data-testid="stFileUploaderFile"] {
            background-color: var(--ui-surface) !important;
            border: 1px solid var(--ui-border) !important;
            border-radius: 8px !important;
            padding: 4px 10px !important;
        }

        /* 8. 버튼 (Primary / Secondary / Download) */
        button[kind="primary"],
        [data-testid="baseButton-primary"] {
            background-color: var(--ui-blue) !important;
            border: 1px solid var(--ui-blue-hover) !important;
            color: #ffffff !important;
            border-radius: 9px !important;
            font-weight: 700 !important;
            box-shadow: 0 1px 2px rgba(37, 99, 235, 0.18);
        }
        button[kind="primary"] *,
        [data-testid="baseButton-primary"] * {
            color: #ffffff !important;
        }
        button[kind="primary"]:hover:not(:disabled),
        [data-testid="baseButton-primary"]:hover:not(:disabled) {
            background-color: var(--ui-blue-hover) !important;
            border-color: var(--ui-navy) !important;
        }

        button[kind="secondary"],
        [data-testid="baseButton-secondary"],
        [data-testid="stDownloadButton"] button {
            background-color: var(--ui-surface) !important;
            border: 1px solid var(--ui-border-strong) !important;
            color: var(--ui-ink-sub) !important;
            border-radius: 9px !important;
            font-weight: 600 !important;
        }
        button[kind="secondary"]:hover:not(:disabled),
        [data-testid="baseButton-secondary"]:hover:not(:disabled),
        [data-testid="stDownloadButton"] button:hover:not(:disabled) {
            background-color: var(--ui-surface-alt) !important;
            border-color: var(--ui-blue) !important;
            color: var(--ui-blue-hover) !important;
        }

        /* 9. 지표 카드(st.metric), 알림(st.alert), 데이터프레임, 코드 블록 */
        [data-testid="stMetric"] {
            background-color: var(--ui-surface) !important;
            border: 1px solid var(--ui-border) !important;
            border-radius: 10px !important;
            padding: 12px 14px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            color: var(--ui-muted) !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--ui-blue-hover) !important;
        }

        [data-testid="stAlert"] {
            border-radius: 10px !important;
            border: 1px solid var(--ui-border) !important;
            background-color: var(--ui-surface) !important;
        }

        [data-testid="stDataFrame"],
        [data-testid="stCode"],
        [data-testid="stJson"] {
            background-color: var(--ui-surface) !important;
            border: 1px solid var(--ui-border) !important;
            border-radius: 10px !important;
            overflow: hidden;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--ui-surface) !important;
            border: 1px solid var(--ui-border) !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* 10. 시뮬레이터(simulator.html) 임베드 프레임 조화 */
        [data-testid="stIFrame"],
        [data-testid="stCustomComponentV1"] iframe,
        iframe[title*="streamlit_components"],
        iframe[srcdoc] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        }

        /* 11. 최상단 헤더 바 좌측 타이틀 (Share/GitHub/메뉴 아이콘과 동일 높이) */
        .st-topbar-brand {
            position: fixed;
            top: 0;
            left: 1.4rem;
            height: 3.1rem;
            display: flex;
            align-items: center;
            gap: 8px;
            z-index: 999991;
            pointer-events: none;
            max-width: calc(100vw - 280px);
            overflow: hidden;
            white-space: nowrap;
        }
        .st-topbar-badge {
            font-size: 1.05rem;
            line-height: 1;
            flex-shrink: 0;
        }
        .st-topbar-title {
            color: var(--ui-ink);
            font-size: 0.97rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .st-topbar-sub {
            color: var(--ui-blue-hover);
            font-size: 0.76rem;
            font-weight: 600;
            background-color: var(--ui-surface-alt);
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 2px 9px;
            flex-shrink: 0;
        }
        @media (max-width: 768px) {
            .st-topbar-brand {
                left: 0.9rem;
                max-width: calc(100vw - 210px);
            }
            .st-topbar-sub {
                display: none;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# Streamlit UI 구성
# ==============================================================================
st.set_page_config(
    page_title="토마토 스마트팜 생리보정 · ML 수확량 시뮬레이터",
    page_icon="🍅",
    layout="wide",
)
apply_light_blue_theme_css()
ensure_session_state()
evaluate_and_maybe_auto_train()

st.markdown(
    """
    <div class="st-topbar-brand" role="banner">
        <span class="st-topbar-badge">🍅</span>
        <span class="st-topbar-title">토마토 스마트팜 시뮬레이터</span>
        <span class="st-topbar-sub">생리보정 · ML 연동</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_sim, tab_train, tab_auto = st.tabs(
    ["1. 생리보정 수확량 시뮬레이터", "2. 업로드 데이터 ML 학습", "3. ML 자동학습"]
)

# ------------------------------------------------------------------------------
# TAB 1 (기본 탭): public/simulator.html 임베드 및 최신 ml_pred.json 자동 반영
# ------------------------------------------------------------------------------
with tab_sim:
    if st.session_state.get("just_auto_trained_msg"):
        st.info(st.session_state["just_auto_trained_msg"])

    payload_cur, ml_meta = resolve_active_ml_state()
    if payload_cur is not None:
        files_used = ml_meta.get("files_used") or []
        files_summary = f" · 파일 {len(files_used)}개" if files_used else ""
        mae_v = ml_meta.get("mae")
        mae_summary = f" · MAE={mae_v:.3f}" if isinstance(mae_v, (int, float)) else ""
        model_label = ml_meta.get("model") or "RandomForestRegressor"
        st.success(
            f"✅ 현재 반영된 ML 예측 결과: **{ml_meta.get('source_label', 'ML 학습')}** "
            f"(모델: **{model_label}** · 생성: {ml_meta.get('updated_at', '-')} · 구역: {ml_meta.get('zone', '-')} · "
            f"예측 {ml_meta.get('pred_weeks', 0)}주 · 학습 샘플 {ml_meta.get('train_samples', 0)}건"
            f"{files_summary}{mae_summary}) — 아래 시뮬레이터 그래프에 자동 반영되었습니다."
        )
    else:
        st.info(
            "💡 현재 연동된 외부 ML 예측 JSON이 없어 시뮬레이터 기본 물리·생리보정 모드로 표시됩니다. "
            "별도 실측 데이터로 학습하려면 **「2. 업로드 데이터 ML 학습」** 탭에서 학습을 실행하거나, "
            "시뮬레이터 내부에서 직접 실측 CSV 또는 `ml_pred.json` 파일을 불러올 수 있습니다."
        )

    embedded_html = build_simulator_embed_html(payload_cur, ml_meta)
    components.html(embedded_html, height=1380, scrolling=True)


# ------------------------------------------------------------------------------
# TAB 2: 다중 CSV/엑셀 업로드 · 학습 설정/계획/실적 1·2·3단계 구조 · 수동 ML 학습 실행
# ------------------------------------------------------------------------------
with tab_train:
    with st.expander("ℹ️ Streamlit Cloud 이용 안내 (파일 유지 및 저장 방법)", expanded=False):
        st.markdown(
            """
            - **다중 파일 지원**: CSV(`.csv`, UTF-8/CP949/EUC-KR 자동 인식)와 엑셀(`.xlsx`, `.xls`) 파일을 여러 개 동시에 올릴 수 있습니다.
            - **임시 저장소 주의**: Streamlit Cloud는 앱이 절전(Sleep)되거나 재시작되면 서버의 임시 파일이 초기화될 수 있습니다.
              학습 완료 후 아래 **「ml_pred.json 다운로드」** 버튼으로 결과 파일을 PC에 보관하시는 것을 권장합니다.
            - **시뮬레이터 자동 반영**: 학습이 완료되면 **「1. 생리보정 수확량 시뮬레이터」** 탭으로 이동했을 때 방금 생성된 ML 예측선이 주별 그래프에 자동으로 겹쳐 표시됩니다.
            """
        )

    st.subheader("⚙️ ML 학습 설정")
    st.caption(
        "공통 조인 키(`zone_id` · `week_no` · `date` · `year` · `month` · `iso_week`, schema `4.8.1`) 기준으로 기상·계획·실적·`cold_start_standards.csv`(`st_` 1:1) 데이터를 자동 정규화·매칭합니다. "
        "레거시 별칭(`cum_p_n_8w`, `tr_ratio`, `t_avg`, `fruit_weight_avg`, `co2_mean`, `zone`, `week` 등) 업로드 시에도 마스터 코드로 자동 정규화됩니다. "
        "조건부 자동학습 설정·현황·이력은 **「3. ML 자동학습」** 탭에서 확인할 수 있습니다."
    )

    # 1. 학습 설정
    with st.container(border=True):
        st.markdown("#### 1. 학습 설정")
        opt1, opt2, opt3 = st.columns(3)
        with opt1:
            min_weeks = st.number_input(
                "최소 학습 실측 샘플 수 (--min-weeks)",
                min_value=1,
                max_value=52,
                step=1,
                key="cfg_min_weeks",
                help="업로드된 실측 데이터 합계가 이 수보다 적으면 학습이 중단됩니다.",
            )
        with opt2:
            zone_opt = st.text_input(
                "대상 구역/작기 지정 (선택, --zone)",
                key="cfg_zone_opt",
                placeholder="비워두면 자동 선택 (예: Zone_A)",
            )
        with opt3:
            base_week_opt = st.number_input(
                "학습 기준 마지막 주차 (--base-week, 0=자동)",
                min_value=0,
                max_value=104,
                step=1,
                key="cfg_base_week_opt",
            )

        mopt1, mopt2 = st.columns(2)
        model_label_map = {
            "auto": "자동 선택 (RF vs HGB 검증 오차 비교)",
            "rf": "RandomForestRegressor 고정",
            "hgb": "HistGradientBoostingRegressor (소표본 시 RF 안전 폴백)",
        }
        metric_label_map = {
            "mae": "검증 MAE 최소 기준 (kg/㎡)",
            "rmse": "검증 RMSE 최소 기준 (kg/㎡)",
        }
        with mopt1:
            model_choice = st.selectbox(
                "대표 예측 모델 선택 (--model)",
                options=["auto", "rf", "hgb"],
                key="cfg_model_choice",
                format_func=lambda x: model_label_map.get(x, x),
                help="RandomForestRegressor와 HistGradientBoostingRegressor를 함께 학습·비교하고 대표 모델을 선택합니다.",
            )
        with mopt2:
            select_metric = st.selectbox(
                "자동 선택 기준 오차 지표 (--select-metric)",
                options=["mae", "rmse"],
                key="cfg_select_metric",
                format_func=lambda x: metric_label_map.get(x, x),
                disabled=(model_choice != "auto"),
                help="자동 선택 모드에서 대표 모델을 고를 때 비교할 검증 오차 기준입니다.",
            )

        repo_weather = ml_engine.auto_discover_weather_csv(str(REPO_WEATHER_DIR))
        if repo_weather is not None:
            st.caption(f"📁 저장소 누적 기상 CSV 감지됨: `data/weather/{repo_weather.name}` (미업로드 시 자동 사용)")

        std_csv_found = ml_engine.auto_discover_standards_csv(str(DEFAULT_STANDARDS_CSV) if DEFAULT_STANDARDS_CSV.is_file() else None)
        reg_exists = DEFAULT_REGISTRY_FILE.is_file()
        std_label = f"`{std_csv_found.name}`" if std_csv_found is not None else "기본 내장 기준선"
        reg_label = f"`{DEFAULT_REGISTRY_FILE.name}`" if reg_exists else "기본 내장 레지스트리"
        st.caption(f"📐 마스터 스키마 `4.8.1` 연동: 모델 레지스트리 {reg_label} · 1:1 기준선 CSV {std_label}")

        weather_upload = st.file_uploader(
            "기상 관측 CSV (기상청 ASOS / Open-Meteo)",
            type=["csv"],
            accept_multiple_files=False,
            key="tab2_weather_upload",
            help="외부 일사량/기온 보정이 필요할 때 선택적으로 업로드하세요.",
        )
        cur_w_sig = f"{weather_upload.name}:{len(weather_upload.getvalue())}" if weather_upload is not None else ""
        if cur_w_sig != st.session_state.get("prev_weather_sig", ""):
            st.session_state["prev_weather_sig"] = cur_w_sig
            if st.session_state.get("auto_train_enabled", True):
                st.rerun()

    # 2. 계획 파일 업로드
    with st.container(border=True):
        st.markdown("#### 2. 계획 파일 업로드")
        _, repo_plan = ml_engine.auto_discover_input(plan_dir=str(REPO_PLAN_DIR))
        if repo_plan is not None and REPO_PLAN_DIR in repo_plan.parents:
            st.caption(f"📁 저장소 누적 기준 계획 감지됨: `data/plan/{repo_plan.name}` (미업로드 시 자동 사용)")

        plan_upload = st.file_uploader(
            "시뮬레이터 계획 (JSON 또는 마스터플랜 CSV)",
            type=["json", "csv"],
            accept_multiple_files=False,
            key="tab2_plan_upload",
            help="simulator.html에서 [계획 저장(JSON)] 또는 [마스터플랜 CSV 다운로드]로 저장한 파일이 있으면 함께 연결할 수 있습니다.",
        )
        cur_p_sig = f"{plan_upload.name}:{len(plan_upload.getvalue())}" if plan_upload is not None else ""
        if cur_p_sig != st.session_state.get("prev_plan_sig", ""):
            st.session_state["prev_plan_sig"] = cur_p_sig
            if st.session_state.get("auto_train_enabled", True):
                st.rerun()

    # 3. 실적 파일 업로드
    with st.container(border=True):
        st.markdown("#### 3. 실적 파일 업로드")
        col_up, col_ctrl = st.columns([3, 1])
        with col_up:
            new_uploads = st.file_uploader(
                "실측 수확량·환경 데이터 파일 업로드 (CSV / Excel 여러 개 선택 가능)",
                type=["csv", "xlsx", "xls"],
                accept_multiple_files=True,
                key=f"calib_uploader_{st.session_state['uploader_key']}",
            )
            if new_uploads:
                added_cnt = 0
                for uf in new_uploads:
                    safe_name = sanitize_filename(uf.name)
                    raw_bytes = uf.getvalue()
                    prev = st.session_state["managed_files"].get(safe_name)
                    if prev is None or prev["bytes"] != raw_bytes:
                        meta = inspect_uploaded_table(safe_name, raw_bytes)
                        st.session_state["managed_files"][safe_name] = {
                            "name": safe_name,
                            "bytes": raw_bytes,
                            "size_kb": round(len(raw_bytes) / 1024.0, 1),
                            "origin": "사용자 업로드",
                            "added_at": datetime.now().strftime("%H:%M:%S"),
                            "meta": meta,
                        }
                        added_cnt += 1
                if added_cnt > 0:
                    st.success(f"{added_cnt}개 파일이 학습 목록에 반영되었습니다.")
                    if st.session_state.get("auto_train_enabled", True):
                        st.rerun()

        with col_ctrl:
            st.write("")
            st.write("")
            if st.button("🧹 업로드 목록 전체 초기화", use_container_width=True):
                st.session_state["managed_files"] = {}
                st.session_state["uploader_key"] += 1
                st.rerun()

        managed: Dict[str, Dict[str, Any]] = st.session_state["managed_files"]
        st.markdown(f"**📁 현재 학습 대상 파일 목록 ({len(managed)}개)**")

        if not managed:
            st.info("아직 등록된 실측 파일이 없습니다. 위 업로더에서 `.csv`, `.xlsx`, `.xls` 파일을 하나 이상 올려 주세요.")
        else:
            summary_rows = []
            for fname, item in managed.items():
                meta = item["meta"]
                cols_preview = ", ".join(meta["columns"][:6])
                if len(meta["columns"]) > 6:
                    cols_preview += f" 외 {len(meta['columns']) - 6}개"
                summary_rows.append({
                    "파일명": fname,
                    "구분": item["origin"],
                    "형식": meta["file_type"],
                    "시트": meta["active_sheet"] or "-",
                    "행 수": meta["row_count"],
                    "컬럼 수": meta["col_count"],
                    "주요 컬럼": cols_preview or "-",
                    "크기(KB)": item["size_kb"],
                })
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            with st.expander("🔍 업로드 파일별 상세 미리보기 및 개별 제외", expanded=False):
                for fname in list(managed.keys()):
                    item = managed[fname]
                    meta = item["meta"]
                    c1, c2 = st.columns([5, 1])
                    with c1:
                        sheet_note = f" · 시트: `{meta['active_sheet']}`" if meta["active_sheet"] else ""
                        st.markdown(f"**{fname}** ({meta['file_type']}{sheet_note} · {meta['row_count']}행 × {meta['col_count']}열)")
                    with c2:
                        if st.button("🗑️ 제외", key=f"del_{fname}", use_container_width=True):
                            del st.session_state["managed_files"][fname]
                            st.session_state["uploader_key"] += 1
                            st.rerun()
                    if meta.get("error"):
                        st.warning(meta["error"])
                    elif meta.get("preview_df") is not None:
                        st.dataframe(meta["preview_df"], use_container_width=True, hide_index=True)
                    st.divider()

    st.divider()
    run_col1, run_col2 = st.columns([2, 3])
    with run_col1:
        run_clicked = st.button(
            "🚀 ML 학습 실행 (train_export_ml.py)",
            type="primary",
            use_container_width=True,
            disabled=(len(managed) == 0 and plan_upload is None),
        )
    with run_col2:
        st.caption(
            "버튼을 누르면 목록의 모든 CSV/엑셀 파일을 병합·중복제거한 뒤 **RandomForestRegressor**와 "
            "**HistGradientBoostingRegressor**를 함께 비교 학습하여 대표 모델을 선택하고 `ml_pred.json` 및 1번 시뮬레이터 탭에 자동 반영합니다."
        )

    if run_clicked:
        with st.spinner("실측 파일 병합 및 다중 모델(RF · HistGradientBoosting) 비교 학습 실행 중..."):
            work_calib_dir = sync_managed_files_to_workdir()
            session_out_json = Path(st.session_state["session_work_dir"]) / "ml_pred.json"
            ok, cmd_str, log_text, payload = run_training_subprocess(
                calib_dir=work_calib_dir,
                out_json_path=session_out_json,
                min_weeks=int(min_weeks),
                zone_opt=zone_opt,
                base_week_opt=int(base_week_opt),
                plan_file=plan_upload,
                weather_file=weather_upload,
                model_choice=str(model_choice),
                select_metric=str(select_metric),
            )
            st.session_state["last_run_cmd"] = cmd_str
            st.session_state["last_run_log"] = log_text
            snap_now = st.session_state.get("last_snapshot") or ml_engine.inspect_data_snapshot(
                calib_dir=str(work_calib_dir),
                min_weeks=int(min_weeks),
                zone_id=zone_opt.strip() or None,
                base_week=int(base_week_opt) if int(base_week_opt) > 0 else None,
                model_choice=str(model_choice),
                select_metric=str(select_metric),
            )
            cur_state = st.session_state.get("train_state") or {"schema_version": 1, "history": []}
            prev_obs = int(cur_state.get("last_valid_obs_rows") or 0) if cur_state.get("last_fingerprint") else 0
            delta_obs = int(snap_now.get("valid_obs_rows") or 0) - prev_obs

            if ok and payload is not None:
                trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state["ml_pred_payload"] = payload
                st.session_state["ml_pred_meta"] = build_ml_meta_from_payload(
                    payload, "수동 ML 학습", updated_at=trained_at
                )
                st.session_state["last_run_error"] = ""
                st.session_state["just_trained_ok"] = True
                st.session_state["just_auto_trained_msg"] = ""
                next_state = ml_engine.record_train_run_in_state(
                    state=cur_state,
                    snapshot=snap_now,
                    payload=payload,
                    mode_label="수동 강제 학습",
                    trigger_reason="사용자 수동 학습 버튼 실행",
                    delta_obs=delta_obs,
                    status="성공",
                )
                saved_primary, _ = ml_engine.save_train_state(
                    next_state, REPO_STATE_FILE, fallback_state_path=get_session_state_file()
                )
                st.session_state["train_state"] = next_state
                st.session_state["state_saved_primary"] = saved_primary
                st.session_state["attempted_auto_fp"] = str(snap_now.get("fingerprint") or "")
                # 1번 시뮬레이터 탭(tab_sim)이 최신 ml_pred_payload로 즉시 재렌더링되도록 재실행
                st.rerun()
            else:
                st.session_state["last_run_error"] = log_text
                st.session_state["just_trained_ok"] = False
                next_state = ml_engine.record_train_run_in_state(
                    state=cur_state,
                    snapshot=snap_now,
                    payload=None,
                    mode_label="수동 강제 학습",
                    trigger_reason="사용자 수동 학습 버튼 실행",
                    delta_obs=delta_obs,
                    status="실패",
                    error_msg=log_text,
                )
                ml_engine.save_train_state(
                    next_state, REPO_STATE_FILE, fallback_state_path=get_session_state_file()
                )
                st.session_state["train_state"] = next_state
                st.error("❌ 학습 실행 중 오류가 발생했습니다. 아래 실행 로그를 확인해 주세요.")

    if st.session_state.get("just_trained_ok"):
        st.session_state["just_trained_ok"] = False
        st.success("✅ ML 학습 및 `ml_pred.json` 생성이 완료되었습니다! 상단 **「1. 생리보정 수확량 시뮬레이터」** 탭으로 이동하면 방금 생성된 ML 예측선이 자동 반영되어 있습니다.")

    if st.session_state["last_run_log"] or st.session_state["last_run_error"]:
        with st.expander("📋 실행 명령어 및 콘솔 로그 (stdout / stderr)", expanded=bool(st.session_state["last_run_error"])):
            if st.session_state["last_run_cmd"]:
                st.code(st.session_state["last_run_cmd"], language="bash")
            st.code(st.session_state["last_run_log"] or st.session_state["last_run_error"], language="text")

    # 학습 결과 요약 및 다운로드
    payload_cur, _ = resolve_active_ml_state()
    if isinstance(payload_cur, dict) and (payload_cur.get("predictions") or payload_cur.get("season_forecast")):
        st.subheader("📊 ML 학습 결과 요약 (ml_pred.json)")
        files_used = payload_cur.get("calib_files_used") or []
        preds = payload_cur.get("predictions") or payload_cur.get("season_forecast") or []
        top_metrics = payload_cur.get("metrics") if isinstance(payload_cur.get("metrics"), dict) else {}
        mae_v = payload_cur.get("mae", top_metrics.get("mae"))
        rmse_v = payload_cur.get("rmse", top_metrics.get("rmse"))
        bias_factor_v = payload_cur.get("bias_factor", top_metrics.get("bias_factor"))
        sel_model_name = str(payload_cur.get("rep_model") or payload_cur.get("model") or top_metrics.get("rep_model") or "RandomForestRegressor")
        sel_reason = str(payload_cur.get("selection_reason") or top_metrics.get("selection_reason") or "")
        comp_dict = payload_cur.get("model_comparison") or top_metrics.get("model_comparison") or {}
        schema_ver = str(payload_cur.get("schema_version") or "4.8.1")
        zone_disp = str(payload_cur.get("zone_id") or payload_cur.get("zone") or "-")
        train_samples_disp = payload_cur.get("train_samples", top_metrics.get("train_samples", payload_cur.get("matched_obs_weeks", 0)))
        bias_txt = f" · bias_factor={bias_factor_v:.4f}" if isinstance(bias_factor_v, (int, float)) else ""

        st.info(
            f"🤖 **대표 선택 모델:** `{sel_model_name}` (schema `{schema_ver}`{bias_txt})"
            + (f" — {sel_reason}" if sel_reason else "")
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("구역 / 작기 (zone_id)", zone_disp)
        m2.metric("사용된 파일 수", f"{len(files_used)}개")
        m3.metric("학습 샘플 수", f"{train_samples_disp}건")
        m4.metric("대표 MAE (kg/㎡)", f"{mae_v:.4f}" if isinstance(mae_v, (int, float)) else "-")
        m5.metric("대표 RMSE (kg/㎡)", f"{rmse_v:.4f}" if isinstance(rmse_v, (int, float)) else "-")

        season_sum = payload_cur.get("season_summary") or {}
        short_fc = payload_cur.get("short_term_forecast") or []
        if isinstance(season_sum, dict) and season_sum:
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("시즌 총 ML 예측", f"{float(season_sum.get('total_y_pred_kg_m2', 0) or 0):.2f} kg/㎡")
            s2.metric("시즌 물리보정(adj)", f"{float(season_sum.get('total_adj_kg_m2', 0) or 0):.2f} kg/㎡")
            s3.metric("예측 평균 단과중(w_avg)", f"{float(season_sum.get('mean_w_avg_g', 0) or 0):.1f} g")
            s4.metric("안정성 지수(swing_index)", f"{float(season_sum.get('mean_swing_index', 0) or 0):.3f}")

        if isinstance(short_fc, list) and short_fc:
            with st.expander(f"⏭️ 향후 3~4주 단기 예측 (short_term_forecast, {len(short_fc)}주)", expanded=False):
                st.dataframe(pd.DataFrame(short_fc), use_container_width=True, hide_index=True)

        if isinstance(comp_dict, dict) and comp_dict:
            st.markdown("**⚖️ 모델 성능 비교 (RandomForestRegressor vs HistGradientBoostingRegressor)**")
            comp_rows = []
            for mkey in ("rf", "hgb"):
                item = comp_dict.get(mkey)
                if not isinstance(item, dict):
                    continue
                is_sel = bool(item.get("selected"))
                st_code = str(item.get("status") or "-")
                status_txt = "정상 학습" if st_code == "trained" else "소표본 안전 폴백(미적용)"
                comp_rows.append({
                    "모델명": str(item.get("name") or mkey.upper()),
                    "대표 선택": "✅ 대표 선택됨" if is_sel else ("비교 후보" if st_code == "trained" else "미적용"),
                    "상태": status_txt,
                    "검증 방식": str(item.get("eval_method") or "-"),
                    "검증 MAE (kg/㎡)": f"{item['cv_mae']:.4f}" if isinstance(item.get("cv_mae"), (int, float)) else "-",
                    "검증 RMSE (kg/㎡)": f"{item['cv_rmse']:.4f}" if isinstance(item.get("cv_rmse"), (int, float)) else "-",
                    "실측 적합 MAE (kg/㎡)": f"{item['mae']:.4f}" if isinstance(item.get("mae"), (int, float)) else "-",
                    "실측 적합 RMSE (kg/㎡)": f"{item['rmse']:.4f}" if isinstance(item.get("rmse"), (int, float)) else "-",
                    "비고 / 안전장치": str(item.get("note") or "-"),
                })
            if comp_rows:
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        dl_col1, dl_col2 = st.columns([1, 2])
        with dl_col1:
            json_str = json.dumps(payload_cur, ensure_ascii=False, indent=2)
            st.download_button(
                label="📥 ml_pred.json 다운로드",
                data=json_str.encode("utf-8"),
                file_name="ml_pred.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl_col2:
            if files_used:
                st.caption(f"반영된 파일: {', '.join(files_used)}")

        match_summary = payload_cur.get("matching_summary") or {}
        if isinstance(match_summary, dict) and match_summary:
            with st.expander("🔗 기상 · 계획 · 실적 매칭 진단 및 표준 변수 순서", expanded=True):
                ck = match_summary.get("common_keys") or ["zone_id", "week_no", "date", "year", "month", "iso_week"]
                st.markdown(f"**공통 연결 키 (Time · Zone):** `{'` · `'.join(str(x) for x in ck)}`")

                d_col1, d_col2, d_col3 = st.columns(3)
                w_info = match_summary.get("weather") or {}
                p_info = match_summary.get("plan") or {}
                c_info = match_summary.get("calib") or {}

                with d_col1:
                    st.markdown("**1) 기상 데이터 매칭**")
                    if w_info.get("enabled") is False or not w_info:
                        st.caption("기상 관측 CSV 미연결 (기본/계획 내장 기상 사용)")
                    else:
                        dr = w_info.get("date_range") or []
                        dr_txt = f"{dr[0]} ~ {dr[1]}" if len(dr) == 2 else "-"
                        st.markdown(
                            f"- 지점: `{w_info.get('station', '-')}` ({w_info.get('source_type', '기상 CSV')})\n"
                            f"- 기간: `{dr_txt}` ({w_info.get('daily_days', 0)}일)\n"
                            f"- `date` 1:1 매칭: **{w_info.get('exact_date_matches', 0)}일** · "
                            f"`MM-DD` 폴백: **{w_info.get('mmdd_fallback_matches', 0)}일** · "
                            f"월평균: **{w_info.get('monthly_fallback_matches', 0)}일**"
                        )

                with d_col2:
                    st.markdown("**2) 계획(Plan) 기준 타임라인**")
                    st.markdown(
                        f"- 소스: `{p_info.get('source', '-')}`\n"
                        f"- 작기: `{p_info.get('crop_start', '-')}` ~ `{p_info.get('harvest_end', '-')}` ({p_info.get('plan_weeks', 0)}주)\n"
                        f"- 계획 구역 라벨: `{p_info.get('zone_label') or '-'}`"
                    )

                with d_col3:
                    st.markdown("**3) 실적 데이터 매칭 · 중복 정리**")
                    zones_det = c_info.get("zones_detected") or []
                    zones_txt = ", ".join(str(z) for z in zones_det) if zones_det else "-"
                    st.markdown(
                        f"- 병합 행: **{c_info.get('merged_rows', 0)}행** (원본 {c_info.get('raw_rows', 0)}행, 중복 정리 {c_info.get('duplicates_merged', 0)}건)\n"
                        f"- 계획 매칭: **{c_info.get('plan_matched_rows', 0)}건** (`date`={c_info.get('plan_date_matched', 0)}, `week`={c_info.get('plan_week_fallback', 0)})\n"
                        f"- 추가 학습 행(타 구역·기간): **{c_info.get('extra_train_rows', 0)}건** · 인식 구역: `{zones_txt}`"
                    )

                in_order = match_summary.get("input_order") or {}
                model_feats = in_order.get("model_features") or payload_cur.get("features_used") or payload_cur.get("features") or []
                var_rows = [
                    {"구분": "기상 입력 (Weather)", "변수 수": len(in_order.get("weather") or []), "표준 변수 순서": ", ".join(in_order.get("weather") or [])},
                    {"구분": "계획 입력 (Plan)", "변수 수": len(in_order.get("plan") or []), "표준 변수 순서": ", ".join(in_order.get("plan") or [])},
                    {"구분": "실적 입력 (Calib)", "변수 수": len(in_order.get("calib") or []), "표준 변수 순서": ", ".join(in_order.get("calib") or [])},
                    {"구분": "기준선 1:1 (st_)", "변수 수": len(in_order.get("standards_st") or []), "표준 변수 순서": ", ".join(in_order.get("standards_st") or [])},
                    {"구분": "ML 모델 피처 (X)", "변수 수": len(model_feats), "표준 변수 순서": ", ".join(model_feats)},
                    {"구분": "ML 예측 타깃 (y)", "변수 수": 1, "표준 변수 순서": str(in_order.get("target") or "y_actual")},
                ]
                st.dataframe(pd.DataFrame(var_rows), use_container_width=True, hide_index=True)

        pred_df = pd.DataFrame(preds)
        week_idx_col = "week_no" if "week_no" in pred_df.columns else ("week" if "week" in pred_df.columns else None)
        has_hgb_curve = "y_pred_hgb" in pred_df.columns and bool(pred_df["y_pred_hgb"].notna().any())
        candidate_cols = (
            ("y_pred", "y_pred_rf", "y_pred_hgb", "y_actual", "adj_kg")
            if has_hgb_curve
            else ("y_pred", "y_actual", "adj_kg")
        )
        chart_cols = [c for c in candidate_cols if c in pred_df.columns]
        if chart_cols and week_idx_col:
            chart_df = pred_df.set_index(week_idx_col)[chart_cols].rename(
                columns={
                    "y_pred": "대표 ML 예측 (y_pred)",
                    "y_pred_rf": "RandomForest 예측",
                    "y_pred_hgb": "HistGradientBoosting 예측",
                    "y_actual": "실측 (y_actual)",
                    "adj_kg": "물리 생리보정 (adj_kg)",
                }
            )
            st.line_chart(chart_df, use_container_width=True)

        with st.expander("📑 주차별 예측 테이블 및 JSON 원문 보기", expanded=False):
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
            st.json(payload_cur)


# ------------------------------------------------------------------------------
# TAB 3: ML 자동학습 (조건부 자동 재학습 설정 · 상태 · 저장/복구 경로 · 실행 이력)
# ------------------------------------------------------------------------------
with tab_auto:
    st.subheader("🔄 ML 자동학습")
    st.caption(
        "누적 실측 데이터(`data/calib_csv/` 및 업로드 파일)의 내용 해시와 유효 실측 샘플(`y_actual`) 증가분을 감지해, "
        "중복 학습 없이 조건이 충족될 때만 자동으로 재학습하고 `1. 생리보정 수확량 시뮬레이터` 탭에 즉시 반영합니다."
    )

    if st.session_state.get("just_auto_trained_msg"):
        st.success(st.session_state["just_auto_trained_msg"])

    # 자동학습 옵션 설정 카드
    with st.container(border=True):
        st.markdown("#### 1. 자동학습 트리거 설정")
        ac1, ac2, ac3 = st.columns([1.4, 1.4, 1.2])
        with ac1:
            st.toggle(
                "자동학습 사용 (누적 데이터 감지 시 자동 재학습)",
                key="auto_train_enabled",
                help="켜두면 새 실측 파일/행이 기준 건수 이상 누적되었을 때 자동으로 train_export_ml.py를 실행합니다.",
            )
        with ac2:
            st.number_input(
                "자동 재학습 기준 (신규 실측 N건 이상 증가 시)",
                min_value=1,
                max_value=50,
                step=1,
                key="auto_min_new_obs",
                help="직전 학습 시점의 유효 실측 샘플 수 대비 최소 이 건수 이상 새로 누적되어야 자동학습이 실행됩니다.",
            )
        with ac3:
            active_model_opt = str(st.session_state.get("cfg_model_choice", "auto") or "auto").upper()
            active_metric_opt = str(st.session_state.get("cfg_select_metric", "mae") or "mae").upper()
            st.markdown(
                f"**연동 학습 기준(2번 탭)**  \n"
                f"최소 샘플: `{st.session_state.get('cfg_min_weeks', 4)}건` · "
                f"구역: `{st.session_state.get('cfg_zone_opt') or '자동'}` · "
                f"기준 주차: `{st.session_state.get('cfg_base_week_opt') or '자동'}`  \n"
                f"모델: `{active_model_opt}` · 기준 지표: `{active_metric_opt}`"
            )

    train_state = st.session_state.get("train_state") or {"schema_version": 1, "history": []}
    snapshot = st.session_state.get("last_snapshot") or {}
    auto_eval = st.session_state.get("last_auto_eval") or {}

    is_auto_on = bool(st.session_state.get("auto_train_enabled", True))
    cur_obs = int(auto_eval.get("current_valid_obs", snapshot.get("valid_obs_rows", 0)) or 0)
    last_obs = int(auto_eval.get("last_valid_obs", train_state.get("last_valid_obs_rows", 0)) or 0)
    delta_obs = int(auto_eval.get("delta_obs", cur_obs - last_obs))
    last_trained_at = str(train_state.get("last_trained_at") or "-")
    last_mode = str(train_state.get("last_mode") or "-")
    status_code = str(auto_eval.get("status_code") or "idle")
    reason_text = str(auto_eval.get("reason") or "상태 계산 대기 중")

    criteria_label = (
        "비활성"
        if not is_auto_on
        else (
            "충족 (실행 대기)"
            if auto_eval.get("should_train")
            else ("최신 반영 완료" if status_code == "no_change" else "대기 (기준 미충족)")
        )
    )

    # 현재 상태 요약 지표 카드
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("자동학습 상태", "활성 (ON)" if is_auto_on else "비활성 (OFF)")
    k2.metric("재학습 기준 충족 여부", criteria_label, delta=f"{delta_obs:+d}건 (vs 직전 {last_obs}건)")
    k3.metric("현재 유효 실측 샘플", f"{cur_obs}건", delta=f"파일 {snapshot.get('file_count', 0)}개")
    k4.metric("마지막 학습 시각", last_trained_at, delta=last_mode if last_mode != "-" else None)

    with st.container(border=True):
        st.markdown("#### 2. 현재 트리거 판정 사유 및 제어")
        if not is_auto_on:
            st.warning(f"⏸️ **현재 판정:** {reason_text}")
        elif status_code in ("insufficient_min_weeks", "no_data", "obs_decreased", "below_new_obs_threshold"):
            st.info(f"⏳ **현재 판정:** {reason_text}")
        else:
            st.success(f"✅ **현재 판정:** {reason_text}")

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("🔍 누적 데이터 지금 다시 점검", use_container_width=True):
                st.session_state["attempted_auto_fp"] = ""
                st.rerun()
        with b2:
            state_json_bytes = json.dumps(train_state, ensure_ascii=False, indent=2).encode("utf-8")
            st.download_button(
                label="💾 체크포인트(.ml_train_state.json) 백업",
                data=state_json_bytes,
                file_name="ml_train_state.json",
                mime="application/json",
                use_container_width=True,
            )
        with b3:
            payload_cur, _ = resolve_active_ml_state()
            if isinstance(payload_cur, dict) and payload_cur.get("predictions"):
                st.download_button(
                    label="📥 최신 ml_pred.json 다운로드",
                    data=json.dumps(payload_cur, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name="ml_pred.json",
                    mime="application/json",
                    use_container_width=True,
                )
            else:
                st.button("📥 최신 ml_pred.json 다운로드", disabled=True, use_container_width=True)

    # 저장·복구 경로 분리 및 Streamlit Cloud 운영 진단
    with st.container(border=True):
        st.markdown("#### 3. 누적 데이터 · 체크포인트 · 결과물 경로 분리 및 복구 상태")
        state_src = st.session_state.get("state_source", "empty")
        src_desc_map = {
            "primary": "저장소 체크포인트 (`data/.ml_train_state.json`) 정상 로드",
            "fallback": "세션 임시 체크포인트 폴백 로드",
            "session_memory": "현재 세션 메모리 상태 유지",
            "recovered_ml_pred": "초기화 감지 → `public/ml_pred.json` 스냅샷에서 체크포인트 자동 복원 완료",
            "empty": "초기 상태 (아직 학습 이력 없음)",
        }
        st.caption(f"체크포인트 복구 상태: **{src_desc_map.get(state_src, state_src)}**")

        path_rows = [
            {
                "구분": "누적 실측 원본 폴더",
                "경로": "data/calib_csv/ (+ 2번 탭 업로드 파일)",
                "성격": "영구(GitHub) + 세션 병합",
                "현재 상태": f"파일 {snapshot.get('file_count', 0)}개 · 병합 {snapshot.get('merged_rows', 0)}행 · 유효 {cur_obs}건",
            },
            {
                "구분": "누적 기상·계획 폴더",
                "경로": "data/weather/ · data/plan/",
                "성격": "영구(GitHub) 자동 탐색",
                "현재 상태": f"기상={snapshot.get('weather_file') or '-'} · 계획={snapshot.get('plan_file') or '-'}",
            },
            {
                "구분": "학습 체크포인트 · 이력",
                "경로": "data/.ml_train_state.json",
                "성격": "지문·이력 저장(미존재 시 ml_pred.json 복원)",
                "현재 상태": f"지문 `{str(train_state.get('last_fingerprint') or '-')[:12]}` · 이력 {len(train_state.get('history') or [])}건",
            },
            {
                "구분": "모델 레지스트리 · 기준선 CSV",
                "경로": "yield_model_registry.json · cold_start_standards.csv",
                "성격": "하이퍼파라미터·피처 순서·st_ 1:1 기준선 분리",
                "현재 상태": f"레지스트리={'연동' if DEFAULT_REGISTRY_FILE.is_file() else '기본'} · 기준선={'연동' if DEFAULT_STANDARDS_CSV.is_file() else '기본'}",
            },
            {
                "구분": "예측 결과 JSON",
                "경로": "public/ml_pred.json (+ 세션 workdir)",
                "성격": "1번 시뮬레이터 자동 연동 산출물 (schema 4.8.1)",
                "현재 상태": f"생성 시각={last_trained_at}",
            },
        ]
        st.dataframe(pd.DataFrame(path_rows), use_container_width=True, hide_index=True)

    # 최근 자동학습/수동학습 실행 이력
    with st.container(border=True):
        st.markdown("#### 4. 최근 학습 실행 이력")
        history_rows = train_state.get("history") or []
        if not history_rows:
            st.info("아직 기록된 자동·수동 학습 실행 이력이 없습니다. 실측 데이터가 누적되어 조건을 충족하거나 2번 탭에서 수동 학습을 실행하면 이력이 누적됩니다.")
        else:
            hist_table = []
            for h in history_rows:
                hist_table.append({
                    "실행 시각": h.get("timestamp", "-"),
                    "구분": h.get("mode", "-"),
                    "결과": h.get("status", "-"),
                    "선택 모델": h.get("model", "-"),
                    "트리거 사유": h.get("trigger_reason", "-"),
                    "파일 수": h.get("file_count", 0),
                    "유효 실측": f"{h.get('valid_obs_rows', 0)}건",
                    "증감": f"{int(h.get('delta_obs', 0)):+d}건",
                    "학습 샘플": f"{h.get('train_samples', 0)}건",
                    "MAE (kg/㎡)": f"{h['mae']:.4f}" if isinstance(h.get("mae"), (int, float)) else "-",
                    "RMSE (kg/㎡)": f"{h['rmse']:.4f}" if isinstance(h.get("rmse"), (int, float)) else "-",
                })
            st.dataframe(pd.DataFrame(hist_table), use_container_width=True, hide_index=True)
