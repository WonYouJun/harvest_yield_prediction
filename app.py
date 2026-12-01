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

ROOT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT_DIR / "train_export_ml.py"
SIMULATOR_HTML = ROOT_DIR / "public" / "simulator.html"
REPO_CALIB_DIR = ROOT_DIR / "data" / "calib_csv"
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
    """ml_pred.json 구조가 유효한지 안전하게 검증"""
    if not isinstance(data, dict):
        return None
    preds = data.get("predictions")
    if not isinstance(preds, list) or len(preds) == 0:
        return None
    valid_points = 0
    for row in preds:
        if not isinstance(row, dict):
            continue
        w_val = row.get("week", row.get("week_no"))
        y_val = row.get("y_pred", row.get("pred", row.get("yield")))
        try:
            if w_val is not None and y_val is not None and float(w_val) >= 1 and float(y_val) == float(y_val):
                valid_points += 1
        except (TypeError, ValueError):
            continue
    return data if valid_points > 0 else None


def build_ml_meta_from_payload(payload: Dict[str, Any], source_label: str, updated_at: Optional[str] = None) -> Dict[str, Any]:
    files_used = payload.get("calib_files_used") or []
    preds = payload.get("predictions") or []
    return {
        "source_label": source_label,
        "updated_at": updated_at or str(payload.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "zone": str(payload.get("zone") or "-"),
        "model": str(payload.get("model") or "RandomForestRegressor"),
        "pred_weeks": len(preds),
        "train_samples": payload.get("train_samples", payload.get("matched_obs_weeks", 0)),
        "files_used": [str(f) for f in files_used],
        "mae": payload.get("mae"),
        "rmse": payload.get("rmse"),
        "matching_summary": payload.get("matching_summary") or {},
        "features": payload.get("features") or [],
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
                        "origin": "저장소 기본 파일",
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


def run_training_subprocess(
    calib_dir: Path,
    out_json_path: Path,
    min_weeks: int,
    zone_opt: str,
    base_week_opt: int,
    plan_file: Optional[Any],
    weather_file: Optional[Any],
) -> Tuple[bool, str, str, Optional[Dict[str, Any]]]:
    """train_export_ml.py를 서브프로세스로 실행하고 로그 및 결과 JSON을 반환"""
    aux_dir = Path(st.session_state["session_work_dir"]) / "aux_inputs"
    aux_dir.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--calib-dir",
        str(calib_dir),
        "--min-weeks",
        str(int(min_weeks)),
        "--output",
        str(out_json_path),
    ]
    if zone_opt.strip():
        cmd.extend(["--zone", zone_opt.strip()])
    if base_week_opt > 0:
        cmd.extend(["--base-week", str(int(base_week_opt))])

    if plan_file is not None:
        plan_name = sanitize_filename(plan_file.name)
        plan_path = aux_dir / plan_name
        plan_path.write_bytes(plan_file.getvalue())
        if plan_name.lower().endswith(".csv"):
            cmd.extend(["--masterplan-csv", str(plan_path)])
        else:
            cmd.extend(["--plan", str(plan_path)])

    if weather_file is not None:
        w_path = aux_dir / sanitize_filename(weather_file.name)
        w_path.write_bytes(weather_file.getvalue())
        cmd.extend(["--weather-csv", str(w_path)])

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

tab_sim, tab_train = st.tabs(["1. 생리보정 수확량 시뮬레이터", "2. 업로드 데이터 ML 학습"])

# ------------------------------------------------------------------------------
# TAB 1 (기본 탭): public/simulator.html 임베드 및 최신 ml_pred.json 자동 반영
# ------------------------------------------------------------------------------
with tab_sim:
    payload_cur, ml_meta = resolve_active_ml_state()
    if payload_cur is not None:
        files_used = ml_meta.get("files_used") or []
        files_summary = f" · 파일 {len(files_used)}개" if files_used else ""
        mae_v = ml_meta.get("mae")
        mae_summary = f" · MAE={mae_v:.3f}" if isinstance(mae_v, (int, float)) else ""
        st.success(
            f"✅ 현재 반영된 ML 예측 결과: **{ml_meta.get('source_label', 'ML 학습')}** "
            f"(생성: {ml_meta.get('updated_at', '-')} · 구역: {ml_meta.get('zone', '-')} · "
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
# TAB 2: 다중 CSV/엑셀 업로드 · 학습 설정/계획/실적 1·2·3단계 구조 · ML 학습 실행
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
    st.caption("공통 연결 키: `date(YYYY-MM-DD)` · `year` · `month` · `iso_week` · `week_no` · `zone_id` 기준으로 기상·계획·실적 데이터를 자동 정규화·매칭합니다.")

    # 1. 학습 설정
    with st.container(border=True):
        st.markdown("#### 1. 학습 설정")
        opt1, opt2, opt3 = st.columns(3)
        with opt1:
            min_weeks = st.number_input(
                "최소 학습 실측 샘플 수 (--min-weeks)",
                min_value=1,
                max_value=52,
                value=4,
                step=1,
                help="업로드된 실측 데이터 합계가 이 수보다 적으면 학습이 중단됩니다.",
            )
        with opt2:
            zone_opt = st.text_input(
                "대상 구역/작기 지정 (선택, --zone)",
                value="",
                placeholder="비워두면 자동 선택 (예: Zone_A)",
            )
        with opt3:
            base_week_opt = st.number_input(
                "학습 기준 마지막 주차 (--base-week, 0=자동)",
                min_value=0,
                max_value=104,
                value=0,
                step=1,
            )

        weather_upload = st.file_uploader(
            "기상 관측 CSV (기상청 ASOS / Open-Meteo)",
            type=["csv"],
            accept_multiple_files=False,
            key="tab2_weather_upload",
            help="외부 일사량/기온 보정이 필요할 때 선택적으로 업로드하세요.",
        )

    # 2. 계획 파일 업로드
    with st.container(border=True):
        st.markdown("#### 2. 계획 파일 업로드")
        plan_upload = st.file_uploader(
            "시뮬레이터 계획 (JSON 또는 마스터플랜 CSV)",
            type=["json", "csv"],
            accept_multiple_files=False,
            key="tab2_plan_upload",
            help="simulator.html에서 [계획 저장(JSON)] 또는 [마스터플랜 CSV 다운로드]로 저장한 파일이 있으면 함께 연결할 수 있습니다.",
        )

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
        st.caption("버튼을 누르면 목록의 모든 CSV/엑셀 파일을 병합·중복제거한 뒤 RandomForest 모델로 학습하여 `ml_pred.json`을 생성하고 1번 시뮬레이터 탭에 자동 반영합니다.")

    if run_clicked:
        with st.spinner("실측 파일 병합 및 머신러닝(RandomForest) 학습 실행 중..."):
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
            )
            st.session_state["last_run_cmd"] = cmd_str
            st.session_state["last_run_log"] = log_text
            if ok and payload is not None:
                trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state["ml_pred_payload"] = payload
                st.session_state["ml_pred_meta"] = build_ml_meta_from_payload(
                    payload, "수동 ML 학습", updated_at=trained_at
                )
                st.session_state["last_run_error"] = ""
                st.session_state["just_trained_ok"] = True
                # 1번 시뮬레이터 탭(tab_sim)이 최신 ml_pred_payload로 즉시 재렌더링되도록 재실행
                st.rerun()
            else:
                st.session_state["last_run_error"] = log_text
                st.session_state["just_trained_ok"] = False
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
    if isinstance(payload_cur, dict) and payload_cur.get("predictions"):
        st.subheader("📊 ML 학습 결과 요약 (ml_pred.json)")
        files_used = payload_cur.get("calib_files_used") or []
        preds = payload_cur.get("predictions") or []
        mae_v = payload_cur.get("mae")
        rmse_v = payload_cur.get("rmse")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("구역 / 작기", str(payload_cur.get("zone") or "-"))
        m2.metric("사용된 파일 수", f"{len(files_used)}개")
        m3.metric("학습 샘플 수", f"{payload_cur.get('train_samples', payload_cur.get('matched_obs_weeks', 0))}건")
        m4.metric("MAE (kg/㎡)", f"{mae_v:.4f}" if isinstance(mae_v, (int, float)) else "-")
        m5.metric("RMSE (kg/㎡)", f"{rmse_v:.4f}" if isinstance(rmse_v, (int, float)) else "-")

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
                ck = match_summary.get("common_keys") or ["date", "year", "month", "iso_week", "week_no", "zone_id"]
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
                model_feats = in_order.get("model_features") or payload_cur.get("features") or []
                var_rows = [
                    {"구분": "기상 입력 (Weather)", "변수 수": len(in_order.get("weather") or []), "표준 변수 순서": ", ".join(in_order.get("weather") or [])},
                    {"구분": "계획 입력 (Plan)", "변수 수": len(in_order.get("plan") or []), "표준 변수 순서": ", ".join(in_order.get("plan") or [])},
                    {"구분": "실적 입력 (Calib)", "변수 수": len(in_order.get("calib") or []), "표준 변수 순서": ", ".join(in_order.get("calib") or [])},
                    {"구분": "ML 모델 피처 (X)", "변수 수": len(model_feats), "표준 변수 순서": ", ".join(model_feats)},
                    {"구분": "ML 예측 타깃 (y)", "변수 수": 1, "표준 변수 순서": str(in_order.get("target") or "y_actual")},
                ]
                st.dataframe(pd.DataFrame(var_rows), use_container_width=True, hide_index=True)

        pred_df = pd.DataFrame(preds)
        chart_cols = [c for c in ("y_pred", "y_actual", "adj_kg") if c in pred_df.columns]
        if chart_cols and "week" in pred_df.columns:
            chart_df = pred_df.set_index("week")[chart_cols].rename(
                columns={"y_pred": "ML 예측 (y_pred)", "y_actual": "실측 (y_actual)", "adj_kg": "물리 생리보정 (adj_kg)"}
            )
            st.line_chart(chart_df, use_container_width=True)

        with st.expander("📑 주차별 예측 테이블 및 JSON 원문 보기", expanded=False):
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
            st.json(payload_cur)
