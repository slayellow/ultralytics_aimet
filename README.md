# ultralytics_aimet

Ultralytics YOLO 모델에 대한 [Qualcomm AIMET](https://github.com/quic/aimet) 양자화 파이프라인 Repository.

FP32 모델 측정 → 양자화 민감도 분석 → Mixed Precision 적용 → QAT(Quantization-Aware Training)까지의 전체 워크플로우를 제공합니다.

## 요구사항

- Python 3.10+
- PyTorch 2.x (CUDA)
- Ultralytics (`pip install ultralytics`)
- AIMET (`pip install aimet-torch`)

## 파일 구조

```
├── 1_measure_fp32_model.py         # FP32 Baseline 성능 측정
├── 2_analyze_quant_sensitivity.py  # QuantScheme × Bitwidth 민감도 분석
├── 3_apply_quant_analyzer.py       # AIMET QuantAnalyzer 레이어별 분석
├── 4_apply_mmp.py                  # Manual Mixed Precision 적용
├── 5_apply_qat.py                  # Quantization-Aware Training
├── aimet_friendly.py               # YOLO → AIMET 호환 모델 변환 유틸
├── aimet_utils.py                  # 공통 유틸 (디바이스, 캘리브레이션 등)
├── prune_core.py                   # 프루닝 유틸
├── configs/                        # MMP JSON 설정 등
├── scripts/                        # 데이터셋 yaml 등
└── results/                        # 실행 결과 출력
```

---

## 파이프라인 개요

```
1_measure_fp32_model.py     FP32 mAP50 측정 (baseline)
        ↓
2_analyze_quant_sensitivity.py   QuantScheme × BW × DataType 조합별 mAP50 비교
        ↓
3_apply_quant_analyzer.py   레이어별 양자화 민감도 심층 분석 (QuantAnalyzer)
        ↓
4_apply_mmp.py              민감한 레이어에 높은 bitwidth 배정 (Mixed Precision)
        ↓
5_apply_qat.py              양자화된 모델 Fine-tuning (QAT) → ONNX Export
```

---

## 스크립트 상세 설명

### 1. `1_measure_fp32_model.py` — FP32 Baseline 측정

FP32(원본) YOLO 모델의 mAP50을 측정하고, 모듈 구조를 출력합니다.
양자화 파이프라인의 기준점(baseline)이 됩니다.

**주요 흐름:**
1. YOLO 모델 로드
2. Validation 수행 → mAP50 출력
3. Leaf 모듈 목록 및 파라미터 수 출력 (AIMET ignore layers, pruning 대상 참조용)

**Arguments:**

| Argument | Type | Default | Required | Description |
|---|---|---|---|---|
| `--weights` | `str` | — | **Yes** | YOLO `.pt` 체크포인트 경로 |
| `--data` | `str` | `scripts/VisDrone_local.yaml` | No | 데이터셋 yaml 경로 |
| `--imgsz` | `int` | `640` | No | 입력 이미지 크기 |
| `--batch` | `int` | `4` | No | Validation 배치 사이즈 |
| `--device` | `str` | `0` | No | 디바이스 (`cpu`, `0`, `0,1`, ...) |

**실행 예시:**
```bash
python 1_measure_fp32_model.py --weights runs/best.pt --data scripts/VisDrone_local.yaml
```

---

### 2. `2_analyze_quant_sensitivity.py` — 양자화 민감도 분석

QuantScheme × Bitwidth × DataType 조합별로 양자화 성능(mAP50)을 비교합니다.
어떤 양자화 설정이 모델에 적합한지 한눈에 파악할 수 있습니다.

**주요 흐름:**
1. FP32 Baseline 평가
2. AIMET-compatible 모델 준비 → 선택적 BN Folding / CLE
3. Calibration DataLoader 구성
4. 민감도 분석 루프: 모든 `QuantScheme` × `output_bw` × `param_bw` × `DataType` 조합 순회
5. Summary 표 + CSV 저장 + matplotlib 시각화

**Arguments:**

| Argument | Type | Default | Required | Description |
|---|---|---|---|---|
| `--weights` | `str` | — | **Yes** | YOLO `.pt` 체크포인트 경로 |
| `--data` | `str` | `scripts/VisDrone_local.yaml` | No | 데이터셋 yaml 경로 |
| `--imgsz` | `int` | `640` | No | 입력 이미지 크기 |
| `--batch` | `int` | `4` | No | Validation 배치 사이즈 |
| `--device` | `str` | `0` | No | 디바이스 |
| `--calib-split` | `str` | `train` | No | 캘리브레이션 데이터 split |
| `--calib-batch` | `int` | `4` | No | 캘리브레이션 배치 사이즈 |
| `--calib-max-images` | `int` | `64` | No | 최대 캘리브레이션 이미지 수 |
| `--calib-batches` | `int` | `0` | No | `compute_encodings` 최대 배치 수 (0=전체) |
| `--use-bn-folding` | flag | `False` | No | Batch Norm Folding 적용 |
| `--use-cle` | flag | `False` | No | Cross Layer Equalization 적용 |
| `--quant-config` | `str` | `None` | No | AIMET QuantSim config 파일 또는 프리셋 (예: `htp_v73`) |
| `--output-dir` | `str` | `results/quant_sensitivity` | No | 결과 출력 디렉토리 (CSV, PNG) |

**실행 예시:**
```bash
python 2_analyze_quant_sensitivity.py --weights runs/best.pt --calib-max-images 128
```

**출력 파일:**
- `sensitivity_results.csv` — 조합별 mAP50 결과 테이블
- `sensitivity_map50.png` — 시각화 차트

---

### 3. `3_apply_quant_analyzer.py` — QuantAnalyzer 레이어별 분석

AIMET `QuantAnalyzer`를 사용하여 각 레이어별 양자화 민감도를 심층 분석합니다.
어떤 레이어가 양자화에 민감한지 파악하여, Mixed Precision 설정에 활용합니다.

**주요 흐름:**
1. FP32 Baseline 평가
2. AIMET-compatible 모델 준비 → BN Folding / CLE
3. Calibration + Unlabeled DataLoader 구성
4. `QuantAnalyzer.analyze()` 실행:
   - Weight / Activation 양자화 전체 민감도
   - 레이어별 enable/disable 분석
   - 레이어별 encoding min-max 범위
   - 레이어별 MSE loss
5. 결과 저장 (HTML 리포트 포함)

**Arguments:**

| Argument | Type | Default | Required | Description |
|---|---|---|---|---|
| `--weights` | `str` | — | **Yes** | YOLO `.pt` 체크포인트 경로 |
| `--data` | `str` | `scripts/VisDrone_local.yaml` | No | 데이터셋 yaml 경로 |
| `--imgsz` | `int` | `640` | No | 입력 이미지 크기 |
| `--batch` | `int` | `4` | No | Validation 배치 사이즈 |
| `--device` | `str` | `0` | No | 디바이스 |
| `--scheme` | `str` | `post_training_tf_enhanced` | No | 양자화 스킴 (`min_max`, `post_training_tf_enhanced`) |
| `--param-bw` | `int` | `8` | No | 파라미터(weight) 비트폭 |
| `--output-bw` | `int` | `8` | No | 출력(activation) 비트폭 |
| `--quant-config` | `str` | `None` | No | AIMET QuantSim config 파일/프리셋 |
| `--calib-split` | `str` | `train` | No | 캘리브레이션 데이터 split |
| `--calib-batch` | `int` | `4` | No | 캘리브레이션 배치 사이즈 |
| `--calib-max-images` | `int` | `64` | No | 최대 캘리브레이션 이미지 수 |
| `--use-bn-folding` | flag | `False` | No | Batch Norm Folding 적용 |
| `--use-cle` | flag | `False` | No | Cross Layer Equalization 적용 |
| `--output-dir` | `str` | `results/quant_analyzer` | No | 결과 출력 디렉토리 |

**실행 예시:**
```bash
python 3_apply_quant_analyzer.py --weights runs/best.pt --scheme post_training_tf_enhanced
```

> **참고:** 레이어별 enable/disable 분석은 시간이 매우 오래 걸릴 수 있습니다.

---

### 4. `4_apply_mmp.py` — Manual Mixed Precision 적용

JSON 설정 파일을 사용하여 레이어별로 다른 bitwidth를 지정하는 Manual Mixed Precision(MMP)을 적용합니다.
민감한 레이어에 높은 정밀도를, 나머지에 낮은 정밀도를 배정하여 성능-효율 균형을 잡습니다.

**주요 흐름:**
1. FP32 Baseline 평가
2. AIMET 모델 준비 → BN Folding / CLE
3. `QuantizationSimModel` 생성 → Baseline 양자화 평가
4. MMP JSON 적용 (레이어별 bitwidth 오버라이드) → 재평가
5. 선택적 ONNX + Encodings 내보내기
6. Summary JSON 저장

**Arguments:**

| Argument | Type | Default | Required | Description |
|---|---|---|---|---|
| `--weights` | `str` | — | **Yes** | YOLO `.pt` 체크포인트 경로 |
| `--data` | `str` | `scripts/VisDrone_local.yaml` | No | 데이터셋 yaml 경로 |
| `--imgsz` | `int` | `640` | No | 입력 이미지 크기 |
| `--batch` | `int` | `4` | No | Validation 배치 사이즈 |
| `--device` | `str` | `0` | No | 디바이스 |
| `--scheme` | `str` | `post_training_tf_enhanced` | No | 양자화 스킴 (`min_max`, `post_training_tf_enhanced`) |
| `--param-bw` | `int` | `8` | No | 기본 파라미터 비트폭 |
| `--output-bw` | `int` | `8` | No | 기본 출력 비트폭 |
| `--quant-config` | `str` | `None` | No | AIMET QuantSim config 프리셋 |
| `--mmp-config` | `str` | `None` | No | MMP JSON 설정 파일 경로. 미지정 시 baseline 양자화만 수행 |
| `--calib-split` | `str` | `train` | No | 캘리브레이션 데이터 split |
| `--calib-batch` | `int` | `4` | No | 캘리브레이션 배치 사이즈 |
| `--calib-max-images` | `int` | `64` | No | 최대 캘리브레이션 이미지 수 |
| `--calib-batches` | `int` | `0` | No | `compute_encodings` 최대 배치 수 (0=전체) |
| `--use-bn-folding` | flag | `False` | No | Batch Norm Folding 적용 |
| `--use-cle` | flag | `False` | No | Cross Layer Equalization 적용 |
| `--export` | flag | `False` | No | ONNX + Encodings 내보내기 |
| `--export-prefix` | `str` | `mmp_model` | No | Export 파일명 접두사 |
| `--output-dir` | `str` | `results/mmp` | No | 결과 출력 디렉토리 |

**MMP JSON 형식:**
```json
{
  "module_name.conv.weight": { "bitwidth": 16, "dtype": "int" },
  "module_name.output": { "bitwidth": 16, "dtype": "int" }
}
```

**실행 예시:**
```bash
python 4_apply_mmp.py --weights runs/best.pt --mmp-config configs/mmp_w16.json --export
```

---

### 5. `5_apply_qat.py` — Quantization-Aware Training

양자화 모델에 Fine-tuning을 수행하여 양자화로 인한 정확도 손실을 회복합니다.
전체 파이프라인의 최종 단계입니다.

**주요 흐름:**
1. FP32 Baseline 평가
2. AIMET 모델 준비 → BN Folding
3. `QuantizationSimModel` 생성 (QAT scheme)
4. Encodings 초기화: 기존 `.encodings` 로드 또는 캘리브레이션으로 생성
5. 선택적 MMP config 오버라이드
6. Pre-QAT Baseline 평가
7. Training DataLoader 구성
8. `v8DetectionLoss` + `AdamW` + `CosineAnnealingLR` 설정
9. QAT Training Loop (gradient accumulation, periodic eval, best checkpoint)
10. Best checkpoint → 최종 평가
11. 선택적 ONNX + Encodings 내보내기
12. Summary + History JSON 저장

**Arguments:**

| Argument | Type | Default | Required | Description |
|---|---|---|---|---|
| `--weights` | `str` | — | **Yes** | YOLO `.pt` 체크포인트 경로 |
| `--data` | `str` | `scripts/VisDrone_local.yaml` | No | 데이터셋 yaml 경로 |
| `--imgsz` | `int` | `640` | No | 입력 이미지 크기 |
| `--batch` | `int` | `4` | No | 학습 및 Validation 배치 사이즈 |
| `--device` | `str` | `0` | No | 디바이스 |
| `--scheme` | `str` | `training_range_learning_with_tf_enhanced_init` | No | QAT 양자화 스킴 |
| `--param-bw` | `int` | `8` | No | 기본 파라미터 비트폭 |
| `--output-bw` | `int` | `8` | No | 기본 출력 비트폭 |
| `--quant-config` | `str` | `None` | No | AIMET QuantSim config 프리셋 |
| `--encodings` | `str` | `None` | No | 기존 `_torch.encodings` 파일 경로 (MMP/PTQ export 결과). 지정 시 캘리브레이션 생략 |
| `--mmp-config` | `str` | `None` | No | MMP JSON 설정 파일. Encodings 로드 후 레이어별 bitwidth 오버라이드 |
| `--calib-split` | `str` | `train` | No | 캘리브레이션 데이터 split |
| `--calib-batch` | `int` | `4` | No | 캘리브레이션 배치 사이즈 |
| `--calib-max-images` | `int` | `64` | No | 최대 캘리브레이션 이미지 수 |
| `--calib-batches` | `int` | `0` | No | `compute_encodings` 최대 배치 수 (0=전체) |
| `--use-bn-folding` | flag | `False` | No | Batch Norm Folding 적용 |
| `--qat-epochs` | `int` | `10` | No | QAT Fine-tuning 에폭 수 |
| `--qat-lr` | `float` | `1e-5` | No | 학습률 |
| `--qat-weight-decay` | `float` | `0.0` | No | AdamW weight decay |
| `--grad-clip` | `float` | `10.0` | No | Gradient clipping max-norm (0=비활성) |
| `--train-split` | `str` | `train` | No | 학습 데이터 split |
| `--train-workers` | `int` | `4` | No | DataLoader workers (Windows에서는 `0` 권장) |
| `--eval-interval` | `int` | `1` | No | N 에폭마다 mAP50 평가 (0=건너뜀) |
| `--train-fraction` | `float` | `1.0` | No | 학습 데이터 사용 비율 (0.0~1.0, smoke test용) |
| `--export` | flag | `False` | No | ONNX + Encodings 내보내기 |
| `--export-prefix` | `str` | `qat_model` | No | Export 파일명 접두사 |
| `--output-dir` | `str` | `results/qat` | No | 결과 출력 디렉토리 |

**실행 예시:**
```bash
# Smoke test (빠른 검증)
python 5_apply_qat.py --weights runs/best.pt --qat-epochs 1 --train-fraction 0.05 --train-workers 0

# 본격 학습
python 5_apply_qat.py --weights runs/best.pt --qat-epochs 10 --qat-lr 5e-5 \
    --eval-interval 2 --train-workers 0 --export --output-dir results/qat_full

# MMP encodings 기반 QAT
python 5_apply_qat.py --weights runs/best.pt \
    --encodings results/mmp/export/mmp_model_torch.encodings \
    --mmp-config configs/mmp_w16.json --qat-epochs 10 --export
```

**출력 파일:**
- `qat_best.pt` — Best epoch의 QuantSim state_dict
- `qat_summary.json` — FP32/Pre-QAT/Post-QAT mAP50 등 핵심 메트릭
- `qat_history.json` — 에폭별 loss, lr, mAP50 기록
- `export/qat_model.onnx` — 양자화된 ONNX 모델
- `export/qat_model.encodings` — ONNX용 양자화 인코딩
- `export/qat_model_torch.encodings` — PyTorch용 양자화 인코딩

---

## 유틸리티 모듈

### `aimet_friendly.py` — YOLO → AIMET 호환 모델 변환

Ultralytics YOLO 모델의 내부 모듈(`C2f`, `C2PSA`, `A2C2f` 등)을 AIMET FX 트레이싱과 호환되는 형태로 교체합니다.

| 클래스/함수 | 설명 |
|---|---|
| `AimetCompatibleC2f` | `C2f` 대체. forward에서 동적 list/tuple unpacking 제거 |
| `AimetCompatibleC2PSA` | `C2PSA` 대체 |
| `AimetCompatibleA2C2f` | `A2C2f` 대체. generator/list proxy 패턴 제거 |
| `AimetDetectTraceWrapper` | Detect head의 `cv2`/`cv3`를 명시적 호출하여 고정 구조 logits 반환 |
| `build_aimet_compatible_detection_model()` | 체크포인트에서 AIMET-friendly 모델 생성 |
| `replace_modules_for_aimet()` | 모듈 트리 순회하며 호환 버전으로 교체 |

### `aimet_utils.py` — 공통 유틸리티

| 함수 | 설명 |
|---|---|
| `resolve_device(device)` | 문자열 → `torch.device` 변환 (auto 지원) |
| `build_calibration_loader()` | 캘리브레이션용 DataLoader 생성 |
| `make_forward_pass_callback()` | AIMET `compute_encodings()`용 forward pass 콜백 생성 |
| `load_image_paths_from_data_yaml()` | 데이터셋 yaml에서 이미지 경로 목록 로드 |

---

## 참고사항

- **Windows 환경**: DataLoader multiprocessing deadlock 방지를 위해 `--train-workers 0` 사용 권장
- **GPU 메모리**: RTX 4060 Laptop (8GB)에서 `batch=4`, `imgsz=640` 기준 정상 동작 확인
- **AIMET 호환**: `aimet-torch 2.24.0` (v2 API) 기준으로 작성됨
