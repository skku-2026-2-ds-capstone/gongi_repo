# 공.이. 분석 코드 (서울 전세보증 사고 위험지역 특성 분석)

서울 25개 구의 HUG 전세보증 사고율과 법정동 임차권등기명령 비율을 국토교통부 연립다세대 실거래 피처로 설명 · 예측한다. 최종 보고서의 모든 숫자는 `outputs/`의 CSV에서 나온다.

## 폴더 구조

```
src/
  config.py          기간 · 시차 · 임계값 · 경로 · 구 코드 (모든 스크립트가 여기서만 가져온다)
  collect/           자료 수집과 외부 자료 정리
    collect_molit.py   국토교통부 실거래 API 수집 → data/raw/
    prep_hug.py        HUG 사고현황 엑셀 → data/external/hug_target*.csv
    prep_registry.py   임차권등기명령 엑셀 → data/external/lease_order_dong.csv
    prep_population.py 행안부 구별 청년 인구 비율 → data/external/population.csv
  prepare/           정제와 피처
    clean.py           정제 규칙 R1~R8 → data/interim/
    features.py        구 피처, 구×반기 패널, 변수 사전 → data/processed/
  rq2_gu/            RQ2 구 단위 (n = 25, 사전 등록 판정)
    baseline.py        M0 교차검증 · 순열검정
    models.py          M0 · M1 · M2 × 선형 · 랜덤 포레스트 · GBM, 쌍체 bootstrap
    sensitivity.py     고위험 기준선 민감도, 구 하나씩 빼기, RQ2 판정(--rq2-only)
    temporal.py        2024 입력 → 2026 사고율 시점 외 검증
  rq2_dong/          RQ2 법정동 단위 (동 144개, 대리 타깃)
    dong.py            사다리 재검정, 작년 값, 조기 경보, 구 고정효과, 빌라 동, 작은 표본 동, 분할 파일
  rq1/               RQ1 4개 구 비교와 6 대 6 확장
    rq1.py
data/external/       커밋된 타깃 · 보조 자료 (아래 표)
outputs/             분석 결과 CSV (파일 이름 접두어로 구분)
tests/make_synthetic.py  실데이터 없이 코드를 점검하는 합성 자료
```

`outputs/` 파일은 접두어로 분석을 구분한다. 보고서가 `outputs/dong_splits.csv` 같은 경로를 직접 적고 있어 하위 폴더로 나누지 않았다.

| 접두어 | 분석 | 만드는 스크립트 |
|---|---|---|
| `cleaning_log`, `missing_report`, `feature_dictionary` | 정제 · 피처 | `prepare/` |
| `baseline_*`, `model_*`, `sensitivity_*`, `district_ranking`, `rq2_judgment` | RQ2 구 단위 | `rq2_gu/` |
| `temporal_*`, `accident_rate_change` | 구 단위 시점 외 검증 | `rq2_gu/temporal.py` |
| `dong_*` | RQ2 동 단위 · 추가 분석, 분할 파일(`dong_splits.csv`), 동별 예측(`dong_oof.csv`) | `rq2_dong/dong.py` |
| `rq1_*` | RQ1 | `rq1/rq1.py` |

## 준비

1. Python 3.13.9에서 패키지 설치: `pip install -r requirements.txt`. 버전은 보고서 숫자를 만든 환경으로 고정했다. pandas 3.x나 scikit-learn 1.10 같은 다른 버전에서는 경고가 나거나 숫자가 조금 달라질 수 있다.
2. 공공데이터포털(data.go.kr)에서 국토교통부 실거래가 API(연립다세대, 아파트, 오피스텔, 단독다가구 각각의 매매 · 전월세)를 **활용신청**하고, 마이페이지의 **Decoding 키**를 복사한다. 연립다세대는 15126467(매매), 15126473(전월세)이다.
3. 프로젝트 루트에 `.env` 파일을 만들고 한 줄만 적는다. `config.py`가 자동으로 읽는다. `.env`는 GitHub에 올리지 않는다.
   ```
   API_KEY=발급받은_디코딩_키
   ```

### 저장소에 이미 들어 있는 자료 (다시 받지 않아도 됨)

`data/external/`에 타깃과 보조 자료가 커밋되어 있으므로, 실거래 원자료만 새로 받으면 된다.

| 파일 | 내용 | 만드는 스크립트 (원본이 있을 때만) |
|---|---|---|
| `hug_target.csv`, `hug_target_2026.csv` | HUG 구별 사고율 2025.06~08, 2026.06~08 | `collect/prep_hug.py` (HUG 엑셀 필요) |
| `lease_order/**/*.xls` | 등기정보광장 임차권등기명령 법정동×월 엑셀 원본 (2016.01~2026.09) | 직접 내려받음 |
| `lease_order_dong.csv` | 위 엑셀을 정리한 동×월 건수 | `collect/prep_registry.py` |
| `lease_order_gu_api.csv` | 같은 통계의 Open API 구 합계 (엑셀 대조용) | `collect/prep_registry.py --api` (`OPEN_API_KEY` 필요) |
| `population.csv` | 행안부 구별 청년 인구 비율 (보조 피처) | `collect/prep_population.py` (API 키 필요) |

### 재현 범위

- **보고서의 숫자**: 모두 커밋된 `outputs/*.csv`에 있다. 보고서 · 포스터 · 발표 자료를 만드는 코드는 이 저장소에 두지 않았다.
- **분석 전체**: 실거래 원자료를 아래 1)의 범위로 받은 뒤 2)~5)를 순서대로 돌리면 `outputs/*.csv`가 다시 만들어진다. 2026-12-20에 이 저장소를 새로 클론하고, `requirements.txt` 고정 버전의 pip 가상환경(Windows, Python 3.13.9)에서 같은 원자료로 전체를 돌려 커밋된 산출물과 비교했다. 모든 CSV의 값이 같았다. 다만 다음 두 가지는 다를 수 있다.
  - 부동소수점 끝자리(1e-15 수준)
  - `district_ranking.csv`, `temporal_predictions.csv`, `accident_rate_change.csv`에서 값이 같은 행끼리의 순서
- **빌라 동 보조 5겹**: 처음에는 `GroupKFold(5)`로 나눴는데, 동 수가 같은 구의 순서가 numpy 빌드(conda MKL과 pip)마다 달라 겹 배정이 바뀌었다. 그래서 보고서 결과를 만든 구 배정을 `rq2_dong/dong.py`의 `VILLA_FOLDS`에 고정했다. 이 배정은 `outputs/dong_splits.csv`의 `villa_gkf5_fold`와 같다.
- **원자료를 새로 받을 때의 차이**: 실거래 API는 조회 시점의 자료를 돌려준다. 뒤늦은 신고나 해제 신고가 반영되면 건수가 조금 달라질 수 있다. 이 프로젝트의 원자료는 2026년 10월에 받았다. 정제 후 건수는 `outputs/cleaning_log.csv`, 보고서 표 1 · 표 2와 비교하면 된다.
- **난수**: 모든 재표본(bootstrap, 순열, 랜덤 포레스트 · GBM)은 seed 42와 그 오프셋으로 고정했다.

## 실행 순서

Windows PowerShell 기준. 각 줄을 프로젝트 루트에서 실행한다. 출력 한글이 깨지면 먼저 `$env:PYTHONIOENCODING="utf-8"`. macOS/Linux bash에서는 같은 명령을 그대로 쓰고 `export PYTHONIOENCODING=utf-8`로 바꾼다. 원자료가 있으면 2)~5) 전체는 일반 노트북에서 약 1시간 걸린다(`models.py` 약 17분, `dong.py` 기본 약 9분).

```powershell
# 1) 수집 (구×월 호출, 이미 받은 월은 건너뜀). 아래가 이 프로젝트에서 받은 범위 전부다
#    연립다세대: 25개 구 2020.01~2024.12, 4개 구(RQ1)는 2016.01~2019.12 추가
python src/collect/collect_molit.py --kind trade --all-gu --start 2020-01 --end 2024-12
python src/collect/collect_molit.py --kind rent  --all-gu --start 2020-01 --end 2024-12
python src/collect/collect_molit.py --kind trade --gu 강서구 중랑구 은평구 동작구 --start 2016-01 --end 2019-12
python src/collect/collect_molit.py --kind rent  --gu 강서구 중랑구 은평구 동작구 --start 2016-01 --end 2019-12
#    아파트 · 오피스텔: 동 대리 타깃의 분모(전세)와 유형별 비교. 전월세 2020.01~2024.12, 매매 2020.01~2023.12
python src/collect/collect_molit.py --type apt  --kind rent  --all-gu --start 2020-01 --end 2024-12
python src/collect/collect_molit.py --type offi --kind rent  --all-gu --start 2020-01 --end 2024-12
python src/collect/collect_molit.py --type apt  --kind trade --all-gu --start 2020-01 --end 2023-12
python src/collect/collect_molit.py --type offi --kind trade --all-gu --start 2020-01 --end 2023-12
#    단독다가구: 구별 전세 중 빌라 비중(jeonse_share_*)의 분모
python src/collect/collect_molit.py --type sh   --kind rent  --all-gu --start 2020-01 --end 2023-12
python src/collect/collect_molit.py --type sh   --kind trade --all-gu --start 2020-01 --end 2023-12

# 2) 정제 → 피처
python src/prepare/clean.py
python src/prepare/features.py

# 3) RQ2 구 단위 (n = 25)
python src/rq2_gu/baseline.py --m0 jr_cell jr_cell_apt jr_cell_offi jr_cell_all jr_cell+youth_share
python src/rq2_gu/models.py
python src/rq2_gu/sensitivity.py --n-perm 300   # 커밋된 결과는 순열 300회 (기본값 200)
python src/rq2_gu/sensitivity.py --rq2-only
python src/rq2_gu/temporal.py

# 4) RQ2 동 단위 (임차권등기명령 대리 타깃)
python src/collect/prep_registry.py             # 커밋된 엑셀 → lease_order_dong.csv
python src/rq2_dong/dong.py                     # 사다리 재검정 · 작년 값 · 시점 외. 빠른 점검은 --skip-judge
python src/rq2_dong/dong.py --early-warning     # 조기 경보: 2021 입력 · 2022 작년 값 → 2023 비율
python src/rq2_dong/dong.py --early-warning-sens  # 조기 경보 민감도: 공통 동, 작년 6건 이상 동
python src/rq2_dong/dong.py --villa-counts      # 빌라 비중 50% 이상 동의 구별 개수
python src/rq2_dong/dong.py --fixed-effects     # 구 고정효과 설명 모형
python src/rq2_dong/dong.py --villa             # 빌라 비중 50% 이상 동 56개 사다리
python src/rq2_dong/dong.py --ew-threshold      # 작년 신청 3 · 6 · 10건 기준 민감도
python src/rq2_dong/dong.py --write-splits      # 동별 교차검증 분할 파일
python src/rq2_dong/dong.py --small-sample      # 작은 표본 동 민감도 (사후 참고)

# 5) RQ1
python src/rq1/rq1.py
python src/rq1/rq1.py --six                     # HUG 상위 6 vs 하위 6(동률 포함 7) 구
```

HUG 엑셀(`data/hug_target.xlsx`)이나 인구 API 키가 있을 때만 `collect/prep_hug.py`, `collect/prep_population.py`로 커밋된 CSV를 다시 만들 수 있다.

## 설정과 누수 가드

- 기간 · 시차 · 임계값 · 정제 파라미터는 전부 `src/config.py` 한 곳에서만 바꾼다.
- 입력 창(~2023.12) 밖 계약이 피처에 섞이거나 피처 창이 타깃 시작(2025.06) 이후면 코드가 멈춘다.
- 변수 사전(`outputs/feature_dictionary.csv`)은 `prepare/features.py`의 `FEATURE_DICT`에서 만들어진다. 고칠 때는 CSV가 아니라 `FEATURE_DICT`를 고친다.

## 합성 데이터 점검 (실데이터 없이 코드만 확인)

```powershell
$env:GONGI_DATA_ROOT="$env:TEMP\gongi_synth"; python tests/make_synthetic.py
python src/prepare/clean.py; python src/prepare/features.py; python src/rq2_gu/baseline.py --n-perm 200
Remove-Item Env:GONGI_DATA_ROOT     # 끝나면 실데이터 경로로 복귀
```
