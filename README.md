# 공.이. 데이터 파이프라인 (수집 → 정제 → 피처 → M0)

## 처음 실행하는 팀원용 준비

1. Python 3.13.9에서 패키지 설치: `pip install -r requirements.txt`. 버전은 보고서 숫자를 만든 환경으로 고정했다. pandas 3.x나 scikit-learn 1.10 같은 다른 버전에서는 경고가 나거나 숫자가 조금 달라질 수 있다.
2. 공공데이터포털(data.go.kr)에서 국토교통부 실거래가 API(연립다세대, 아파트, 오피스텔, 단독다가구 각각의 매매·전월세)를 **활용신청**하고, 마이페이지의 **Decoding 키**를 복사한다. 연립다세대는 15126467(매매), 15126473(전월세)이다.
3. 프로젝트 루트에 `.env` 파일을 만들고 한 줄만 적는다. `config.py`가 자동으로 읽는다.
   ```
   API_KEY=발급받은_디코딩_키
   ```
   `.env`는 GitHub에 올리지 않는다 (`.gitignore`에 `.env`, `data/` 추가).

### 저장소에 이미 들어 있는 자료 (다시 받지 않아도 됨)

`data/external/`에 타깃과 보조 자료가 커밋되어 있으므로, 실거래 원자료만 새로 받으면 된다.

| 파일 | 내용 | 만드는 스크립트 (원본이 있을 때만) |
|---|---|---|
| `hug_target.csv`, `hug_target_2026.csv` | HUG 구별 사고율 2025.06~08, 2026.06~08 | `prep_hug.py` (HUG 엑셀 필요) |
| `lease_order/**/*.xls` | 등기정보광장 임차권등기명령 법정동×월 엑셀 원본 (2016.01~2026.09) | 직접 내려받음 |
| `lease_order_dong.csv` | 위 엑셀을 정리한 동×월 건수 | `prep_registry.py` |
| `lease_order_gu_api.csv` | 같은 통계의 Open API 구 합계 (엑셀 대조용) | `prep_registry.py --api` (`OPEN_API_KEY` 필요) |
| `population.csv` | 행안부 구별 청년 인구 비율 (보조 피처) | `prep_population.py` (API 키 필요) |
| `events.csv` | 그림 1의 사건 · 제도 목록 | 직접 작성 |

### 재현 범위

- **보고서 · 포스터 · 발표의 숫자와 그림**: `outputs/*.csv`가 커밋되어 있어 `python src/make_figures.py`만으로 그림을 다시 만들 수 있다.
- **분석 전체**: 실거래 원자료를 아래 1)의 범위로 받은 뒤 2)~5)를 순서대로 돌리면 `outputs/*.csv`가 다시 만들어진다. 2026-12-20에 이 저장소를 새로 클론하고, `requirements.txt` 고정 버전의 pip 가상환경(Windows, Python 3.13.9)에서 같은 원자료로 전체를 돌려 커밋된 산출물과 비교했다. 모든 CSV의 값이 같았다. 다만 다음 세 가지는 다를 수 있다.
  - 부동소수점 끝자리(1e-15 수준)
  - `district_ranking.csv`, `temporal_predictions.csv`, `accident_rate_change.csv`에서 값이 같은 행끼리의 순서
  - 그림 PNG의 글자 안티에일리어싱. 내용은 같다.
- **빌라 동 보조 5겹**: 처음에는 `GroupKFold(5)`로 나눴는데, 동 수가 같은 구의 순서가 numpy 빌드(conda MKL과 pip)마다 달라 겹 배정이 바뀌었다. 그래서 보고서 결과를 만든 구 배정을 `dong.py`의 `VILLA_FOLDS`에 고정했다. 이 배정은 `outputs/dong_splits.csv`의 `villa_gkf5_fold`와 같다.
- **원자료를 새로 받을 때의 차이**: 실거래 API는 조회 시점의 자료를 돌려준다. 뒤늦은 신고나 해제 신고가 반영되면 건수가 조금 달라질 수 있다. 이 프로젝트의 원자료는 2026년 10월에 받았다. 정제 후 건수는 `outputs/cleaning_log.csv`, 보고서 표 1 · 표 2와 비교하면 된다.

수집을 건너뛰고 코드만 확인하려면 맨 아래 **합성 데이터 점검**을 쓴다. 원자료가 있으면 2)~5) 전체는 일반 노트북에서 약 1시간 걸린다(models.py 약 17분, dong.py 기본 약 9분).

## 실행 순서

Windows PowerShell 기준. 각 줄을 프로젝트 루트에서 실행한다. 출력 한글이 깨지면 먼저 `$env:PYTHONIOENCODING="utf-8"`.

```powershell
# 1) 수집 (구×월 호출, 이미 받은 월은 건너뜀). 아래가 이 프로젝트에서 받은 범위 전부다
#    연립다세대: 25개 구 2020.01~2024.12, 4개 구(RQ1)는 2016.01~2019.12 추가
python src/collect_molit.py --kind trade --all-gu --start 2020-01 --end 2024-12
python src/collect_molit.py --kind rent  --all-gu --start 2020-01 --end 2024-12
python src/collect_molit.py --kind trade --gu 강서구 중랑구 은평구 동작구 --start 2016-01 --end 2019-12
python src/collect_molit.py --kind rent  --gu 강서구 중랑구 은평구 동작구 --start 2016-01 --end 2019-12
#    아파트 · 오피스텔: 동 대리 타깃의 분모(전세)와 유형별 비교. 전월세 2020.01~2024.12, 매매 2020.01~2023.12
python src/collect_molit.py --type apt  --kind rent  --all-gu --start 2020-01 --end 2024-12
python src/collect_molit.py --type offi --kind rent  --all-gu --start 2020-01 --end 2024-12
python src/collect_molit.py --type apt  --kind trade --all-gu --start 2020-01 --end 2023-12
python src/collect_molit.py --type offi --kind trade --all-gu --start 2020-01 --end 2023-12
#    단독다가구: 구별 전세 중 빌라 비중(jeonse_share_*)의 분모
python src/collect_molit.py --type sh   --kind rent  --all-gu --start 2020-01 --end 2023-12
python src/collect_molit.py --type sh   --kind trade --all-gu --start 2020-01 --end 2023-12
#    공개시스템에서 받은 CSV는 data/raw/csv_export/ 에 넣으면 같이 읽힘 (파일명에 '매매' 또는 '전월세')

# 2) HUG 타깃: data/external/hug_target.csv 가 이미 있으므로 건너뛰어도 된다
#    (원본 엑셀이 있을 때만: data/hug_target.xlsx → python src/prep_hug.py)

# 3) 정제 → 피처 → 베이스라인
# python src/prep_population.py   # 청년 비율. data/external/population.csv 가 이미 있으면 건너뜀 (API 키 필요)
python src/clean.py
python src/features.py
python src/baseline.py --m0 jr_cell jr_cell_apt jr_cell_offi jr_cell_all jr_cell+youth_share
#    순열 1,000회라 몇 분 걸림. 인자 없이 돌리면 jr_cell만 계산한다. 빠른 점검은 --n-perm 200

# 4) 구 단위 모형 비교, 민감도, 시점 외 검증 (2024 입력 → 2026 사고율)
python src/models.py
python src/sensitivity.py --n-perm 300   # 커밋된 결과는 순열 300회 (기본값 200)
python src/sensitivity.py --rq2-only
# python src/prep_hug.py --xlsx data/hug_target_2026.xlsx --out hug_target_2026.csv  # 이미 커밋됨
python src/temporal.py

# 5) 법정동 단위 대리 타깃(임차권등기명령), RQ1 4개 구 비교, 그림
python src/prep_registry.py      # 커밋된 엑셀 → lease_order_dong.csv (xlrd 필요)
python src/dong.py                # 판정·순열에 몇 분. 빠른 점검은 --skip-judge
python src/dong.py --early-warning       # 조기 경보: 2021 입력·2022 작년 값 → 2023 비율
python src/dong.py --early-warning-sens  # 조기 경보 민감도: 두 시기 공통 동, 작년 신청 6건 이상 동
python src/dong.py --villa-counts        # 빌라 비중 50% 이상 동의 구별 개수
python src/dong.py --fixed-effects       # 구 고정효과 설명 모형 (동 144개)
python src/dong.py --villa               # 빌라 비중 50% 이상 동 56개 사다리
python src/dong.py --ew-threshold        # 작년 신청 3·6·10건 기준 민감도
python src/dong.py --write-splits        # 제출용 동별 교차검증 분할 파일
python src/dong.py --small-sample        # 작은 표본 동 민감도: 최소 계약 100·300건, 비율 완화 (사후 참고)
python src/rq1.py
python src/rq1.py --six            # HUG 상위 6 vs 하위 6 구 비교
python src/make_figures.py        # outputs/*.csv 에서만 그림을 그린다 → outputs/figures/ (fig7 = 자료 수집 흐름)
python src/make_poster.py         # A1 포스터 초안 → materials/poster/poster_draft.pdf (--sketch: A4)
python src/make_poster_pptx.py    # 같은 포스터를 편집 가능한 PowerPoint로 (A1 · A3)
```

모든 재표본(bootstrap, 순열, RF·GBM)은 seed 42로 고정한다 (`models.py`·`sensitivity.py`의 `SEED`, `baseline.py`·`temporal.py`의 `default_rng(42)`).

macOS/Linux bash에서는 같은 명령을 그대로 쓰고, 인코딩 설정만 `export PYTHONIOENCODING=utf-8`로 바꾼다.

| 단계 | 산출물 |
|---|---|
| 수집 | `data/raw/{trade,rent}/{LAWD_CD}_{YYYYMM}.csv`, `outputs/collect_log_*.csv` |
| 타깃 | `data/external/hug_target.csv` (gu, lawd_cd, accident_rate(%), accident_count, accident_amount(억원)) |
| 정제 | `data/interim/*_clean.csv`, `outputs/cleaning_log.csv`, `outputs/missing_report.csv` |
| 피처 | `data/processed/gu_features.csv`(25구), `gu_halfyear_panel.csv`(구×반기), `outputs/feature_dictionary.csv` |
| M0 | `outputs/baseline_results.csv`, `outputs/baseline_oof.csv` |

기간·시차·임계값·정제 파라미터는 전부 `src/config.py` 한 곳에서만 바꾼다.
누수 가드: 입력 창(~2023.12) 밖 계약이 피처에 섞이거나 피처 창이 타깃 시작(2025.06) 이후면 코드가 멈춘다.

변수 사전(`outputs/feature_dictionary.csv`)은 `features.py`의 `FEATURE_DICT`에서 만들어진다. 정의·단위·입력 창·방향 가설·근거·모형 역할·예측 시점에 알 수 있는지를 함께 적는다. 고칠 때는 CSV가 아니라 `FEATURE_DICT`를 고친다.

**합성 데이터 점검** (실데이터 없이 코드만 확인):
```powershell
$env:GONGI_DATA_ROOT="$env:TEMP\gongi_synth"; python tests/make_synthetic.py
python src/clean.py; python src/features.py; python src/baseline.py --n-perm 200
Remove-Item Env:GONGI_DATA_ROOT     # 끝나면 실데이터 경로로 복귀
```
