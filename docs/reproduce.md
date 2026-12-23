# 실험 재현

저장소 최상위 폴더에서 실행한다. [데이터셋과 분할](datasets.md)에는 실제 사용한 조건 수와 평가 기준이 있다. 입력과 생성 결과는 로컬에서 관리한다. 기존 출력 경로에 다시 실행하면 결과를 갱신하거나 기존 기록과의 일치 여부를 검사하는 단계가 있으므로 새 실험은 별도 작업 폴더에서 시작하는 편이 좋다.

## 1. 환경

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.12 -m venv .venv-geometry
.venv-geometry/bin/python -m pip install -r hot3d_preprocess/requirements.txt python-fcl==0.7.0.11

export CONTACTNET_PYTHON="$PWD/.venv/bin/python"
export HOT3D_PYTHON="$PWD/.venv-geometry/bin/python"
export ARCTIC_PYTHON="$HOT3D_PYTHON"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/test.sh core
```

기본 테스트 중 처리한 데이터나 이전 실험이 필요한 검사는 해당 파일이 있을 때 실행된다. 학습 환경은 PyTorch 2.10.0, NumPy 2.2.6, SciPy 1.18.0을 사용했다. CUDA 환경에서는 장비와 호환되는 PyTorch 빌드를 준비한다. 전처리는 libigl과 trimesh를 별도 환경에서 사용한다.

## 2. HOT3D

[HOT3D-Clips](https://huggingface.co/datasets/bop-benchmark/hot3d)에서 사용 권한이 있는 학습 자료를 다음 위치에 둔다.

```text
datasets/hot3d/
  clip_splits.json
  object_models/obj_*.glb
  train_aria/clip-*.tar
  train_quest3/clip-*.tar
```

`resume_quest3.sh`는 Hugging Face CLI로 Quest 3 학습 클립만 이어받는 보조 명령이다. 전체 데이터 준비에는 Aria와 물체 모델, 분할 정보도 필요하다.

```bash
bash run_hot3d.sh
S2L_DRY_RUN=1 bash scripts/hot3d.sh all
```

두 번째 명령은 설정을 출력한다. 아래는 실제 학습 순서다. [실험 스크립트](../scripts/hot3d.sh)는 모든 단계에서 동일한 참가자와 물체 분할을 적용한다. 여러 모델은 순서대로 학습한다. CPU의 후보 생성 작업 수는 `S2L_WORKERS`로 조절한다.

```bash
bash scripts/hot3d.sh encoder
bash scripts/hot3d.sh bimanual
bash scripts/hot3d.sh mixed
bash scripts/hot3d.sh region
```

| 단계 | 핵심 작업 | `runs/hot3d_study/` 아래 주요 출력 |
|---|---|---|
| encoder | 가린 접촉 패치 복원 | `encoder/pretrain.best.pt` |
| bimanual | 양손 후보 생성, 품질 예측, 물리 특징을 사용한 배정 학습 | `labels/`, `quality/`, `mined/`, `prn_stats/fit.best.pt` |
| mixed | 한 손 후보를 합치고 접촉 근처의 추가 후보를 검증 | `single_mix/`, `mixquality_axis/`, `region10/`, `region30/` |
| region | 두 반경에서 각각 세 시드로 학습 | `one_region30/fit.best.pt` 등 |

시드 3의 폴더에는 접미사가 없고 시드 17과 37에는 `_s17`과 `_s37`이 붙는다. [모델 설명](../contactnet/README.md)의 작은 예제와 실제 학습 분할을 구분한다. 고정된 실험의 조건 수를 검사하는 단계가 있어 일부 데이터만으로 연결을 확인할 때는 `bash check_network.sh`를 사용한다.

## 3. 자체 S1 시연과 파인튜닝

S1은 별도로 제공받은 시연과 부품 형상을 사용한다. 원본 디렉터리 구조를 유지한 다음 세 압축 파일이 필요하다.

```text
datasets/demos/
  demo_share_261127.zip
  demo_share_261127_assets.zip
  demo_share_261209.zip
```

[scale-aware-contact-transfer](https://github.com/overjs94/scale-aware-contact-transfer)의 `contact_transfer.robotiq`를 불러올 수 있고 2F-85 형상이 준비된 MuJoCo 환경을 사용한다. 접근 검사에 사용한 MuJoCo 버전은 4.0.0이다. Robotiq 기구 자료는 공통 메시 전처리에서 사용한다. S1 학습 프로필은 라운드팁 전용이다.

```bash
export S2L_DEMO_ROOT="$PWD/datasets/demos"
export CONTACT_TRANSFER="$PWD/../scale-aware-contact-transfer"
export MJ_PYTHON="$CONTACT_TRANSFER/.venv/bin/python"
export MUJOCO_GL=egl
"$MJ_PYTHON" -m robotiq_preprocess.native
bash scripts/s1.sh prepare
bash scripts/s1.sh labels
bash scripts/s1.sh first
bash scripts/s1.sh mine
bash scripts/s1.sh revised
```

`S2L_DRY_RUN=1`을 명령 앞에 붙이면 실행할 명령만 출력한다. S1 학습과 추가 후보 생성은 기본적으로 CUDA를 사용한다. CPU에서는 `export S2L_DEVICE=cpu`를 지정한다. 시연 세션과 데이터 수가 다른 경우 [분할 코드](../demo_transfer/s1_data.py)의 고정 설정과 검증 기준도 해당 실험에 맞게 검토해야 한다.

- `prepare`와 `labels`는 키프레임과 표면점을 정리하고 학습용 후보를 생성한다.
- `first`는 초기 파인튜닝을 수행한다. `mine`은 HOT3D에서 학습한 모델과 품질 예측기로 학습 세션에만 추가 후보를 만든다.
- `revised`는 후보 보강만 적용한 모델과 거리 계수도 조정한 모델을 학습하고 검증 기록으로 설정을 선택한다. `runs/demo_middle/s1_finetune/revised/choice.json`에서 선택 결과를 확인한다.

## 4. 기존 모델과의 비교 및 상판 출력

평가 코드는 비교에 사용한 모델과 입력, 후보 수를 맞추기 위해 이전 단계에서 생성한 기록을 검증한다. 새로 학습한 모델만으로 전체 비교를 실행하려면 아래 선행 기록도 같은 모델로 생성해야 한다.

1. [ConDexScale](https://github.com/IlkwonHong/ConDexScale) 비교에는 `CONDEX_ROOT`, `CONDEX_BRIDGE`, 기존 Shadow 체크포인트와 접촉 캐시가 필요하다. [비교 실험 순서](../demo_transfer/README.md)에 따라 원본 자료를 준비한다.
2. `s1_eval`은 `runs/demo_middle/condex/` 안의 `fixed/verified.jsonl`과 `clear/verified.jsonl`, `architecture/fixed-one_region*.jsonl`, `clear/regional.jsonl`과 `clear/s17.jsonl`, `clear/s37.jsonl` 및 각각의 검증 메타데이터를 읽는다. [기준 모델 계산](../demo_transfer/architecture.py)과 [비교 코드](../demo_transfer/s1_eval.py)를 참고한다.
3. `s1_force`는 같은 초기 힘과 방향에서 기존 제어 실험을 재검증한다. [가압 실험](../demo_transfer/preload_testbed.py)의 기록이 필요하다.

```bash
bash scripts/s1.sh evaluate
bash scripts/s1.sh force
bash scripts/s1.sh top
```

`runs/demo_middle/s1_finetune/top_contacts/top-viewer.html`을 열면 상판에서 파인튜닝 전후의 접촉점을 확인할 수 있다. `points.csv`는 물체 좌표계의 위치와 담당 손 부위, `motions.csv`는 같은 손 부위를 맡은 접점 사이의 이동거리다. `by-condition.csv`와 `summary.csv`에서 조건별 결과와 평균을 볼 수 있다. 네트워크 첫 후보와 정적 ρ로 선택한 후보, 기본 표면과 접근 가능 표면을 각각 구분한다.

추가로 Node.js에서 Playwright를 불러올 수 있고 Chrome이 설치돼 있으면 `node scripts/render_top.cjs`로 비교 그림과 PDF를 생성할 수 있다. `CHROME_PATH`로 브라우저 경로를 지정할 수 있다. 파일은 시연의 위치와 형상을 포함하므로 로컬에서 관리한다.

## 5. 다른 실험과 전체 검사

- [ARCTIC 전처리](../arctic_preprocess/README.md)는 `ARCTIC_ROOT` 아래의 `arctic_data/data`와 `body_models/mano`를 사용한다. 기본값은 `datasets/arctic`이다. 관절 물체 학습은 [네트워크 안내](../contactnet/README.md)를 따른다.
- [Robotiq 전처리](../robotiq_preprocess/README.md)는 기구 형상과 접근 방향을 검사해 두 패드 후보를 만든다. 그리퍼 혼합 실험을 실행할 때 준비한다.
- `bash scripts/test.sh all`은 위 세 Python 환경에서 네트워크, 전처리와 MuJoCo 검사를 차례로 실행한다. 로컬에 처리된 자료가 있으면 조건 수와 저장된 힘 계산 결과도 대조한다.

## 6. 그리퍼 접점과 영상

[혼합 도구 학습](../contactnet/README.md)과 [시연 변환](../demo_transfer/README.md)을 마치고, 시연별 모델 예측과 도구 형상이 준비된 환경에서 실행한다. [그림 생성 코드](../scripts/render_gripper.cjs)는 `enriched/predictions.jsonl`의 검증 기록, 실물 하중 재채점 자료, `figures/contact-viewer.html`에 들어 있는 기구 형상을 대조한다. Node.js에서 `esbuild`, `three`, `playwright`를 불러올 수 있어야 한다.

```bash
export NODE_PATH="$CONTACT_TRANSFER/web/node_modules"
"$CONTACTNET_PYTHON" -m demo_transfer.verify enriched
"$CONTACTNET_PYTHON" -m demo_transfer.gravity enriched
"$CONTACTNET_PYTHON" -m demo_transfer.webdata
node scripts/render_gripper.cjs
```

결과는 `runs/demo_middle/s1_finetune/top_contacts/K03-gripper.png`에 저장된다. 같은 키프레임의 라운드팁 결과와 나란히 보기 위한 경로다. 그리퍼 예측에는 S1 파인튜닝 가중치를 사용하지 않는다. 위쪽 그림은 상판을 위에서 본 투영이고, 아래쪽 그림은 양쪽 패드가 닿은 서로 다른 높이를 보여 준다. 접점 간격은 메시 위의 두 점으로 계산한다.

외력 시험 영상은 별도 `axis8` 실험이다. `runs/demo_middle/mujoco/`의 `match/K06_axis8_standard`, `match/K04_axis8_standard`, `tip_norm/K06_9.75`, `tip_norm/K04_9.75`에 시뮬레이션 장면과 궤적이 있으면 [영상 생성기](../demo_transfer/mj_movie.py)에 `--kind weight`를 지정해 `weight-comparison.mp4`를 생성할 수 있다. 이 사례는 한 방향 시험이며 전 방향 성공률을 나타내지 않는다.

시뮬레이션 기록이 모두 준비된 경우 `python -m demo_transfer.gripper_points`로 상판의 점별 좌표를 저장할 수 있다. `gripper-points.csv`에는 혼합 도구 모델이 예측한 66개 조건의 패드와 팁 접점 296개가 들어간다. 이 파일은 원본의 반복 프레임을 포함한다. `gripper-video-points.csv`에는 K06과 K04 영상의 네 시뮬레이션에서 사용한 접점과 측정 결과가 들어간다. 한 시험의 접점 5개에는 동일한 변위와 통과 여부가 반복된다.
