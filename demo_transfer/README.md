# 우리 시연의 대표 접촉점 추론과 검증

저장소 최상위 폴더에서 실행한다. 아래 `runs/` 경로는 각 단계를 실행한 뒤 로컬에 생기는 결과를 가리킨다.

[자체 시연의 학습과 평가](../docs/reproduce.md)에서 `s1_data.py`, `s1_fit.py`, `s1_eval.py`, `s1_force.py`의 실행 순서와 선행 자료를 설명한다. [세션 분할](../docs/datasets.md)에서 사용한 시연을 확인할 수 있다.

`round_capture.py`는 시연 학습 전의 파이프라인 비교 장면을 재검증하고 `round_movie.py`가 영상을 만든다.

## 데이터의 흐름

1. `meshes.py`와 `prepare.py`가 `datasets/demos`에 있는 두 시연 묶음에서 부품 메쉬와 분할된 키프레임, 접촉 기록을 연결한다. `processed/demo_middle/index.json`에 원본과 변환 결과를 보관한다. 부품에 투영한 접촉을 사용하며 양손 슬롯은 각각 엄지, 검지, 중지, 약지, 소지, 손바닥 순이다.
2. `scenes.py`가 물체별 표면점과 현재 손 접촉을 구성한다. S1은 자유 강체 하나씩, S2는 경첩으로 연결된 두 링크를 함께 사용한다. `poses.py`가 실물 크기의 2F-85에서 가능한 후보를 만들고 `dense.py`가 상판의 손 주변 표면점을 늘린 별도 입력을 준비한다.
3. `infer.py`의 `PATHS`가 모델과 평가기를 고정한다. `verify.py`는 예측을 다시 읽어 파티션, 표면, 접촉 위치, 그리퍼 패드 자세와 LP 점수를 검사한다. `refocus.py`는 첫 예측을 보존한 채 후보 선택에 거리 조건을 적용한다.
4. `gravity.py`가 실물 질량과 무게중심으로 하중을 바꾼다. `x1_infer.py`는 하중이 바뀐 입력을 별도 실험으로 추론한다. `mj_scene.py`와 `mj_run.py`가 장면과 가상 말단장치를 만들고 `mj_replay.py`가 저장된 제어와 자세를 대조한다.
5. `condex_*.py`는 원본과 비교 가능한 조건을 별도로 분리한다. 두 모델의 후보를 저장한 뒤 별도 과정에서 물리 채점한다. 아래 원본 비교 실험은 PPP·PPPP가 중심이다.

## 실행 환경

다음은 로컬에 설치된 환경을 그대로 사용하는 Bash 예시다. 전체 실험을 재실행할 때 기존 기록을 보존하려면 결과 폴더의 복사본을 먼저 만든다. 수치가 바뀌면 시뮬레이션 파일도 갱신해야 한다. 일부 단계는 기존 해시나 설정이 다르면 중단한다. `commands.txt`와 `logs/`에는 준비 단계의 시도와 재시도도 기록된다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl
geom="${HOT3D_PYTHON:-$PWD/.venv-geometry/bin/python}"
net="${CONTACTNET_PYTHON:-$PWD/.venv/bin/python}"
export S2L_DEMO_ROOT="${S2L_DEMO_ROOT:-$PWD/datasets/demos}"
export CONTACT_TRANSFER="${CONTACT_TRANSFER:-$PWD/../scale-aware-contact-transfer}"
mj="${MJ_PYTHON:-$CONTACT_TRANSFER/.venv/bin/python}"
export NODE_PATH="${NODE_PATH:-$CONTACT_TRANSFER/web/node_modules}"
export CONDEX_ROOT="${CONDEX_ROOT:-$PWD/../ConDexScale}"
export CONDEX_BRIDGE="${CONDEX_BRIDGE:-$PWD/../RobotExperiments/learning}"
```

`CONDEX_ROOT`에 batch 커밋 `570a90999d29e53417b231e90699d203770130c2`가 있고 Shadow 체크포인트와 접촉 캐시가 있어야 한다. `condex_original.py`는 Git에서 해당 소스만 임시 디렉터리로 읽는다. 원본 저장소를 체크아웃하거나 수정하지 않는다. 가중치와 입력 변환 파일의 SHA-256이 맞아야 하며, 두 모델 모두 학습 파라미터 전체가 일치해야 로드한다.

### 저장된 결과 검사

```bash
"$net" -m unittest demo_transfer.test_condex demo_transfer.test_demo
"$mj" -m unittest demo_transfer.test_mj
"$mj" -m demo_transfer.condex_recheck
node demo_transfer/snapshot.cjs compare check
```

`condex_recheck`는 미리 생성한 상판 전수조사 자료를 독립적인 힘 평형식으로 대조한다. `snapshot.cjs`는 로컬 Chrome의 소프트웨어 WebGL로 화면 크기와 실제 조작을 검사한다.

### S1 원본 비교를 재현하는 핵심 순서

기본 입력과 공개 데이터 학습 모델이 이미 있는 환경을 가정한다. 아래 명령들은 네트워크 파라미터를 갱신하지 않는다.

```bash
"$geom" -m demo_transfer.condex_input
"$geom" -m demo_transfer.condex_clear --pool
"$mj" -m demo_transfer.condex_clear

"$net" -m demo_transfer.condex_predict
"$net" -m demo_transfer.condex_reference
"$net" -m demo_transfer.condex_eval
"$mj" -m demo_transfer.condex_mujoco

for surface in --adaptive --clear-surface
do
  "$net" -m demo_transfer.condex_predict "$surface"
  "$net" -m demo_transfer.condex_eval "$surface"
  "$mj" -m demo_transfer.condex_mujoco "$surface" --methods original tro tro_net2 original_lp tro_lp
done
"$net" -m demo_transfer.condex_metric
"$net" -m demo_transfer.condex_metric --surface clear
"$net" -m demo_transfer.condex_deployed
"$net" -m demo_transfer.condex_deployed --clear-surface
"$mj" -m demo_transfer.condex_mujoco --source runtime --methods original tro original_lp tro_lp --name runtime --capture
```

배포 방식의 개선 파이프라인 후보는 `runs/demo_middle/round/`에서 읽는다. 그리퍼 변환은 `condex_gripper`로 별도 생성한다. 다음 두 비교는 각각 기본 표면과 접근 검사 후 표면에서 같은 절차를 사용한다. `--capture`에 키프레임 번호를 비워 두면 전체 통계만 저장한다.

```bash
for mode in fixed clear
do
  flags=()
  if [ "$mode" = clear ]
  then
    flags=(--clear-surface)
  fi
  "$net" -m demo_transfer.condex_matched "${flags[@]}"
  "$mj" -m demo_transfer.condex_mujoco "${flags[@]}" --source matched --methods original tro original_lp tro_lp --name matched --capture
  "$net" -m demo_transfer.condex_near --surface "$mode" --only-predict --export
  "$mj" -m demo_transfer.condex_mujoco "${flags[@]}" --source near --methods original tro original_lp tro_lp --name near --capture
  "$mj" -m demo_transfer.condex_pool --surface "$mode"
  "$net" -m demo_transfer.condex_near --surface "$mode" --reuse
  "$net" -m demo_transfer.condex_load "${flags[@]}"
  "$mj" -m demo_transfer.condex_mujoco "${flags[@]}" --source x1rank --methods original tro --name x1rank --capture
done
```

`condex_near`는 공통 샘플 중 8개를 고르면서 10 mm 이내 조합에 0, 2 또는 8개 자리를 우선 배정한다. `--export`에서는 0개와 2개 설정의 각 8개 조합에만 LP를 적용해 시뮬레이션 입력을 만든다. `condex_pool`은 그와 독립적으로 128개 전수 검사 결과를 만들고 `--reuse`가 같은 번호들의 점수와 거리를 대조한다. 일반 추론은 `contactnet predict`의 `--quality`에 평가기 경로를 주고 `--reserve-near 2 --distance-limit-mm 10` 옵션을 추가한다. 기존 `best_feasible_index`는 전체 최대값이고 `best_near_feasible_index`는 가까운 후보 중 최대값이다. 지지할 수 있는 가까운 후보가 없으면 후자는 null이다. 공통 샘플 실험과 일반 추론은 배정과 후보 생성 절차가 다르다.

### 검증셋과 물리적 가능성 검사

```bash
"$geom" -m demo_transfer.condex_hot3d
"$net" -m demo_transfer.condex_hot3d --evaluate
"$net" -m demo_transfer.condex_dexonomy --prepare
"$net" -m demo_transfer.condex_dexonomy --generate
"$net" -m demo_transfer.condex_dexonomy --evaluate
"$mj" -m demo_transfer.condex_capacity
"$mj" -m demo_transfer.condex_oracle
"$mj" -m demo_transfer.condex_recheck
"$mj" -m demo_transfer.condex_dense_check
"$mj" -m demo_transfer.condex_dense_check --seconds 300 --tag gravity-support --resume-from gravity-integer
```

`condex_capacity`는 연속 마찰원뿔에서 가능한 지지력의 상한을 계산한다. 상한이 중량보다 작으면 해당 표면점 집합에서 불가능하다. 상한이 커도 해가 존재한다고 단정할 수 없다. `condex_oracle`은 상판 10 mm 이내에 있는 점을 3개 또는 4개 골라 기본과 접근 검사 표면에서 모두 검사한다. `condex_dense_check`는 이산 점 선택과 손 부위 대응을 정수 제약으로 풀고 발견한 조합을 다시 검증한다. 이 과정에서 얻은 결과는 모델 선택과 학습에서 제외한다.

### 집계와 뷰어

모든 실험 기록이 있는 작업 폴더에서 다음 명령으로 표와 그림을 다시 만들 수 있다. 방향별 외력 실험, 시간 간격, 그리퍼, 영상용 궤적을 새로 얻는 개별 명령은 `runs/demo_middle/condex/commands.txt`에 있다. 기본 표면과 접근 검사 표면의 방향별 기록이 있어야 전체 보고서가 완성된다.

```bash
"$mj" -m demo_transfer.condex_tables
"$mj" -m demo_transfer.condex_tradeoff
"$mj" -m demo_transfer.condex_pairs
"$net" -m demo_transfer.webdata --compare
node demo_transfer/snapshot.cjs compare
"$mj" -m demo_transfer.condex_figures
"$mj" -m demo_transfer.mj_web --compare
```

계산에 쓰는 외력 벡터는 `[모멘트, 힘]`으로 쌓는다. MuJoCo의 `xfrc_applied`에는 `[힘, 모멘트]` 순서로 넣는다. 관측 접촉 위치와 물체·세계 좌표는 미터, 사람이 읽는 오차 열은 mm다. `contactnet/pilot.json`의 과제 하중과 힘 벡터를 실제 측정 힘으로 해석하지 않는다.
### 한 팁의 위치와 외력 실험

`fixed`와 `clear`에 `verified.jsonl`, `free/results.jsonl`과 각각의 요약 파일이 있는 상태에서 다음과 같이 실행한다. `clear`가 팁 접근 검사 표면이다. 장면 2개 × 접촉 조합 12개 × 외력 21개와 여섯 장면의 시간 간격 검사를 실행한다.

```bash
"$net" -m demo_transfer.architecture_mj --surface clear
"$mj" -m demo_transfer.condex_mujoco --source steps --name stage5 --methods focused closure ahead focused_lp closure_lp ahead_lp --capture --clear-surface
"$mj" -m demo_transfer.one_tip 6
"$mj" -m demo_transfer.one_tip 31
"$mj" -m demo_transfer.one_tip_summary
"$mj" -m unittest demo_transfer.test_one_tip
"$mj" -m demo_transfer.one_tip_movie
"$mj" -m demo_transfer.one_tip_web
node demo_transfer/one_tip_test.cjs
```

`one-tip/K*/grid.jsonl`에 전체 판정과 궤적 지문, `levels.csv`에 각 위치의 통과 외력이 있다. `.npz`의 `states`는 시간 s, 질량중심 변위 mm, 회전 °, 당시 외력 N, 네 팁 수직력 N, 물체 원점 m, 물체의 wxyz 쿼터니언, 질량중심 m, 팁 네 개 중심 m 순이다. 위치는 초기 물체 원점 부근으로 평행이동한 세계 좌표다.
### 대표점 학습과 초기 힘에 따른 동적 확인

공통 교사 생성, 시드별 첫 학습과 평가는 `runs/hot3d_study/conditional/protocol.md`에 있다. 아래 명령은 기존 6에포크 실험이 세 시드에서 모두 끝난 경우의 연장과 검증 예시다. `conditional_extend`는 기존 실험에서 읽어 새 폴더에만 저장한다. 이미 24회 실험을 마쳤다면 연장과 학습을 건너뛴다.

```bash
"$net" -m demo_transfer.conditional_extend --epochs 24
for seed in 3 17 37
do
    run="seed${seed}_e24"
    "$net" -m demo_transfer.conditional_fit --run "$run" --seed "$seed" --epochs 24 --resume
    "$net" -m demo_transfer.conditional_eval --run "$run" --device cuda --datasets val fixed clear
    "$net" -m demo_transfer.conditional_mj --run "$run" --data clear
    "$mj" -m demo_transfer.condex_mujoco --source "paired_$run" --name "paired_$run" --methods original focused ahead original_lp focused_lp ahead_lp --capture --clear-surface
    for axis in px nx py ny pz nz
    do
        "$mj" -m demo_transfer.preload_testbed "paired_$run" --axis "$axis"
    done
done
"$mj" -m demo_transfer.conditional_report --runs seed3_e24 seed17_e24 seed37_e24 --report longer
"$mj" -m demo_transfer.direction_report --runs paired_seed3_e24 paired_seed17_e24 paired_seed37_e24 --name directions24
```

시연의 근접 후보 검사는 같은 모델을 사용한다. `distance_report --export near`는 선택한 후보를 LP로 다시 검사한 후 `clear/distance_실행명_near.jsonl`을 쓴다. 재생 단계에서 파일 이름은 `.jsonl`을 제외하고 지정한다. 배포 모델의 방법 이름은 `original_lp prn_stats_lp one_rho_lp`다. 재학습 모델은 `original_lp focused_lp ahead_lp`다.

```bash
for run in frozen seed3_e24 seed17_e24 seed37_e24
do
    "$net" -m demo_transfer.distance_beam --run "$run" --device cuda
done
"$net" -m demo_transfer.distance_report
"$net" -m demo_transfer.distance_report --export near
"$mj" -m demo_transfer.preload_examples
"$mj" -m demo_transfer.preload_movie
"$net" -m unittest demo_transfer.test_conditional demo_transfer.test_distance contactnet.test_axis_decoder
"$mj" -m unittest demo_transfer.test_preload
"$mj" -m demo_transfer.night_figures
```

`preload_testbed`에서 `px`를 먼저 계산해 고정된 힘 계획을 보존하고, `preload_report`와 `direction_report`에서 조건별 지문과 물리 입력의 일치를 확인한다. `paired_frozen`의 시간 간격 확인은 같은 방법 목록에 `--dt 0.00025`를 추가한다. 중력 지지용 초기 힘은 시뮬레이션 외력의 방향을 입력받지 않는다. 전체 결과와 한계는 `runs/demo_middle/condex/night-results.md`에 있다.
### 추가 실험과 재생

`runs/demo_middle/condex/network-comparison.md`에서 전체 모델과 동일 그룹 실험을 나눠 읽을 수 있다. 다음 명령은 프로젝트 루트에서 실행한다. 각 도구가 입력 지문과 조건 수를 검사한다. 학습 명령은 새 결과 이름을 요구하므로 기존 결과를 재집계하려면 해당 단계를 건너뛴다.

```bash
"$net" -m demo_transfer.architecture_table --extra one_rho:one_rho_both one_axis:one_axis_both one_axis_metric:one_axis_metric_both --name axes
"$mj" -m demo_transfer.direction_report --runs free adapted axes --name full_axes
"$net" -m demo_transfer.mechanics_report --dynamic
"$net" -m demo_transfer.sample_report
for split in val fixed
do
  "$net" -m demo_transfer.sample_rescore --dataset "$split"
done
"$mj" -m demo_transfer.force_traces deployed original3 ahead3 axis3 original17 ahead17 axis17 original37 ahead37 axis37
"$mj" -m demo_transfer.force_view
node demo_transfer/force_view_test.cjs
```
새 정답을 만든 실험은 학습 시퀀스에서만 전처리한다. `refine_teacher`는 기존 생성 파일을 확인하고 빠진 인덱스부터 이어서 계산한다. 셸에서 다음 명령은 워커 번호 순서대로 실행한다. 실제 실험에서는 각 워커를 동시에 실행했다.

```bash
for rank in 0 1 2 3 4 5
do
  "$net" -m demo_transfer.refine_teacher --workers 6 --rank "$rank"
done
"$net" -m demo_transfer.refine_teacher --workers 6 --join
for seed in 3 17 37
do
  run="seed${seed}_refined"
  "$net" -m demo_transfer.conditional_fit --run "$run" --seed "$seed" --family matched --refined --epochs 24
  "$net" -m demo_transfer.conditional_eval --run "$run" --device cuda --datasets val fixed clear
  "$net" -m demo_transfer.conditional_mj --run "$run" --data clear
  "$mj" -m demo_transfer.condex_mujoco --source "paired_$run" --name "paired_$run" --methods original ahead axis original_lp ahead_lp axis_lp --capture --clear-surface
done
"$mj" -m demo_transfer.refined_report --dynamic
```
