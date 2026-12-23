# HOT3D와 ARCTIC 접촉 축약 네트워크

논문 v6.2 Fig. 2, Sec. III-A/B, III-E, V-A, Appendix A를 참고한 단일 강체 및 수동 회전축 물체 실험이다. 기존 ConDexScale의 패치 인코더와 조건부 앵커 예측 구조를 참고했다. 새 네트워크는 링크별 양손 12개 슬롯과 가변 파티션을 사용한다. 기존 6슬롯 가중치는 불러오지 않는다.

[데이터와 학습 단계](../docs/datasets.md)에서 표본 수와 검증 분할을 확인할 수 있다. [실험 재현](../docs/reproduce.md)은 전체 학습에 사용하는 설정을 설명한다. 아래 짧은 예제는 연결 점검용이며 실제 실험의 분할과 다르다.

## 실행

작업 디렉터리는 저장소 최상위 폴더다. `run_network.sh`는 현재 환경의 `python3`을 사용한다. 검증 환경은 Python 3.12, PyTorch 2.10.0+cu130, NumPy 2.2.6, SciPy 1.18.0이다. 다른 환경은 `CONTACTNET_PYTHON`을 지정한다. GPU가 없으면 CPU로 실행된다.

```bash
bash check_network.sh
```

네트워크 테스트 14개와 소규모 학습·검증을 실행하고 `runs/smoke_v2/`에 저장한다. 재실행하면 이 폴더의 실험용 결과를 갱신한다. 다운로드나 전처리를 시작하지 않는다. 기존 접촉 NPZ는 그대로 사용한다. 패치와 하중 입력 정의, 후보 난수, 모델 구조가 바뀌어 v1 교사 라벨과 가중치는 새로 생성해야 한다. 기존 `runs/smoke/`는 보존된다.

## 1. 지금 가능한 사전학습

```bash
bash run_network.sh pretrain --mode single --stride 5 --epochs 5 --batch 32 --out runs/encoder_v2
```

- `processed/hot3d`에서 실행 시점에 완성된 NPZ를 읽는다. 프레임 번호가 5의 배수인 관측을 사용한다. 키프레임 분할은 수행하지 않는다.
- 기본 `single`은 프레임 전체에서 접촉한 물체가 하나이며 그 물체에 한 손만 접촉한 경우다. `single-per-object`는 프레임의 다른 물체와 관계없이 한 손이 닿은 물체를 개별로 선택한다. `both`는 같은 물체에 양손이 접촉하는 행, `all`은 모든 접촉 행이다.
- 사전학습은 활성 부위가 최소 두 개인 관측에서 한 부위를 가린다. 이렇게 해야 현재의 접촉 기하를 하나 이상 볼 수 있다. 기존 조건을 비교 실험하려면 `--mode single-per-object --min-units 1`을 사용한다. 미니배치에서 연달아 같은 장면을 학습하는 현상을 줄이기 위해 기본 256개 관측을 버퍼에서 섞는다.
- 한 활성 부위의 위치·법선·접촉 수·분산과 패치 접촉 관계를 가린 뒤 실제 접촉 패치 분포를 교차 엔트로피로 복원한다. 손과 부위의 ID, 활성 여부, 앞선 두 프레임의 활성 여부·관측 상태는 유지한다. 이 사전학습 과제와 이력 길이는 구현 선택이다. `hit5`는 상위 패치 5개 중 하나 이상이 가려진 실제 접촉 영역에 들어간 비율이다.
- 기본 검증 참가자는 P0002, 검증 물체 번호는 4, 9, 14, 19, 24, 29다. 참가자와 물체가 모두 검증용인 행을 검증에, 둘 다 학습용인 행을 학습에 쓴다. 나머지 조합은 제외한다. 클립마다 같은 시퀀스의 분할이 일치하는지 검사한다. 이 설정은 예비 실험용이며 별도 과제 단위 분할은 아직 없다.
- `--val-people P0002 P0005 --val-objects 4 9 14`처럼 변경할 수 있다. 이후 단계에도 동일하게 적용한다. `--steps 100 --val-steps 20`은 에포크당 최대 배치 수를 제한한다. `--init`은 모델 가중치만 가져오고 옵티마이저를 새로 만든다.
- 출력은 `pretrain.pt`와 `pretrain.jsonl`이다. 체크포인트는 마지막 에포크 기준이며 로그는 누적된다. 다른 실험에는 새 `--out`을 사용한다.

## 2. ρ 교사와 PRN·CAN 예비 실험

아래 명령은 1단계 체크포인트를 사용한다. `pilot.json`은 물체 좌표계의 고정 하중을 가정한 연결 검증용 예시다. 실제 데이터의 질량·마찰·접촉력·로봇 사양을 측정한 값으로 해석하면 안 된다.

```bash
bash run_network.sh teacher --task contactnet/pilot.json --mode both --min-units 4 \
  --samples 128 --val-samples 32 --partitions 8 --trials 6 --out runs/pilot_v2/labels
bash run_network.sh fit --init runs/encoder_v2/pretrain.pt --labels runs/pilot_v2/labels \
  --epochs 5 --out runs/pilot_v2
bash run_network.sh predict --init runs/pilot_v2/fit.pt --task contactnet/pilot.json \
  --beam 4 --top 2 --samples 8 --min-units 4 --out runs/pilot_v2
```

`teacher`는 분할별 최대 관측 수와 클립당 기본 4개 행을 기준으로 탐색한다. 활성 슬롯 수가 충분한 경우 PPP와 PPPP를 각각 질의한다. `--min-units 4`를 주면 동일한 관측에서 3개와 4개를 비교할 수 있다. 동일 물체에서 활성 부위를 묶고 각 그룹의 최소 슬롯 번호 순으로 정렬한다. 가까운 그룹 병합과 무작위 병합을 섞고 관측 영역 근처의 표면점 조합을 탐색한다. 예측과 교사가 같은 파티션 후보 생성기를 쓰며 검증에 GT 앵커를 삽입하지 않는다.

`train.jsonl`과 `val.jsonl`의 첫 줄에 설정과 시드를 저장한다. 각 행은 출처, 프로필, 파티션, 앵커 인덱스 조합, 가능 여부와 ρ를 담는다. `rho=null`은 해당 조합으로 명목 하중을 지지할 수 없다는 뜻이고 `rho=0`은 명목 하중만 지지할 수 있다는 뜻이다. 제한된 탐색에서 해를 못 찾은 경우 다른 조합도 모두 불가능하다고 결론 내릴 수 없다. 학습 전에 원본 클립 식별자, 전처리 설정과 표면점 배열의 일치 여부를 확인한다.

`fit`은 프로필별 유효 파티션의 최대 ρ를 Q로 놓고 1+Q에 비례하는 목표 분포를 사용한다. CAN은 가능한 앵커 조합의 확률 합에 대한 음의 로그와, 조합별 1+ρ에 비례하는 교차 엔트로피를 절반씩 반영한다. 두 손실 모두 완전한 조합 단위로 계산하고 그룹 수로 나눈다. 유효한 0점도 학습에 포함한다. `--tuple-mix 0`은 기존 집합 손실, `--tuple-mix 1`은 품질 가중 교차 엔트로피만 적용한다. 보조 손실은 가능한 파티션의 log(1+Q) 회귀와 후보 집합에서 해를 찾았는지에 대한 이진 분류다. 두 보조 손실의 가중치는 각각 0.25다. 유효 조합이 없는 관측에는 분류 손실만 적용한다.

파티션별 난수는 시드, 클립, 행, 물체, 그룹 구성에서 독립적으로 결정한다. 탐색 예산을 늘려도 기존 파티션의 초기 앵커 후보를 유지한다. 모델을 비교할 때는 동일한 라벨 파일, 시드, `--top`, `--beam`을 사용한다. 사전학습 효과는 `fit`의 `--init` 유무로 비교한다.

### 검증 지표

- `val.teacher_partition_top_feasible`은 교사가 가능한 답을 찾은 관측 중, 모델이 1등으로 고른 파티션에 교사의 가능한 답이 있는 비율이다. `teacher_partition_regret`은 가장 좋은 파티션과 1등으로 고른 파티션의 교사 Q 차이다.
- `val.decoded`는 교사 앵커를 사용하지 않고 예측한 결과를 프로필별로 다시 LP에 넣어 계산한다. 교사가 실패한 관측도 분모에 포함한다. `top1_feasible_rate`는 첫 조합의 명목 하중 지지율, `beam_feasible_rate`는 빔 후보 중 하나라도 하중을 지지한 비율, `beam_positive_rate`는 양의 ρ를 얻은 비율이다. `mean_best_rho_if_feasible`은 가능한 조합을 찾은 관측에서만 계산하므로 지지율과 같이 비교한다.
- `predict`는 지도학습된 `fit.pt`를 사용한다. `pretrain.pt`만으로는 PRN·CAN이 학습되지 않아 예측 명령에서 거부한다.

`predict`는 교사 파일 없이 빔 탐색을 수행하고 반환된 후보에 대해 LP를 다시 푼다. `predictions.jsonl`에 정규화 해제된 물체 좌표계 위치(m), 바깥쪽 법선, 파티션, 물체 자세, 프로필, ρ와 가능 여부를 저장한다. `best_feasible_index`는 해당 프로필 후보 중 가능한 최대 ρ의 인덱스이며 없으면 null이다. 특정 관측은 `--clip train_aria/clip-001849.npz --row 242`로 지정한다. 행 번호는 NPZ 내부 프레임·물체 행 인덱스다.

## 구조와 물리 설정

- 표면점 평균 c와 최대 반경 r로 좌표를 (p−c)/r로 정규화한다. 네트워크에 입력하는 명목 하중과 ED 각 열의 모멘트는 (τ−c×f)/r로 변환한다. 실제 LP와 출력 좌표는 원래 물체 원점과 SI 단위를 유지한다.
- 패치 선택, 이웃, 보간, 접촉 배정 및 앵커 거리에는 정규화한 좌표에 0.10배 외향 법선을 붙인 6차원 거리 척도를 사용한다. 얇은 물체에서 반대쪽 표면을 고르는 오류를 줄이기 위한 실험값이다. `python3 contactnet/audit_geometry.py`로 가중치별 방향 일치와 공간 거리를 확인할 수 있다.
- P/G 조건은 그룹 MLP의 비선형 변환 앞에서 결합한다. G 그룹에 한해 각 후보 위치와 방향, 개구 폭, 축별 힘 한계, 해당 그룹까지 거리를 인코딩해 가중 평균한다.

- 2,048개 물체 표면점에서 128개 패치를 고른다. 12개 접촉 슬롯과 전역 토큰을 추가하고, 관측 접촉 관계·변위·거리·법선 내적을 어텐션 바이어스로 사용한다. 인코더의 폭은 256, 헤드는 8개, 레이어는 4개다. 비접촉 표면 패치도 유지한다.
- PRN은 그룹별 슬롯 특징의 합, 그룹 크기, 전역 문맥과 능력 조건을 사용한다. CAN은 가까운 패치 3개를 보간하고 이전 앵커와의 상대 기하를 누적한다. 접촉 영역 거리는 부드러운 선호도로 적용한다. 중복 점과 허용되지 않은 그리퍼 위치는 제외한다.
- `w_ext`는 물체 원점 기준 [모멘트(N·m), 힘(N)] 순서의 외부 렌치다. `ED`는 독립인 1~6개의 열을 가진 6×d 행렬이다. 모든 부호 조합 v에 대해 Wλᵥ = w_ext + ρEDv를 만족하는 공통 최대 ρ를 구한다. P는 물체가 도구에 가하는 반력, 외향 법선과 내접 8각 마찰 피라미드를 사용한다. 시범 설정은 μ=0.6, 법선 상한 10 N, 물체 −z 방향 하중 1 N, 3축 힘 교란 기준 1 N이다. 방향은 물체에 고정되며 월드 중력을 추정하지 않는다.
- 기본 `teacher`의 P는 점접촉, G는 식 (12)의 힘 전용 그리퍼 모형이다. 예를 들어 `profiles`에 `PGP`를 추가하려면 `sites`의 물체 번호 문자열에 검증된 후보 목록이 필요하다. 각 항목은 `point` 표면점 인덱스, `surface` 표면 지문, `rotation` 그리퍼에서 물체로 가는 3×3 회전, `aperture_m` 개구 폭, `force_limits_n` 축별 힘 상한 3개를 갖는다. 2F-85 실험은 아래 4절의 전용 모듈을 사용해 식 (11)의 양쪽 패드 힘을 구한다.
- 선택 입력 `desired_twist`는 각속도·선속도 순 6개 값, `phase`는 스칼라다. 현재 JSON 설정은 실행별로 고정된다. 실제 과제별 하중, 프레임별 동작·단계와 그리퍼 보정은 별도 입력이 필요하다. 연속 위치 최적화, 로봇 팔 배정과 궤적·시뮬레이션 검증은 이 코드의 범위 밖이다.
## 3. ARCTIC 양손 학습

[ARCTIC 전처리](../arctic_preprocess/README.md)를 마치고 실행한다. `--val-people s05 --val-objects`에서 물체 번호 목록은 비워 둔다. P1은 참가자 기준 분할이다. 시퀀스마다 양손이 한 링크에만 닿은 `arctic-single`과 두 링크에 닿은 `arctic-hinge`를 구분한다. `arctic-mixed`는 두 유형을 함께 쓰며 `--per-clip` 상한을 유형별로 적용한다. 물체의 두 링크를 한 그룹으로 묶거나 다른 링크에 대표점을 놓는 것을 금지한다.

아래는 기존 HOT3D 양손 모델에서 출발하는 재현 명령이다. 이미 결과가 있는 경로에 반복 실행할 경우 이전 로그와 가중치가 섞일 수 있으므로 새 실험에서는 출력 경로를 구분한다. `--from-hot3d`는 두 데이터셋 간 전이에만 사용한다. 실험별 실행 기록은 commands.txt (`runs/arctic_study/commands.txt`)에 있다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${CONTACTNET_PYTHON:-python3}"
ar=runs/arctic_study
bash run_network.sh teacher --data processed/arctic --val-people s05 --val-objects \
  --mode arctic-mixed --stride 5 --min-units 4 --samples 3000 --val-samples 400 \
  --per-clip 5 --task contactnet/arctic_pilot.json --partitions 8 --trials 6 \
  --workers 4 --seed 3 --out "$ar/labels"
"$py" -m contactnet.local_teacher --data processed/arctic --labels "$ar/labels" \
  --out "$ar/enriched" --workers 4 --keep 3 --draws 128 --seed 71
"$py" -m contactnet.check_arctic --labels "$ar/enriched"
"$py" -m contactnet.check_mining --source "$ar/labels" --target "$ar/enriched" \
  --data processed/arctic --stride 131
bash run_network.sh fit --data processed/arctic --val-people s05 --val-objects \
  --labels "$ar/enriched" --init runs/hot3d_study/ahead/fit.best.pt --from-hot3d \
  --seed 3 --tuple-mix 1 --tuple-power 4 --tuple-penalty 8 --epochs 6 \
  --lr 0.00003 --accumulate 8 --cache-inputs --beam 4 --top 2 --out "$ar/transfer"
```

### 3.1 검증과 개별 예측

```bash
"$py" -m contactnet.evaluate --data processed/arctic --init "$ar/transfer/fit.best.pt" \
  --out "$ar/transfer_eval"
"$py" -m contactnet.evaluate --data processed/hot3d --source-hot3d \
  --init "$ar/transfer/fit.best.pt" --out "$ar/transfer_hot3d"
bash run_network.sh predict --data processed/arctic --val-people s05 --val-objects \
  --init "$ar/transfer/fit.best.pt" --task contactnet/arctic_pilot.json \
  --mode arctic-mixed --min-units 4 --samples 8 --out "$ar/predictions"
```

`predict`의 `xyz_m`과 `outward_normal`은 두 링크가 동시에 접촉한 경우 링크 중심 두 곳의 중점을 원점으로 하고 본체의 축을 쓰는 공통 좌표계에 있다. `T_world_from_object`로 월드 좌표를 얻는다. `joint.transforms`는 각 링크의 중심 기준 로컬 좌표에서 이 공통 좌표로 가는 변환이다. `links`는 대표점별 소속 링크이며 0은 본체, 1은 이동 링크다. `joint`가 null이면 해당 링크의 중심 기준 좌표를 쓴다. `best_feasible_index`가 null이면 반환 후보 중 명목 하중을 지지하는 조합이 없다는 의미다.

### 3.2 평가기와 검증 예산

`--relational`은 CAN의 거리·법선·모멘트 입력을 추가한다. `--closure`는 마지막 점의 후보마다 근사 힘 분배를 계산한다. `--lookahead`는 남은 그룹을 관측 영역 근처의 점으로 임시 완성하여 그 전 단계에도 힘 분배 입력을 사용한다. ARCTIC 두 링크에서는 관절축 모멘트에 대한 보정이 추가된다. `--tuple-power`와 `--tuple-penalty`는 유효 조합의 교차 엔트로피 목표 비중 (1+ρ)^power exp(−penalty·d)를 조절한다. 사전학습과 양손 모델의 가중치 재사용 시 구조 옵션은 체크포인트에서 읽는다.

별도 조합 평가기는 `python -m contactnet.quality`에서 학습한다. ARCTIC의 `--features hinge`와 HOT3D의 `--features mechanics`는 서로 다른 입력과 태스크로 관리한다. 예측과 검증 단계에서 `--quality`를 넣으면 후보 순서를 변경한다. `--draws 128`은 순위를 정하기 전의 후보 생성을 늘린다. 선형계획을 호출하는 조합 수는 기존 빔의 크기 이내로 유지하지만 신경망 추론량은 늘어난다. 검증에서는 `--controls`로 같은 후보를 확률순과 단순 다변화로 고른 결과도 비교한다.

학습 없이 단위 테스트를 실행하려면 아래 명령을 사용한다.

```bash
"$py" -m unittest contactnet.test_network contactnet.test_quality contactnet.test_articulated
```
## 4. Robotiq 2F-85와 라운드팁 혼합

[전처리 안내](../robotiq_preprocess/README.md)를 마친 다음 사용한다. [실험 기록](../docs/datasets.md)과 실행 명령 (`runs/robotiq_study/commands.txt`)에 개발 분할 기준의 수치를 남긴다.

### 4.1 한 관측에서 예측하기

다음 명령은 ARCTIC 검증 관측 하나에서 2F-85와 라운드팁 2개 또는 3개로 이뤄진 후보를 만든다. 예시의 1130은 NPZ에 저장된 본체 행 번호이며 영상 프레임은 565다. 대상은 `processed/robotiq/frames/`에 등록된 관측이다. `--clip` 경로와 `--row`는 그 파일 각 행의 `key` 앞 두 항목이다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${CONTACTNET_PYTHON:-python3}"
gr=runs/robotiq_study
"$py" -m contactnet.pinch_predict --data arctic \
  --clip train_arctic/clip-s05--laptop_use_01.npz --row 1130 \
  --budget 80 --method local --out "$gr/examples/laptop_local.json"
```

- `--profiles GPP GPPP`가 기본이다. G는 첫 번째로 디코딩하고 P는 나머지 그룹 순서로 디코딩한다. 실제 시연 부위의 순서에서 어떤 그룹이 G인지 `assignment_in_slot_order`에 기록한다. 팔의 장비는 과제 중 고정한다. 이 코드는 접촉 부위에 그리퍼를 대응시키며 팔의 역기구학과 시간에 따른 대응을 풀지는 않는다.
- `--budget 80`은 기본 시뮬레이션, `--budget 10`은 소프트웨어 비교 조건이다. 후자에서 `--model "$gr/adaptive/mixed.best.pt" --redecode`를 사용하면 약한 힘 조건으로 후보 생성부터 다시 수행한다. 기본은 같은 후보 집합을 별도 평가기 출력과 힘 상한에 맞춰 선택한다.
- `--method beam`은 기본 빔만 쓴다. `rank`는 같은 빔의 순서만 바꾼다. `combined`는 추정 ρ가 높은 순서로 후보를 남기며, `local`은 모든 대표점이 대응 영역 10 mm 이내인 조합이 있으면 그 안에서 선택한다. 해당 조합이 없으면 최대 이탈이 가장 작은 값에서 1 mm 이내로 후보를 좁힌다. `balanced`는 기본 조건과 근접 조건에서 최대 4개씩 먼저 뽑고 중복을 제거한 후 남은 자리를 채운다.
- `step_local`, `step_combined`, `step_compact`는 64개 추가 후보로 시작해 상위 조합에서 한 그룹만 수정하는 64개 이웃을 평가한다. `step_compact`는 추정치 log(1+ρ)에서 평균 거리의 0.05배와 최대 거리의 0.015배를 뺀다. 단위는 mm다. `--generator regions`는 PRN과 CAN을 제외하고 시연 근처에서 후보를 뽑아 학습한 평가기에 넣는 대조군이다.
- `--checks 1`은 첫 후보만 물리 검증한다. 기본값은 8이며 후보를 고른 뒤에만 LP를 푼다. `profiles`의 각 결과에 `checked`와 `winner`를 기록한다. `no_eligible_site`는 유효한 그리퍼 자세가 없는 경우, `no_equilibrium`은 검사한 조합이 모두 평형을 만족하지 못한 경우다. 두 경우 모두 `pose`가 null이다. `supported`에는 ρ가 0인 명목 평형도 포함한다.
- `pose`는 슬롯별 분할, 디코딩 순서의 그룹별 슬롯, 그리퍼 장착 자세와 패드 좌표, 개구 폭, 라운드팁 위치 및 바깥쪽 법선을 포함한다. 길이는 m이고 자세는 4×4 동차변환이다. `link_ids_by_decoding_group`은 해당 관측 내부에서의 0 기반 링크 인덱스다. 단일 링크의 실제 부품은 `meta.object_uid`로 식별한다. 저장한 예측 (`runs/robotiq_study/examples/laptop_local.json`)을 참고한다.

### 4.2 훈련과 평가

아래 명령은 새 실험 폴더를 만들 때 쓰는 순서다. 이미 가중치가 있는 경우 4.1의 추론만 실행할 수 있다. 전이 출발점은 `runs/arctic_study/transfer/fit.best.pt`다.

```bash
"$py" -m contactnet.pinch_teacher --workers 5 --trials 5
"$py" -m contactnet.check_pinch --stride 59
"$py" -m contactnet.pinch_fit --epochs 5 --lr 0.00005 --accumulate 8 \
  --power 4 --penalty 8 --out "$gr/mixed"
"$py" -m contactnet.pinch_metrics --model "$gr/mixed/mixed.best.pt" \
  --equal --out "$gr/mixed_eval"
"$py" -m contactnet.pinch_limits --workers 5
"$py" -m contactnet.pinch_quality pack
"$py" -m contactnet.pinch_quality train --epochs 40 --out "$gr/quality"
"$py" -m contactnet.pinch_fit --epochs 4 --lr 0.00005 --accumulate 8 \
  --power 4 --penalty 20 --conditional --labels "$gr/dual" --out "$gr/adaptive"
"$py" -m contactnet.pinch_metrics --model "$gr/adaptive/mixed.best.pt" \
  --equal --out "$gr/adaptive_eval"
"$py" -m contactnet.pinch_rerank --model "$gr/mixed/mixed.best.pt" \
  --controls --keep-all --out "$gr/mixed_rank"
"$py" -m contactnet.pinch_rerank --regions-only --device cpu \
  --controls --keep-all --out "$gr/regions"
"$py" -m contactnet.pinch_refine --src "$gr/mixed_rank" --out "$gr/mixed_step"
"$py" -m contactnet.check_pinch_result "$gr/mixed_rank" "$gr/mixed_step"
"$py" -m unittest contactnet.test_network contactnet.test_quality \
  contactnet.test_articulated contactnet.test_pinch
```

### 4.3 훈련 조합 보강

기본 평가망으로 추가 계산할 훈련 조합을 제안한다. 조합마다 두 힘 조건의 LP를 풀어 그 결과를 훈련 정답에 넣는다. 원본을 유지하며 `--verify`에서 기존 훈련 행의 포함 여부와 검증 파일의 동일성을 확인한다. 일부 후보에서 양 조건의 LP를 다시 푼다. 같은 관측 수와 에포크 수로 생성기를 학습한다. 평가망은 조합 단위로 학습하므로 보강 후 에포크당 업데이트 수가 증가한다.

```bash
"$py" -m contactnet.pinch_mine --draws 192 --per-part 2 --seed 71
"$py" -m contactnet.pinch_mine --verify
"$py" -m contactnet.pinch_quality pack --labels "$gr/enriched" --features "$gr/features_enriched"
"$py" -m contactnet.pinch_fit --epochs 4 --lr 0.00005 --accumulate 8 \
  --power 4 --penalty 20 --conditional --labels "$gr/enriched" --no-cache --out "$gr/enriched_fit"
"$py" -m contactnet.pinch_quality train --epochs 40 --labels "$gr/enriched" \
  --features "$gr/features_enriched" --out "$gr/quality_enriched"
"$py" -m contactnet.pinch_metrics --model "$gr/enriched_fit/mixed.best.pt" \
  --equal --out "$gr/enriched_eval"
"$py" -m contactnet.pinch_refine --src "$gr/mixed_rank" --out "$gr/rescored_step" \
  --quality "$gr/quality_enriched/score.best.pt" --rescore
```

`--no-cache`는 입력을 매번 디스크에서 읽는다. `--rescore`는 저장한 초기 후보를 새 평가망으로 다시 채점하고 선택한 부모에서 이웃을 생성한다. `--refine 0`까지 지정하면 초기 후보만으로 평가망을 비교한다. `contactnet.compare_sequences`는 동일 장면의 성능 차이를 시퀀스 단위로 비교한다.

### 4.4 축 방향 모멘트와 목표 가중치

두 조건부 모델의 훈련 정답과 ρ 가중 지수를 맞추고, 한 모델에서 두 패드를 잇는 축과 관절축에 대한 모멘트 정보를 추가한다. 이 신호에 LP 결과를 입력하지 않는다. 검증된 `enriched` 훈련 파일을 사용한다.

```bash
"$py" -m contactnet.check_axis
"$py" -m contactnet.pinch_fit --seed 3 --epochs 4 --lr 0.00005 --accumulate 8 \
  --power 8 --penalty 20 --conditional --labels "$gr/enriched" --no-cache --out "$gr/focus8"
"$py" -m contactnet.pinch_fit --seed 3 --epochs 4 --lr 0.00005 --accumulate 8 \
  --power 8 --penalty 20 --conditional --axis-support --labels "$gr/enriched" --no-cache --out "$gr/axis8"
```

`pinch_metrics`, `pinch_rerank`, `pinch_predict`의 `--model`에는 해당 폴더의 `mixed.best.pt`를 넣는다. 모델에 저장한 설정으로 추가 분기 사용 여부를 결정한다. 기존 가중치에서는 꺼진다. `pinch_refine`과 `pinch_predict`의 이웃 탐색 방법에서는 `--refine 96 --rounds 3`으로 초기 32개와 이웃 32개씩 세 번을 쓸 수 있다. 기본값은 초기 64개와 이웃 64개 한 번이다. 어느 쪽이든 선택한 조합을 최대 8개만 물리 검사한다.
