# HOT3D-Clips 접촉 전처리

저장소 최상위 폴더에서 실행한다. 전처리 가상환경을 활성화하거나 `HOT3D_PYTHON`으로 인터프리터를 지정한다. 학습용 Aria와 Quest 3의 모든 프레임을 유지한다. 키프레임 분할, 대표 접촉점 3개·4개 선정, ρ 최적화와 학습은 이후 단계다.

## 실행

현재 다운로드된 클립을 처리한다.

```bash
bash run_hot3d.sh
```

남은 Quest 3 파일을 내려받고 성공하면 전처리를 실행한다. 기존에 처리한 클립은 건너뛴다.

```bash
bash resume_quest3.sh && bash run_hot3d.sh
```

두 작업을 동시에 하고 싶으면 별도 터미널에서 각각 `bash resume_quest3.sh`와 `bash run_hot3d.sh --follow`를 실행한다. `--follow`는 공식 학습 목록의 파일이 모두 도착할 때까지 대기하므로 다운로드가 중단되면 Ctrl+C로 종료한다. 기본 실행은 시작할 때 있는 파일만 처리하고 종료한다.

- `--workers 4`가 기본이다. CPU와 디스크 사용량을 줄이려면 `--workers 2`를 사용한다.
- `--split train_aria` 또는 `--split train_quest3`로 한 기기만 처리할 수 있다.
- `--limit 2 --out processed/hot3d_smoke`는 각 기기 앞 2개 클립의 검증용 실행이다.
- 기본 `--stride 1`은 150개 프레임 전부를 처리한다. `--stride 5`는 5프레임 간격으로 추출한다.
- 설정을 바꾸려면 별도 출력 폴더를 지정한다. 예를 들어 `bash run_hot3d.sh --distance-mm 3 --out processed/hot3d_3mm`로 실행한다.
- 클립 단위로 저장이 끝나면 임시 파일을 최종 파일명으로 변경한다. 원본 tar 크기나 수정 시간이 달라지면 다시 계산한다. 같은 설정에서 강제 재계산은 `--force`를 사용한다.

## 접촉의 의미

[HOT3D-Clips](https://github.com/facebookresearch/hot3d/tree/main/hot3d/clips)의 손 형상, 손목과 손가락 자세, 물체 자세를 사용한다. [UmeTrack](https://github.com/facebookresearch/hand_tracking_toolkit/tree/main/hand_tracking_toolkit/hand_models)의 관절 변환과 오른손 반사를 적용한다. RGB와 MANO 모델 파일은 필요 없다.

손 메시 정점마다 물체 원본 GLB의 삼각형 표면에서 최근접점을 찾는다. 물체 좌표계에서 위치와 거리의 단위는 m이며, 물체 표면의 바깥쪽 법선을 사용한다. 기본 접촉 기준은 거리 5 mm 이하, 손과 물체의 법선 내적 −0.3 이하, 같은 프레임·물체 인스턴스·손에 해당하는 정점 3개 이상이다. 각각 `--distance-mm`, `--max-dot`, `--min-vertices`로 조절한다. 최소 정점 수는 최적화 단계의 대표 접촉점 개수와 독립적이다.

이 기준은 초기 실험용으로 정했다. 부호 없는 거리를 쓰므로 표면 안쪽으로 조금 들어간 정점도 포함될 수 있다. 추적 오차에 의한 누락과 오검출 가능성이 있다. v6.2의 시뮬레이터 접촉 기록이나 사람의 실제 접촉력, 최적화 GT와 구분해 사용한다. 손 부위는 정점의 스키닝 가중치를 손가락별로 합산하고 루트와 손목은 손바닥으로 합산해 가장 큰 부위를 배정한다.

## 결과와 샘플 읽기

기본 경로는 `processed/hot3d/`다. `config.json`은 설정과 ID 순서, `last_run.json`은 마지막 실행의 누적 건수와 오류를 담는다. 모든 NPZ는 `allow_pickle=False`로 읽을 수 있다.

| 파일 또는 키 | 의미 |
| --- | --- |
| `objects/obj_XXXXXX.npz` | `object_xyz`, `object_normal` 각 (2048, 3). 물체별로 고정된 면적 비례 표면 표본 |
| `train_*/clip-XXXXXX.npz` | 클립당 한 파일. `participant_id`, `sequence_id`, `clip_id`, `device` 포함 |
| `frame_id`, `timestamp_ns`, `hand_present`, `frame_mode` | 프레임별 원래 번호, 시각, 양손 자세 존재 여부, 접촉 분류 |
| `frame_index`, `object_id`, `object_uid`, `T_world_from_object` | 행별 프레임 배열 인덱스, BOP 모델 ID, 인스턴스 UID, 월드 변환 |
| `active_mask` | 행별 12개 bool. 왼손 6개 다음 오른손 6개. 각각 엄지, 검지, 중지, 약지, 소지, 손바닥 순서 |
| `offsets` | 행 i의 접촉 범위는 `offsets[i]:offsets[i+1]`. 접촉이 없으면 길이 0 |
| `contact_xyz`, `contact_normal` | 물체에 투영한 점과 해당 삼각형의 단위 법선, 각각 (N, 3) |
| `hand_xyz`, `hand_normal`, `vertex_id` | 대응하는 손 정점 위치와 단위 법선, 손 메시 정점 인덱스 |
| `hand_id`, `unit_id`, `slot_id` | 왼손 0, 오른손 1. 부위 0~5. 슬롯은 손 ID × 6 + 부위 ID |
| `distance_m`, `normal_dot` | 접촉별 거리와 법선 내적 |

프레임 분류는 0 무접촉, 1 왼손만, 2 오른손만, 3 양손 동일 물체, 4 양손 서로 다른 물체, 5 동일 물체와 서로 다른 물체 접촉이 동시에 존재하는 경우다. 물체별로 행이 나뉘므로 양손 동일 물체 학습 시 해당 행의 양쪽 슬롯을 직접 검사한다. 손 자세가 누락된 프레임은 `hand_present`로 구별한다. 학습·검증 분할 시 같은 시퀀스가 양쪽에 들어가지 않게 한다.

```bash
.venv-geometry/bin/python - <<'PY'
from hot3d_preprocess.reader import samples

for sample in samples("processed/hot3d_smoke/train_aria/clip-001849.npz"):
    mask = sample["active_mask"]
    if mask[:6].any() and mask[6:].any():
        print(sample["frame_id"], sample["object_id"], sample["frame_mode"])
        print(sample["object_xyz"].shape, sample["contact_xyz"].shape, mask)
        break
PY
```

`samples`는 접촉이 있는 행만 반환한다. 무접촉 행도 읽으려면 `include_empty=True`를 지정한다.

## 환경 재구성 및 검증

현재 장비에는 전용 환경이 준비돼 있다. 환경을 다시 만들 때만 아래 설치 명령을 실행한다.

```bash
python3.12 -m venv .venv-geometry
.venv-geometry/bin/python -m pip install -r hot3d_preprocess/requirements.txt
```

```bash
.venv-geometry/bin/python -m unittest -v hot3d_preprocess.test_preprocess
```
