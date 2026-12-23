# ARCTIC 양손 접촉 전처리

작업 경로는 저장소 최상위 폴더다. [ARCTIC 공식 데이터 안내](https://github.com/zc-alexfan/arctic/blob/master/docs/data/README.md)에 따라 설치된 P1 원본을 읽는다. 기본 경로는 `datasets/arctic`이며 환경 변수 `ARCTIC_ROOT`로 바꿀 수 있다. 원본 이미지, 동영상, 새 다운로드는 필요 없다. MANO 모델과 ARCTIC 원본은 각 라이선스 범위에서 로컬로만 사용한다. 원본의 MANO 주석에는 피클이 들어 있으므로 출처가 확인된 자료만 읽는다.

## 입력과 실행

- `arctic_data/data/splits_json/protocol_p1.json`에서 훈련과 검증 시퀀스를 읽는다. 두 집합의 사람과 시퀀스가 겹치면 중지한다. 테스트 시퀀스 내용은 읽지 않는다.
- `arctic_data/data/raw_seqs/sXX/*.mano.npy`와 `*.object.npy`에 손과 물체의 자세가 있다. 각 물체의 `bottom.obj`, `top.obj`는 `arctic_data/data/meta/object_vtemplates`에 있다. [원본 필드 설명](https://github.com/zc-alexfan/arctic/blob/master/docs/data/data_doc.md)을 참고했다.
- `body_models/mano/MANO_LEFT.pkl`, `MANO_RIGHT.pkl`을 사용한다. [공식 손 모델 코드](https://github.com/zc-alexfan/arctic/blob/master/common/body_models.py)의 회전 벡터와 평균 자세 설정을 따른다. [물체 변환 코드](https://github.com/zc-alexfan/arctic/blob/master/common/object_tensors.py)에 맞춰 움직이는 부분을 로컬 −z축으로 회전시킨다. 물체 메시와 평행이동은 mm에서 m로 바꾸고 MANO는 m로 유지한다.

전처리와 검증에는 [HOT3D 전처리와 같은 환경](../hot3d_preprocess/requirements.txt)을 쓴다. 아래 명령은 프로젝트 루트에서 실행한다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ARCTIC_PYTHON="$PWD/.venv-geometry/bin/python"
bash run_arctic.sh --workers 4
"$ARCTIC_PYTHON" -m arctic_preprocess.verify --workers 4
"$ARCTIC_PYTHON" -m arctic_preprocess.check_mano --smplx-python "${SMPLX_PYTHON:-python3}"
```

다른 설치 경로는 세 명령에 동일한 `--root`를 지정한다. 변환과 검증에 `--out`을 지정하면 저장 위치를 바꿀 수 있다. 이미 처리된 시퀀스는 원본과 설정의 해시, 시퀀스 이름, 분할을 비교해서 재사용한다. 설정이나 표면점이 바뀌면 새 출력 폴더를 사용한다. 마지막 독립 비교에만 PyTorch와 smplx, Chumpy가 설치된 별도 환경을 쓴다.

## 접촉 정의와 좌표계

물체의 두 부분을 각각 링크라고 부른다. 양손의 MANO 정점에서 두 링크 표면까지 최근접점을 계산한다. 거리 5 mm 이하, 손과 물체의 법선 내적 −0.3 이하인 후보 중 같은 손 정점은 가장 가까운 링크 한 곳에만 배정한다. 손과 링크의 조합별로 정점 3개 이상일 때만 유지한다. 이 기준은 실험용이며 추적 오차, 약간의 관통, 열린 메시의 법선 방향이 접촉 추정에 영향을 줄 수 있다. 손의 실측 힘은 알 수 없다.

스키닝 가중치를 부위별로 합쳐 엄지·검지·중지·약지·소지·손바닥 순으로 배정한다. 왼손 6개와 오른손 6개가 한 링크의 12개 슬롯이다. 손가락 하나가 두 링크에 닿으면 정점별로 나눠 서로 다른 슬롯에 넣는다. 본체와 뚜껑을 함께 잡은 장면은 총 24개 슬롯을 쓴다.

- `processed/arctic/train_arctic/clip-sXX--*.npz`에는 훈련과 검증이 함께 저장된다. 반드시 내부 `split`과 공식 P1을 확인한다. 프레임 번호 f의 2f행은 본체, 2f+1행은 움직이는 링크다. 접촉이 없어도 행을 보존한다. `timestamp_ns`는 시퀀스 시작 기준 30 Hz로 계산했다.
- `offsets[r]:offsets[r+1]` 구간에서 접촉점·법선, 손 정점·법선, 거리, 손·부위·정점 ID를 읽는다. 점은 각 링크의 표면적 가중 중심이 원점인 로컬 좌표다. `T_world_from_object`가 해당 링크의 월드 변환이다. `T_world_from_hinge`와 `joint_angle_rad`는 원래 관절 위치와 각도를 보존한다.
- `objects/obj_000101.npz`부터 122번까지 11개 물체의 링크별 표면점 2,048개와 외향 법선을 보관한다. `config.json`에 이름과 ID 대응, 단위와 기준을 기록한다. `summary.json`에는 시퀀스별 관측 수가 있다. 두 링크를 쓰는 프레임은 `contactnet.articulated.assemble`이 공통 좌표로 조립한다.
- `verify`는 원본 서명, 시퀀스 분할, 모든 행의 관절 회전 및 축 위치, 마스크, 접촉 거리와 법선, 양 링크 간 중복을 검사한다. 시퀀스당 최대 5프레임에서 손 정점과 법선을 월드 좌표로 되돌려 확인한다. `check_mano`는 시퀀스당 4프레임에서 양손 모든 정점을 smplx.MANO와 독립 비교한다.

## 네트워크 연결

[실험 설정과 데이터 수](../docs/datasets.md), [학습 입출력](../contactnet/README.md), 실행 명령 기록 (`runs/arctic_study/commands.txt`)을 참고한다. ARCTIC에서 대표 접촉점과 ρ는 관측 메시로부터 별도 물리 계산을 통해 얻는다. 네트워크는 키프레임 분할을 수행하지 않는다.
