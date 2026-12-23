# Robotiq 2F-85 후보 생성

논문 v6.2 식 (11)의 양쪽 손가락 접촉을 구현했다. 훈련 중에는 한 그룹이 그리퍼 한 대를 사용한다. 그리퍼가 차지하는 표면점, 상대 패드가 닿는 삼각형, 그리퍼 좌표계의 회전, 개구 폭 및 손가락 관절을 함께 저장한다. 로봇 팔을 배정하는 단계는 별도로 남아 있다.

## 데이터 출처

1. 인접한 `scale-aware-contact-transfer`의 `contact_transfer.robotiq`와 `.cache/robotiq_2f85`를 읽는다. [MuJoCo Menagerie의 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/robotiq_2f85) 모델을 사용한다. 저장소의 XML·메시 해시와 로컬 사각 블록 파지 검증 보고서를 확인한다. 보고서에서 각 손가락의 평균 힘은 약 40 N이다. 검증한 물체는 보정용 블록 하나다.
2. HOT3D에서 물체별, ARCTIC에서 링크별로 생성한 2,048개 표면점과 법선을 사용한다. 상대 패드는 원본 삼각형 메시에서 찾는다. ARCTIC은 다른 링크가 접촉하지 않은 경우에도 접근 경로의 장애물로 고려한다.
3. [Robotiq의 제품 설명](https://robotiq.com/products/adaptive-grippers)과 [제조사 매뉴얼](https://blog.robotiq.com/hubfs/support-files/2F-85_2F-140_UR_PDF_2026-03-17.pdf#page=125)을 참고했다. 85 mm는 공칭 스트로크다. 제품 사양의 파지력 범위 20–235 N과 임의 외력 방향의 지지 한도는 구분한다. 여기에서 사용한 힘 조건은 [실험 가정](../docs/datasets.md)에 정리했다.

## 재현

HOT3D 및 ARCTIC의 저장된 양손 분할을 그대로 사용한다. `.venv-geometry`에는 `numpy`, `scipy`, `trimesh`, `libigl`, `python-fcl==0.7.0.11`이 필요하다. 원본 프로필 생성에는 contact-transfer의 기존 환경을 사용한다. 다음은 개발 데이터 생성 순서다. 실행 기록은 commands.txt (`runs/robotiq_study/commands.txt`)에 있다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ct="${CONTACT_TRANSFER:-$PWD/../scale-aware-contact-transfer}"
mesh="$PWD/.venv-geometry/bin/python"
"$ct/.venv/bin/python" -m robotiq_preprocess.native
"$mesh" -m robotiq_preprocess.sites --data dev --workers 4
"$mesh" -m robotiq_preprocess.frames --workers 4
```

- `native.npz`에 공칭 폭 1–85 mm의 0.5 mm 간격 자세 169개를 저장했다. 관절 폐루프의 최대 잔차는 1.71×10⁻¹¹ 이하다. 패드 중앙에서 끝 방향으로 10 mm 이동한 점을 쓴다. 두 점의 중간이 TCP 원점이고 닫힘축이 로컬 y축이다. 실제 자세에 따라 공칭 폭과 두 점 간격에 작은 차이가 있다.
- `sites/`에는 표면 법선 및 주변 평균 법선의 반대 방향으로 광선을 보내 얻은 반대쪽 접촉점이 있다. 개구 폭 오차가 0.28 mm 이내이고 마주보는 법선과 패드 방향의 코사인이 0.94 이상인 후보를 검사한다. 접촉 폭은 최소 3.5 mm이며, 접근 전에 6 mm 더 열 수 있어야 한다. 가능한 회전을 16개까지 확인한다. HOT3D는 표면점당 한 방향, ARCTIC은 두 방향까지 저장한다.
- 그리퍼의 충돌 형상 14개를 감싸는 상자로 50 mm 직선 접근과 폐쇄 중의 공간을 근사한다. 물체 표면과 충돌 여부를 FCL로 검사한다. 기본 여유 0.35 mm, 목표 링크 패드의 압축 허용량 1 mm를 가정했다. 시뮬레이션과 실물의 연속 충돌·마찰·탄성 검증은 추가로 필요하다.
- `blocked/`는 접근·폐쇄 공간을 3 mm 확장해 가리는 라운드팁 표면점의 비트 마스크다. 다른 링크와는 확장한 상자 자체가 부딪히지 않는 그리퍼 자세를 쓴다. 실물 팁과 로봇 링크 전체 형상, 주변 물체 및 환경과의 충돌은 검사하지 않았다.
- `frames/`에는 관측한 손 부위별로 가까운 순서를 번갈아 사용해 링크당 최대 64개 표면점을 저장한다. 후보가 없을 때는 빈 목록을 저장한다. 추론에서는 관측이 없는 표면도 물체 형상 입력에 유지한다. 검증 평균에는 그리퍼를 배치할 수 없는 사례도 0으로 포함한다.

`--data test`로 예약한 HOT3D 물체 형상을 만들고, `frames --data hot3d --test`로 새 프레임을 생성할 수 있다. 최종 비교 방식을 고정한 뒤 이 분할을 사용한다. ARCTIC P1의 공식 테스트 s03에는 접근하지 않는다.

## 추가 자세 실험

첫 패드 후보가 64개 미만인 형상에서 광선 방향에 5°와 11° 기울기를 추가하고 32개까지 회전 방향을 검사한다. ARCTIC에서는 다른 링크에 접근 경로가 가려지는 경우를 위해 한 표면점에 접근 방향을 최대 6개까지 보존한다. 기본 후보와 물리 기준은 유지한다. 확장한 표면점과 프레임은 `processed/robotiq_extended/`에 별도로 저장한다. 기본 데이터 생성 후 다음 명령을 사용한다.

```bash
(
  export TRO_PINCH_CATALOG=extended
  py="${CONTACTNET_PYTHON:-python3}"
  gr=runs/robotiq_study
  "$mesh" -m robotiq_preprocess.extended --data dev
  "$mesh" -m robotiq_preprocess.frames --workers 2 --val-only
  "$py" -m contactnet.pinch_coverage --out "$gr/extended_coverage"
  "$py" -m contactnet.pinch_rerank --regions-only --device cpu --keep-all --out "$gr/ext_regions"
  "$py" -m contactnet.check_pinch_result "$gr/ext_regions"
)
```

기본 평가망 가중치가 있어야 마지막 두 줄을 실행할 수 있다. 위 괄호 안에서만 확장 설정이 적용된다. [두 카탈로그 비교](../docs/datasets.md)를 참고한다.

## 좌표와 활용

`T_object_from_tcp`의 세 번째 축이 접근 방향이다. `T_object_from_native`와 관절값 `qpos_rad`로 시뮬레이터의 손가락 자세를 복원한다. `T_world_from_object`를 왼쪽에 곱하면 해당 장면의 월드 좌표로 변환된다. 그리퍼 위치 오차는 첫 패드가 담당하는 시연 영역까지의 최근접 거리를 쓴다. 상대 패드의 위치는 개구 폭과 반대편 메시가 정하며 물리 계산에는 두 점 모두 들어간다.

[모델과 학습 명령](../contactnet/README.md) · [실험 결과](../docs/datasets.md) · 노트북 적용 사례 (`runs/robotiq_study/figures/laptop-robotiq.pdf`)
