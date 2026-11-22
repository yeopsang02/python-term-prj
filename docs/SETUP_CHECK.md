# 웹캠·관절 추적·Pygame 실행 점검

이 프로그램은 게임 개발 전의 기술 검증 단계입니다. 펀치 분류나 전투 판정은 아직 없습니다.

## 실행

VS Code에서 바탕화면의 `python-term-prj` 폴더를 열고 PowerShell 터미널에서 실행합니다.

```powershell
.\.venv\Scripts\python.exe .\check_setup.py
```

- `ESC` 또는 창 닫기: 종료 및 카메라 해제
- `M`: 거울 보기 전환 (추론 입력은 바꾸지 않고 표시만 반전)
- 외장 카메라 선택: `--camera 1`
- 카메라 드라이버 비교: `--backend dshow` 또는 `--backend msmf`
- 일정 시간 뒤 종료: `--duration 15`

예:

```powershell
.\.venv\Scripts\python.exe .\check_setup.py --camera 1 --duration 15
```

## 직접 확인할 내용

1. 영상이 나오고 피부색과 옷 색이 자연스러운지 확인합니다.
2. 머리, 어깨, 팔꿈치, 손목을 화면 안에 두고 점과 선이 따라오는지 확인합니다.
3. 왼손목은 하늘색, 오른손목은 분홍색으로 구분합니다.
4. 가려진 관절의 선이 사라지고 화면 밖으로 나갔다 돌아왔을 때 추적이 회복되는지 확인합니다.
5. 빠른 펀치와 느린 팔 움직임을 비교합니다. 이 단계에서는 펀치를 세지 않습니다.
6. 화면 FPS와 영상 처리 FPS를 구분해서 읽습니다. 초기 목표는 각각 60, 20 이상이며 실제 측정값으로 판단합니다.
7. ESC로 종료한 뒤 다시 실행해 카메라를 정상적으로 재사용할 수 있는지 확인합니다.

`결과 경과 시간`은 OpenCV가 프레임을 반환한 뒤 현재 화면 갱신 시점까지의 시간입니다. 카메라 내부 버퍼나 노출 시간은 포함하지 않으므로 실제 신체 동작의 전체 지연을 나타내지는 않습니다. `추론 시간`은 MediaPipe 호출 시간입니다.

머리, 양쪽 어깨·팔꿈치·손목·골반 총 9개 관절 중 신뢰도와 화면 범위 조건을 만족하는 수를 표시합니다. 가려진 관절을 포함하므로 항상 9/9일 필요는 없습니다. 결과가 0.5초 이상 오래되면 관절 표시를 중단합니다.

## 코드 구조

- `model_bytes`: 모델 다운로드 및 SHA-256 확인
- `create_landmarker`: CPU / VIDEO 모드, 한 명 추적 모델 생성
- `CameraWorker`: 별도 스레드에서 촬영과 관절 추정, 최신 결과 하나만 보관
- `PoseFrame`: 영상·관절·촬영 시각·성능을 묶어 전달하는 데이터 클래스
- `run_preview`: 메인 스레드에서 키 입력, 화면 출력, 종료 처리
- `self_test`: 카메라 없이 빈 영상 3장의 모델 추론과 Pygame 소프트웨어 렌더링 확인

가장 최근 프레임만 화면으로 전달하기 때문에 UI 쪽 대기열이 계속 늘어나지 않습니다. 영상과 관절 결과는 한 묶음으로 표시합니다. 실제 몸과 화면 사이의 지연은 별도로 실험해야 합니다.

## 모델 출처와 재설치

- 모델: Google MediaPipe Pose Landmarker Lite, float16, 버전 1
- [공식 사용 설명](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python)
- [공식 문서가 연결하는 모델 카드](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite)
- [고정 버전 다운로드](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)
- 라이선스: 모델 카드에 명시된 Apache-2.0. 원본 모델을 수정하지 않고 사용합니다.
- 파일 크기: 5,777,746 bytes
- SHA-256: `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`

모델은 `assets/models/pose_landmarker_lite.task`에 두며 Git에서 제외합니다. 새 컴퓨터에서는 가상환경 생성 후 다음 명령을 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\check_setup.py --download-model
.\.venv\Scripts\python.exe .\check_setup.py --self-test
```

`--self-test` 성공은 실제 웹캠 촬영과 사람의 동작 추적 검증을 대신하지 않습니다.

## 오류 대응

- 카메라 연결 실패: 다른 카메라 앱을 종료하고 장치 번호를 확인합니다. 필요한 카메라 접근 설정은 사용자가 확인합니다.
- 모델 누락: `--download-model`을 실행합니다. 다운로드에는 인터넷 연결이 필요합니다.
- 모델 해시 불일치: 해당 모델 파일과 출처를 확인한 뒤 지정한 버전을 다시 받습니다.
- 한글 폴더 경로: 모델을 Python에서 읽은 bytes로 전달해 네이티브 모델 로더에 한글 경로를 직접 전달하지 않습니다.

이 프로그램은 촬영 영상이나 관절 좌표를 파일로 저장하지 않습니다. 종료 시 처리 프레임 수, 자세 검출 프레임 수, 오류 여부 등의 숫자만 터미널에 출력합니다. 외부 라이브러리의 처리·통신 동작은 해당 라이브러리 정책을 따릅니다.
