# Shadow Fighter: AI Interactive Boxing Game

웹캠으로 인식한 복싱 동작을 이용해 가상의 AI 복서와 대결하는 Python 텀 프로젝트입니다.

GitHub 저장소: [yeopsang02/python-term-prj](https://github.com/yeopsang02/python-term-prj) (비공개)

## 현재 단계

- Python 3.12 가상환경과 패키지 설치를 확인했습니다.
- 웹캠 영상과 MediaPipe 관절 추적을 Pygame 창에 표시하는 점검 프로그램을 추가했습니다.
- 실제 카메라 실행과 재시작, 모델 추론, 오류 처리 테스트 7개를 통과했습니다.
- 양손 주먹 뻗기·회수 실험에 개인별 가드/끝 자세 보정과 정면 주먹 접근 모드를 추가했습니다. 자동 테스트 60개와 모델 검사를 통과했습니다. 기존 70% 기준에서 실제 양손 뻗기·회수 이벤트를 확인했으며, 완화한 60% 기준의 인식률과 오검출률은 추가 측정이 필요합니다.
- AI 상대와 전투 시스템은 다음 단계에서 구현합니다.

## 양손 주먹 뻗기·회수 실험

```powershell
.\.venv\Scripts\python.exe .\check_punches.py
```

양손 주먹을 편한 가드 위치에 두고 1~2초 유지하세요. `1`을 누르고 왼팔을 뻗어 보정 완료를 기다린 뒤 가드로 돌아옵니다. 오른팔은 `2`로 같은 보정을 합니다. 각 팔에 `준비 완료`가 나오면 한 손씩 뻗고 회수합니다. `뻗기`와 `회수 완료`를 별도로 표시합니다. `C`는 보정 및 횟수 초기화, `M`은 거울 보기, `ESC`는 종료입니다.

현재 기본 자세는 사우스포로, **오른손은 잽, 왼손은 크로스**입니다. 뻗기 인정 기준을 보정 변화량의 70%에서 60%로 완화했습니다. 팔 각도 모드와 정면 주먹 접근 모드에 모두 적용합니다.

- [실험 절차와 알고리즘](docs/PUNCH_TEST.md)
- [실제 시험 결과와 남은 검증](docs/PUNCH_VALIDATION.md)

아직 인식 정확도를 확정하지 않은 실험 단계입니다. 실제 펀치 횟수와 카운터를 비교해 조정합니다. 기존 관절 점검은 아래 명령으로 계속 사용할 수 있습니다.

## 실행 점검

바탕화면의 `python-term-prj` 폴더에서 다음 명령으로 실행합니다.

```powershell
.\.venv\Scripts\python.exe .\check_setup.py
```

`ESC` 또는 창 닫기로 종료하고, `M`으로 거울 보기를 전환합니다. 머리와 양팔을 화면에 보여주세요. 화면 오른쪽에서 처리 속도와 추적 상태를 확인할 수 있습니다.

- [실행 방법과 코드 구조](docs/SETUP_CHECK.md)
- [검증 결과와 남은 작업](docs/VALIDATION.md)
- 직접 의존성: `requirements.txt`
- 설치된 전체 버전: `requirements-lock.txt` (동일한 Windows/Python 환경 재현용)

새 컴퓨터에서는 Python 3.12로 `.venv`를 만든 뒤 다음 명령을 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe .\check_setup.py --download-model
.\.venv\Scripts\python.exe .\check_setup.py --self-test
```

모델 파일과 `.venv`는 Git에 포함하지 않습니다. 이 프로그램은 촬영 영상과 관절 좌표를 파일로 저장하지 않습니다.

## 개발 방식

- 코드 작성 및 실제 게임 실행: Windows PC의 VS Code와 Codex
- 소스 코드와 변경 이력 관리: Git 및 GitHub
- Python 패키지 관리: 프로젝트 전용 `.venv` 가상환경
- 웹캠 입력과 Pygame 화면 검증: 로컬 PC에서 수행

가상환경은 컴퓨터마다 생성하며 GitHub에 업로드하지 않습니다.

## 변경 내용 저장

프로젝트 폴더의 터미널에서 변경 내용을 먼저 확인합니다.

```powershell
git status
git diff
```

저장할 파일을 지정해 커밋하고 GitHub에 전송합니다. 아래는 README 수정 예시입니다.

```powershell
git add README.md
git commit -m "docs: update project readme"
git push
```

`commit`은 내 PC에 변경 이력을 저장하고, `push`는 그 이력을 GitHub에 전송합니다. 다른 컴퓨터에서 같은 저장소를 수정했다면 작업 전에 `git pull --ff-only`로 반영합니다.

## 검증한 개발 환경

| 역할 | 확인한 기술 |
| --- | --- |
| 언어 | Python 3.12.10 64비트 |
| 영상 입력 | opencv-contrib-python 5.1.0.95 |
| 관절 추정 | MediaPipe 1.2.3 / Pose Landmarker Lite v1 |
| 수치 계산 | NumPy 2.5.5 |
| 화면과 게임 루프 | Pygame 2.6.1 |
| 경기 결과 저장 | JSON 또는 CSV |

현재 조합에서 패키지 불러오기, 모델 추론, 실제 웹캠 표시를 확인했습니다. 패키지는 프로젝트의 `.venv`에 설치합니다. OpenCV 계열 패키지는 `opencv-contrib-python` 한 종류를 사용합니다.

## MVP 목표

- 웹캠과 신체 관절 추적, 시작 자세 보정
- 잽, 크로스, 가드, 좌우 회피, 더킹 입력
- 공격 예고가 있는 규칙 기반 AI 상대
- 체력과 공격·방어 판정
- 경기 시작, 승패 판정, 결과 표시, 재시작
- 추적 실패 처리와 키보드 테스트 입력

펀치를 게임 공격 이벤트로 변환하고 상대의 상태와 타이밍으로 타격을 판정합니다. 실제 주먹과 화면 속 상대의 정밀한 3차원 충돌 측정은 MVP 범위에 포함하지 않습니다.

## 구현 순서

1. Python 가상환경과 패키지 호환성 확인
2. 웹캠, Pose Landmarker, Pygame 최소 실행 검증
3. 동작 인식 실험 및 오검출·중복 인식 측정
4. 키보드 입력으로 전투 규칙과 AI 검증
5. 신체 입력과 게임 연결
6. 반복 플레이 테스트, 시연 영상 및 발표 준비

각 단계의 검증이 끝난 뒤 다음 단계로 진행합니다.

## Git 사용 원칙

- 하나의 기능이나 수정 단위로 변경 내용을 확인하고 커밋합니다.
- `.venv`, 비밀 정보, 촬영 영상, 개인 경기 결과, 생성 파일은 제외합니다.
- 외부 모델과 그래픽·사운드는 출처 및 라이선스를 확인하고 사용합니다.
- 모델 파일은 추후 다운로드 방법, 버전, 검증 정보를 문서화합니다.
- 제출용 시연 영상은 소스 저장소와 별도로 관리합니다.

## 수업 일정

- 소스 코드 및 PPT 제출: 2026년 12월 14일 23:59 (한국 시간)
- 발표: 2026년 12월 15일 또는 17일, 총 7분

일정은 제공된 수업 안내 기준입니다.
