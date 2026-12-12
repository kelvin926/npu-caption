# Live Translator

영어 회의를 한국어 자막으로 실시간 통역해 주는 프로그램입니다 (Windows, macOS Apple Silicon, Ubuntu).
Zoom, Teams, 브라우저 회의처럼 PC 에서 나는 소리를 이 PC 안에서 받아 적고 번역해 화면 위에 자막으로 띄우고,
옆의 노트 창에는 기록, 요약, 메모를 남깁니다. **기본으로 소리와 글은 인터넷으로 나가지 않습니다** (하드웨어가 모자라면 고른 작업만 클라우드 API 로 맡길 수 있습니다).

![자막 창](docs/images/captions.png)

| 노트 창 (기록 중) | 요약 |
|---|---|
| <img src="docs/images/note.png" width="420" alt="노트 창"> | <img src="docs/images/summary.png" width="420" alt="요약"> |

위 그림은 공개용으로 합성한 영어 강의 음성(1분)을 고성능 모드로 돌린 화면입니다.

## 할 수 있는 것

- **실시간 자막**: 말하는 도중에도 미리 번역이 뜨고, 문장이 끝나면 고친 번역으로 한 번에 바뀝니다.
- **두 가지 모드**: 절전 (내장 GPU 와 NPU), 고성능 (외장 GPU 를 함께: NVIDIA, AMD Radeon, Intel Arc). 기록 중에도 바로 바꿉니다.
- **노트 창**: 한국어 번역을 크게, 원문을 작게 보여 주고, 시각을 누르면 그 자리부터 녹음을 다시 듣습니다.
  고성능 모드에서는 1분마다 회의를 요약하고, 메모에는 줄마다 녹음 시각이 붙습니다.
- **자막만**: 녹음, 저장, 요약 없이 실시간 자막만 보고 끝내면 아무것도 남기지 않습니다.
- **끝낼 때 고르기**: 정리하고 저장, 요약 없이 저장, 저장하지 않고 끝내기 (휴지통으로). 기록 중 `새 녹음` 으로 바로 다시 시작.
- **한국어 회의**: 언어를 한국어로 바꾸면 번역 없이 받아 적기만 합니다.
- **사람 구분**: 목소리로 `화자 1`, `화자 2` 를 나누고 이름을 붙일 수 있습니다.
- **회의 소리 켬/끔**: [VB-CABLE](https://vb-audio.com/Cable/) 과 함께 쓰면 회의 소리를 내지 않고 글로만 볼 수 있습니다.
- **통역 소리 (고를 때만)**: 번역을 소리로 이어폰에 들려줍니다. 동시통역처럼, 여자가 말하면 여자 목소리, 남자가 말하면 남자 목소리로.
- **이어폰을 바꿔 끼워도** (블루투스 포함) 3초 안에 따라가 기록이 끊기지 않습니다.
- **지난 기록**: 목록, 내용 검색, 이름 바꾸기, 휴지통으로 삭제, 내보내기 (Markdown 회의록, CSV, SRT 자막).
- **용어집 (고를 때만)**: 전문 용어를 `원어 = 번역어` 로 적어 두고 켜면 받아 적기와 번역이 그 용어를 따릅니다.
  용어에 끌려 오히려 나빠지기도 해서 기본으로 꺼 두고, 꼭 맞춰야 하는 이름, 용어가 있는 회의에서만 켭니다.
- **Gemini Live (클라우드, 고를 때만)**: 저사양 PC 는 이 PC 의 모델 없이 받아 적기와 번역을 Google 의 실시간 통역으로 한 번에 받습니다.
  받아 적기, 번역, 요약 중 고른 것만 Gemini API 로 맡길 수도 있습니다.
- **처음 화면의 사양 판정**: CPU, 메모리 (Apple 은 통합 메모리), GPU, NPU 를 읽어 이 PC 로 돌릴지 클라우드를 쓸지 권합니다.
- **새 판 알림**: GitHub 에 새 릴리즈가 나오면 알려 주고, 메뉴의 `새 판 설치` 로 받아 설치합니다.

## 필요한 것

| | |
|---|---|
| 운영체제 | Windows 11 64비트, macOS 13 이상 (Apple Silicon), Ubuntu 22.04 이상 (x86_64). Intel, AMD CPU 모두 |
| Python | 3.12. 설치 파일(Windows), install.sh(macOS, Ubuntu)가 알아서 준비합니다 |
| 메모리 | 16GB 이상 권장 (모델을 함께 올리면 10GB 넘게 씁니다. 32GB 에서 확인). Apple Silicon 은 통합 메모리 16GB 이상 |
| 디스크 | 약 10\~20GB (NPU 가 있으면 NPU 용 모델 변환에 잠시 35GB 안팎) |
| 선택 | 외장 GPU (NVIDIA, AMD, Intel Arc, 메모리 6GB 이상): 고성능 모드. CUDA 는 필요 없습니다 (Vulkan) |
| 선택 | 회의 소리 켬/끔: VB-CABLE |

장치는 켤 때마다 이 PC 에서 찾아 알맞게 나눠 씁니다. 특별한 하드웨어가 없어도 CPU 만으로 돌아갑니다 (느릴 뿐).

| 하는 일 | 쓰는 장치 (앞에 있는 것부터) |
|---|---|
| 받아 적기 | Intel GPU (내장, Arc) > NPU > Apple GPU > CPU |
| 번역 (절전) | 내장 GPU (Intel, AMD Radeon, Apple) > NPU > CPU |
| 번역 (고성능) | 외장 GPU (NVIDIA, AMD Radeon, Intel Arc). 없으면 고성능 모드를 고를 수 없습니다 |
| 요약 | NPU > Intel GPU > 번역과 같은 GPU (같은 Gemma 4 엔진을 나눠 씀) > CPU |

- 번역 엔진(llama.cpp)은 Vulkan (Windows, Ubuntu) 과 Metal (macOS) 로 돌아서 GPU 회사와 상관없이 씁니다. CUDA, ROCm 은 필요 없습니다.
- 받아 적기는 Intel GPU, NPU (OpenVINO) 와 Apple GPU (whisper.cpp) 에서 빠릅니다. NVIDIA, AMD GPU 만 있는 PC 는 CPU 가 받아 적습니다.
  OpenVINO 는 Intel 이 아닌 GPU 를 쓰지 못하고, whisper.cpp 는 Vulkan 판을 내놓지 않아서입니다 (스레드 12개 이상이면 쓸 만합니다).
- NPU, Intel GPU 가 없는 PC (AMD, NVIDIA, Apple) 는 요약도 번역 엔진에서 합니다. 엔진 하나를 슬롯 둘로 띄워 번역과 요약이 함께 돌고,
  모델은 한 벌만 올립니다 (이 PC 의 내장 GPU 에서 요약을 쓰는 동안에도 번역 0.8\~2초). 요약 모델(Qwen3-8B)은 따로 받지 않습니다.
  CPU 뿐인 PC 는 요약을 만드는 동안 번역이 10초 안팎 늦어져서 (이 PC 의 CPU 로 요약 한 번에 30초) 요약을 저절로 켜지 않습니다.
- 외장 GPU 는 저절로 고르지 않습니다 (전력). 쓸 만한 내장 GPU 가 없는 데스크톱만 처음 화면에서 `이 PC 에서` 를 고를 때
  화면에 보인 대로 고성능 모드로 시작합니다.
- 지원하지 않는 PC: Intel Mac, ARM Windows (Snapdragon), ARM Linux. 이 PC 엔진(OpenVINO)이 없어 Gemini Live 로만 씁니다.

이 PC (Core Ultra 7 356H, RTX 5070 노트북) 에서 잰 한 문장 처리 시간: 받아 적기 Intel GPU 0.27초, NPU 1.8초, CPU 3.0초.
번역 외장 GPU 0.37초, 내장 GPU 0.8초, NPU 1.3초, CPU 2.6초. CPU 뿐인 PC 에서도 실제 앱으로 끝까지 받아 적고 번역하는 것을 확인했습니다.

## 설치

### Windows

1. [릴리즈](https://github.com/kelvin926/npu-caption/releases/latest)에서 `LiveTranslator-<판>-Setup.exe` 를 받아 실행합니다 (예: `LiveTranslator-1.6.0-Setup.exe`).
   서명하지 않은 프로그램이라 Windows 가 "PC 보호" 창을 띄우면 **추가 정보** 를 누른 뒤 **실행** 을 누르세요.
2. 콘솔 창이 열리고 설치가 이어집니다. Python 3.12 가 없으면 설치할지 묻습니다. 모델은 아직 받지 않아 몇 분이면 끝납니다.
3. 끝나면 '설치를 마쳤습니다' 창에서 바로 실행하거나, 나중에 시작 메뉴의 **Live Translator** 를 누릅니다. 작업 표시줄에 두려면 시작 메뉴에서 오른쪽 클릭한 뒤 **작업 표시줄에 고정** 을 누르세요.
4. 처음 켜면 [처음 화면](#처음-화면-이-pc-또는-클라우드)에서 **이 PC 에서** 또는 **Gemini Live (클라우드)** 를 고릅니다.

- 프로그램과 모델은 `%USERPROFILE%\.npu-caption` 아래에 들어갑니다. 관리자 권한은 필요 없습니다.
- 새 판이 나오면 프로그램이 알려 주고, 메뉴의 `새 판 설치` 로 받아 설치합니다 (받은 파일은 GitHub 가 알려 주는 SHA-256 으로 확인). 받은 모델은 그대로 두고 프로그램만 바뀝니다. 설치 기록은 `%USERPROFILE%\.npu-caption\logs\install.log` 에 남습니다.
- 이 PC 엔진으로 처음 실행할 때는 NPU 용 컴파일로 몇 분 걸리고, 그다음부터는 20초 안팎에 준비됩니다.

### Windows 소스에서 설치 (개발용)

```powershell
git clone https://github.com/kelvin926/npu-caption.git
cd npu-caption
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

- `setup.ps1` 은 가상환경, 패키지, 번역 엔진(llama.cpp), 모델을 이 PC 에 있는 장치에 맞춰 받습니다:
  NPU 가 있으면 NPU 용 번역 모델(A.X 4.0 Light)을 받아 변환하고, NPU, Intel GPU 가 없으면 요약 모델은 건너뜁니다
  (`scripts/download_models.py --all` 로 받을 수 있음). 다시 실행하면 받은 것은 건너뜁니다.
- `install.ps1` 은 프로그램을 복사하고 시작 메뉴에 **Live Translator** 바로가기를 만듭니다.
- 설치 파일은 `installer\build.ps1` 로 만듭니다 (Windows 에 들어 있는 IExpress 사용, `dist\` 에 생김).

### macOS (Apple Silicon)

1. [릴리즈](https://github.com/kelvin926/npu-caption/releases/latest)에서 `LiveTranslator-<판>-macOS-arm64.zip` 을 받습니다
   (Safari 는 받으면서 `다운로드` 폴더에 풀어 줍니다).
2. **터미널** 앱을 열고 아래를 붙여 넣습니다 (판 번호는 받은 파일에 맞게).

   ```bash
   bash ~/Downloads/LiveTranslator-1.6.0-macOS-arm64/install.sh
   ```

   Python 3.12 가상환경(시스템 Python 은 건드리지 않음)을 만들고
   `~/Applications` 에 **Live Translator** 앱을 만듭니다. 번역 엔진(Metal)과 모델(약 6GB)은 처음 화면에서 **이 PC 에서** 를 고를 때 받습니다. 폴더 안의 `Live Translator 설치.command` 를 더블클릭해도 되는데,
   macOS 가 막으면 **시스템 설정 > 개인정보 보호 및 보안** 아래쪽의 **그래도 열기** 를 누르세요.
3. `~/Applications` 의 **Live Translator** 를 엽니다. 처음 기록할 때 macOS 가 **마이크** 와
   **화면 및 시스템 오디오 녹음** 권한을 묻습니다 (PC 소리를 받는 데 필요). 허용한 뒤 프로그램을 다시 켜세요.

### Ubuntu (Linux x86_64)

1. [릴리즈](https://github.com/kelvin926/npu-caption/releases/latest)에서 `LiveTranslator-<판>-linux-x64.tar.gz` 를 받습니다.
2. 터미널에서:

   ```bash
   cd ~/Downloads
   tar xzf LiveTranslator-1.6.0-linux-x64.tar.gz
   bash LiveTranslator-1.6.0-linux-x64/install.sh
   ```

   빠진 시스템 패키지(parec, PortAudio, Vulkan, 한글 글꼴 등)가 있으면 `sudo apt-get install` 로 설치할지 묻습니다.
3. 프로그램 메뉴의 **Live Translator** 를 누르거나, 터미널에서 `~/.npu-caption/program/run.sh` 로 실행합니다.
   처음 켜면 이 PC 또는 클라우드를 고르는 화면이 나옵니다 (설치 때 모델까지 받으려면 `NPU_CAPTION_MODELS=1 bash install.sh`).

### 처음 화면 (이 PC 또는 클라우드)

설치 파일은 모델을 받지 않습니다. 처음 켜면 아래 둘 가운데 하나를 고르는 화면이 나오고, 고른 쪽에 필요한 일을 그 화면에서 마칩니다.
위에는 이 PC 의 CPU, 메모리, GPU, NPU 와 판정(충분히 빠름, 쓸 수 있음, 느릴 수 있음, 지원 안 함)을 보여 주고,
맞는 쪽에 `이 PC 에 권장` 을 붙여 둡니다. `이 PC 에서` 를 누르면 받아 적기, 번역, 요약을 어느 장치가 맡을지 보여 줍니다.

| | 이 PC 에서 | Gemini Live (클라우드) |
|---|---|---|
| 맞는 PC | 메모리 16GB 이상, 그리고 메모리 6GB 이상의 외장 GPU, Intel Core Ultra 또는 Radeon 780M 급 내장 GPU, Apple M 시리즈 (통합 메모리 16GB 이상) 중 하나 | 저사양 PC (메모리 16GB 미만, 약한 내장 GPU, 통합 메모리 8GB Mac), Intel Mac, ARM PC |
| 그 화면에서 하는 일 | 이 PC 에 맞는 모델 받기 (약 6\~26GB, 진행 막대, 멈추면 다음에 이어 받기) | Google AI Studio 키 만들기 안내, 키 붙여 넣기, 바로 연결해 확인 |
| 인터넷 | 모델을 받은 뒤에는 필요 없음 | 회의 내내 필요 (소리가 Google 로 나감) |
| 요금 | 없음 | 무료 등급으로 시작, 유료 등급은 1분에 약 $0.037 |

- Gemini 키는 [Google AI Studio](https://aistudio.google.com/apikey) 에서 Google 계정으로 로그인하면 처음부터 하나 만들어져 있습니다.
  목록에서 복사해 붙여 넣으면 되고, 없으면 `Create API key` 로 만듭니다. 키는 이 PC 의 비밀 보관함(Windows 자격 증명 관리자, macOS 키체인)에만 둡니다.
- 클라우드를 고른 PC 에 요약 모델이 없으면 회의 요약도 같은 키로 Gemini 가 만듭니다.
- Apple Silicon 은 CPU 와 GPU 가 메모리를 함께 씁니다 (통합 메모리). GPU 가 쓸 수 있는 몫은 macOS 가 약 2/3 로 정해서,
  8GB Mac 은 번역 모델(5GB)과 받아 적기 모델을 올리면 다른 프로그램이 쓸 메모리가 거의 남지 않습니다. 그래서 클라우드를 권합니다.
- 이 PC 를 고르면 받아 적기, 번역, 요약 어느 것도 클라우드로 보내지 않습니다 (클라우드 API 로 돌리던 작업도 이 PC 로 되돌립니다).
- 나중에 바꾸려면 메뉴의 `처음 화면 (이 PC 또는 클라우드 고르기)…` 를 누르거나 메뉴 **모드** 에서 고릅니다.

### OS 마다 다른 점

| | Windows | macOS (Apple Silicon) | Ubuntu |
|---|---|---|---|
| PC 소리 받기 | 이 프로그램 소리를 뺀 PC 전체, 또는 앱 하나 | 이 프로그램 소리를 뺀 PC 전체 (화면 녹화 권한) | 기본 출력 장치의 소리 (PipeWire, PulseAudio) |
| 받아 적기 | Intel GPU, NPU, CPU | Apple GPU (Metal, whisper.cpp), 안 되면 CPU | Intel GPU, CPU |
| 번역 | 내장, 외장 GPU (Vulkan), NPU, CPU | Apple GPU (Metal), 안 되면 CPU | GPU (Vulkan), CPU |
| 요약 | NPU, Intel GPU, 번역과 같은 GPU | Apple GPU (번역과 같은 엔진) | Intel GPU, 번역과 같은 GPU, CPU |
| 단축키 | 어디서나 (전역) | 이 프로그램 창이 앞에 있을 때 | 이 프로그램 창이 앞에 있을 때 |
| 회의 소리 켬/끔 (VB-CABLE) | 있음 | 없음 | 없음 |

macOS, Ubuntu 판은 GitHub 의 빌드 기계(macOS Apple Silicon, Ubuntu 24.04)에서 설치부터 받아 적기, 한국어 번역까지 자동으로 확인합니다
(Ubuntu 는 PC 소리를 받아 적는 것까지). 실제 Mac 에서 화면 녹화 권한으로 회의 소리를 받는 것은 아직 사람이 확인하지 않았습니다.

요약 모델(Qwen3-8B)은 NPU, Intel GPU 가 없으면 받지 않고, 요약도 번역과 같은 Gemma 4 엔진이 맡습니다.

## 클라우드 API (고를 때만)

하드웨어가 모자라 이 PC 로는 일부만 돌릴 수 있으면, 받아 적기, 번역, 요약 중 고른 작업만 Google AI Studio (Gemini) API 로 맡길 수 있습니다.
메뉴 > `용어집, 설정…` > **클라우드 API** 탭에서 키를 넣고, 맡길 작업에 체크합니다. 실시간 통역(Gemini Live)과 같은 키를 씁니다.

| 하는 일 | 모델 |
|---|---|
| 받아 적기 | `gemini-3.5-flash-lite` (빠름, 1분에 약 $0.0005), `gemini-3.1-flash-lite` |
| 번역, 요약 | `gemini-3.5-flash-lite` (빠름, 입력 $0.30, 출력 $2.50), `gemini-3.1-flash-lite` (입력 $0.25, 출력 $1.50) |

- Claude, OpenAI API 는 1.5.0 에서 뺐습니다 (Gemini Live 하나로 충분해서). 예전 설정에서 그쪽에 맡기던 작업은 Gemini 로 바뀌고,
  OS 비밀 보관함에 저장해 둔 예전 키는 지우지 않습니다.
- 가장 싸고 빠른 모델만 고를 수 있습니다. 요금은 유료 등급 기준이고, 글은 백만 토큰당 값입니다 (2026-12-10 기준).
  예전 설정에 다른 모델이 남아 있으면 위의 모델로 바꿉니다.
- 지연을 줄이려고 번역은 문장이 끝나자마자 보내고 써지는 대로 자막에 띄웁니다. 번역은 생각(thinking)을 끄거나
  가장 적게 하고, 요약만 조금 생각합니다.
- Gemini 무료 등급은 Flash Lite 를 1분에 15번, 하루 500번까지만 부를 수 있어 긴 회의의 번역에는 모자랄 수 있습니다.
  무료 등급에서 오래 쓰려면 아래의 Gemini Live 가 맞습니다.
- 말하는 도중의 미리 번역은 요청이 몇 배로 늘어 요금이 커지므로 기본으로 끕니다 (탭에서 켤 수 있음).
- 키는 OS 의 비밀 보관함(Windows 자격 증명 관리자, macOS 키체인, Linux Secret Service)에 저장하고 설정 파일에는 적지 않습니다.
  환경 변수 `GEMINI_API_KEY` (또는 `GOOGLE_API_KEY`) 도 읽습니다.
- API 가 계속 실패하면 번역은 이 PC 의 장치로 바꿔 이어 갑니다.
- 맡긴 작업의 글(번역, 요약)이나 말소리(받아 적기)는 Google 로 나가고, 유료 등급은 쓴 만큼 요금이 듭니다.
  처음 켤 때 한 번 더 묻습니다.
- **Gemini 무료 등급으로 보낸 내용은 Google 이 제품 개선에 쓸 수 있습니다.** 기밀 회의에는 결제를 연결한 프로젝트(유료 등급)의 키를 쓰세요.

### Gemini Live (실시간 통역)

메뉴 **모드 → Gemini Live** 를 고르거나 **클라우드 API** 탭 아래의 `Gemini Live` 를 켜면, 소리를 그대로
`gemini-4-live-translate` 로 보내 원문과 한국어 번역을 함께 받습니다. 이 PC 의 받아 적기, 번역 모델은 올리지 않습니다 (Gemini 키 필요).

- 번역은 말하는 도중부터 써지고, 문장이 끝나면 평균 1.2초, 길어도 2.4초 안에 확정됩니다
  (영어와 한국어가 섞인 녹음 47초를 실시간으로 보내 잰 값).
- 요금은 1분에 약 $0.037 (유료 등급)이고, 무료 등급은 요청 수 제한이 없어 긴 회의에도 씁니다 (2026-12-10 AI Studio 기준).
- 조용한 동안은 소리를 보내지 않습니다. 90초 넘게 조용하면 연결을 닫고, 다시 말하면 그 앞의 맥락을 이어 붙여 연결합니다.
- 통역이 두 문장을 한 문장으로 옮기면 두 원문을 한 줄로 합쳐 그 번역을 붙입니다 (번역이 한 줄씩 밀리지 않게).
- 한국어로 말한 문장은 원문만 적습니다. 사람(화자) 구분은 하지 않습니다.
- 설정의 `번역 지시 추가` 와 (켜 두었으면) 용어집을 통역에 함께 넘깁니다.
- 연결이 안 되거나 계속 끊기면 이 PC 의 엔진으로 바꿔 이어 갑니다. 요약은 지금 고른 대로 따로 합니다.

### 통역 소리 (이어폰으로 듣기)

메뉴 **통역 소리 듣기 (이어폰으로, 동시통역처럼)** 를 켜면 확정된 번역을 소리로 들려줍니다. 기본은 꺼져 있습니다.

- **이 PC 모드**: [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) 이 이 PC 의 CPU 에서 읽습니다
  (처음 켤 때 약 400MB 를 받을지 묻습니다. 받은 뒤에는 인터넷 없이).
  - 말한 사람의 목소리 높이를 재어 남녀를 가르고, 사람(`화자 1`, `화자 2` …)마다 높이가 가까운 목소리를 따로 붙입니다
    (남자 다섯, 여자 다섯). 말투, 감정까지 따라 하지는 않습니다.
  - 말이 끝나고 2초 안팎(가운데값 1.6초)이면 통역 소리가 들리기 시작합니다 (Core Ultra 7 356H, 번역 내장 GPU).
    번역이 다 끝나기를 기다리지 않고 끝난 문장부터 읽고, 소리는 OpenVINO 로 CPU 에서 문장마다 0.3초 안팎에 만듭니다.
    빠르게 이어 말해도 (1분에 186단어) 문장 끝에서 2초 안팎이면 들립니다. 단계별 시간은 [사용 설명서](docs/GUIDE.md#통역-소리-이어폰으로-듣기)에 있습니다.
  - 상대 말 빠르기에 맞춰 읽습니다 (빠른 말은 2.2배, 느린 말은 1.4배 안팎).
    그래도 밀리면 잠깐 더 빠르게 읽고, 6초 넘게 밀리면 밀린 문장은 버리고 새 문장부터 읽습니다 (자막에는 모두 남음).
    내 마이크(`나`)의 말은 읽지 않습니다.
  - 읽는 언어: 한국어, 영어, 일본어, 독일어, 프랑스어, 스페인어, 베트남어 (중국어는 못 읽습니다).
- **Gemini Live 모드**: 통역 모델이 번역을 소리로 보내 주므로 그 소리를 그대로 틀어 줍니다 (모델을 받지 않고, 요금도 더 들지 않음).
  - 말한 사람의 억양, 빠르기, 높낮이를 따릅니다. 다만 남녀가 가끔 어긋납니다
    (남녀가 번갈아 말한 시험 녹음에서 네 번 중 한 번은 여자 말을 낮은 목소리로 옮김).
  - 남녀를 확실히 맞추려면 메뉴 **통역 소리 장치, 크기 → Gemini Live: 이 PC 목소리** 를 고릅니다.
    번역은 Gemini 로 받고 읽기만 Supertonic 3 으로 합니다 (같은 시험 녹음에서 일곱 문장 모두 남녀가 맞음).
- **이어폰으로 들으세요.** 스피커로 틀면 통역 소리가 마이크로 다시 들어갑니다 (최근에 읽은 문장과 같은 말이 들어오면 버리기는 합니다).
- 통역 소리는 'PC 전체 소리(이 프로그램 제외)', 앱 하나만 받기에는 들어가지 않습니다. 새 Teams 처럼 회의 앱의 장치를 통째로 받을 때
  통역 소리가 같은 장치로 나가면 다시 받아 적히므로 내지 않고 알립니다. 회의 앱의 스피커를 `CABLE Input` 으로 정하고
  '회의 소리 듣기' 를 켜거나, 메뉴 **통역 소리 장치, 크기** 에서 다른 장치를 고르세요.
- **소리 크기**: 통역 소리는 회의 소리만큼 크게 나옵니다. 메뉴 **통역 소리 장치, 크기** 의 막대로 10\~200% 를 고릅니다
  (100% 를 넘겨도 찢어지지 않게 꼭대기만 부드럽게 누름).
- **빠르기는 상대에 맞춥니다**: 상대가 빨리 말하면 통역도 빨라지고, 천천히 말하면 느려집니다 (사람마다 따로 잼).
  같은 막대 메뉴의 **빠르기** 는 '상대보다 몇 배' 로, 기본 1.5배면 상대가 말한 시간의 3분의 2 동안 읽고 끝냅니다 (1\~3배).
  음높이는 그대로이고, 목소리 본래 빠르기보다 느리게는 읽지 않으며 4배를 넘지 않습니다
  (2.5배까지는 또렷하고 3배는 낱말이 가끔 뭉개지며, 3.5배부터는 알아듣기 어렵습니다).

## 쓰는 법

1. **Live Translator** 를 켭니다 (Windows 작업 표시줄, macOS 응용 프로그램, Ubuntu 프로그램 메뉴). 켜기만 해서는 녹음하지 않습니다.
2. 자막 창 가운데의 **● 기록 시작** (또는 `Ctrl+Alt+S`) 을 누르면 받아 적고 번역하며 기록합니다.
   저장 없이 자막만 보려면 옆의 **자막만** 을 누릅니다.
3. 노트 창(`Ctrl+Alt+N`) 위쪽의 콘솔에서 입력, 회의 소리, 언어, 모드를 바로 바꿉니다.
4. **기록 종료** 를 누르면 저장 방법을 고릅니다. 기록은 `~/.npu-caption/sessions` (Windows 는 `%USERPROFILE%\.npu-caption\sessions`) 에 남고 `지난 기록` 에서 다시 엽니다.

화면, 메뉴, 단축키, 설정은 [자세한 사용법](docs/GUIDE.md) 에 있습니다.

## 모드

| 모드 | 받아 적기 | 번역 | 요약 | 번역이 처음 보이기까지 | 확정 번역 (중앙값) |
|---|---|---|---|---|---|
| **절전** (기본) | 내장 GPU | 내장 GPU | 끔 | 말하는 도중 (평균 0.04초) | 약 3.1초 |
| **고성능** | 내장 GPU | RTX 5070 | NPU | 말하는 도중 (평균 0초) | 약 2.4초 |

여러 사람이 주고받는 실제 회의 녹음 3분을 실시간으로 흘려 잰 값입니다. 확정 번역은 문장이 끝나기를 기다렸다 고친 번역이 나오기까지의 시간이고,
그동안에는 미리 번역이 보입니다. 측정 방법과 모델 비교는 [측정과 모델 비교](docs/BENCHMARKS.md) 에 있습니다.

## 쓰는 모델

| 하는 일 | 모델 | 장치 |
|---|---|---|
| 말소리 구간 찾기 | [Silero VAD](https://github.com/snakers4/silero-vad) | CPU |
| 받아 적기 | [Whisper large-v3-turbo](https://huggingface.co/OpenVINO/whisper-large-v3-turbo-int8-ov) (OpenVINO int8), macOS 는 [whisper.cpp 8비트](https://huggingface.co/ggerganov/whisper.cpp) | Intel GPU, NPU 또는 CPU, macOS 는 Apple GPU |
| 번역 | [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf) (Google 공식 QAT 4비트 GGUF) + [MTP](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp) Vulkan, Metal | 내장 GPU, 외장 GPU 또는 CPU, macOS 는 Apple GPU |
| 번역 (NPU 를 고를 때) | [A.X 4.0 Light](https://huggingface.co/skt/A.X-4.0-Light) (OpenVINO int4 로 변환) | NPU |
| 요약, 제목 | [Qwen3-8B](https://huggingface.co/OpenVINO/Qwen3-8B-int4-cw-ov) (OpenVINO int4), NPU, Intel GPU 가 없으면 번역의 Gemma 4 | NPU, Intel GPU, 없으면 번역과 같은 GPU |
| 사람 구분 | [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) | Intel GPU 또는 CPU |
| 통역 소리 (고를 때만) | [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) (ONNX, 가중치는 OpenRAIL-M) | CPU (OpenVINO) |

각 모델과 엔진은 해당 저장소의 라이선스를 따릅니다.

## 개인정보

- 기본으로 받아 적기, 번역, 요약은 모두 이 PC 안에서 합니다. 인터넷은 설치할 때 모델과 엔진을 받고,
  새 판이 있는지 GitHub 에 묻는 데만 씁니다 (설정에서 끌 수 있음).
- 클라우드 API 를 켠 작업만 그 회사로 보냅니다 (위의 '클라우드 API'). Gemini Live 는 말소리를 Google 로 보냅니다.
  Gemini 무료 등급으로 보낸 내용은 Google 이 제품 개선에 쓸 수 있습니다.
- 기록(녹음, 글, 요약, 메모)은 `%USERPROFILE%\.npu-caption\sessions` 에만 저장되고, 녹음 저장은 설정에서 끌 수 있습니다.
- 자막만 모드의 글은 임시 폴더에 있다가 끝내면 지웁니다.

## 개발

```powershell
& "$env:USERPROFILE\.npu-caption\venv\Scripts\python.exe" -m unittest discover -s tests
```

- `run.bat` 은 콘솔 창과 함께 실행해 오류를 바로 보여 줍니다. `run.bat --file 강의.wav` 처럼 녹음 파일로도 시험할 수 있습니다.
- 코드를 고친 뒤 `install.ps1` 을 다시 실행하면 설치된 복사본이 바뀝니다.
- 파일 구성과 명령줄 옵션은 [자세한 사용법](docs/GUIDE.md#파일-구성) 에 있습니다.
