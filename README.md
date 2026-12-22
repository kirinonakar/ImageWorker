# ImageWorker

Windows x64용 Rust + GPUI 이미지 및 동영상 생성 앱입니다. 추론은 stable-diffusion.cpp와 GGML CUDA가 담당합니다. Python, ComfyUI 서버, 인터넷 연결 없이 실행합니다.

## 실행

1. 배포 폴더의 `ImageWorker.exe`를 실행합니다. 같은 폴더에 `iw.exe`, `stable-diffusion.dll`, `tokenizer_qwen3.5.json`을 둡니다. 이 빌드는 RTX 5090용 SM120a입니다. CUDA 13의 cuBLAS와 cuBLASLt, MSVC 런타임이 필요합니다. 기본 CUDA 검색 경로는 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64`입니다. 다른 설치 경로는 PATH에 추가합니다.
2. 기본 모델 폴더는 `D:\ComfyUI_windows_portable\ComfyUI\models`입니다. 상단 **모델 폴더**로 변경하거나 같은 폴더를 다시 선택해 새로 읽습니다. 모델 파일은 복사하거나 수정하지 않습니다. 체크포인트, 분리 가중치, LoRA는 하위 폴더까지 검색합니다. 모델 이름 및 폴더로 계열을 판별하므로 파일을 임의로 바꾼 경우 목록이나 짝이 달라질 수 있습니다.
3. 왼쪽 모델 이름을 눌러 검색합니다. 마지막으로 선택한 모델은 다음 실행에도 유지됩니다. 모델을 변경하면 파일별 저장 설정, 없으면 계열 기본값이 적용됩니다. **모델 설정 저장**과 **기본값 복원**은 현재 모델에만 적용됩니다. 샘플러·스케줄러에 `auto`를 입력하면 엔진이 선택합니다. 시드 -1은 무작위입니다.
4. 프롬프트를 입력하고 **생성** 또는 Ctrl+Enter를 누릅니다. 제외할 내용의 기본값은 `blurry ugly bad`입니다. **Enhance**를 켜면 모델의 LLM 텍스트 인코더로 짧은 프롬프트를 장면 캡션으로 다시 씁니다. 연속 생성에서 시드는 한 장씩 1 증가합니다. 결과는 기본으로 실행 파일 옆 `output`에 저장되며 상단 **출력 폴더**로 변경할 수 있습니다. 하단 썸네일을 누르면 다음 편집의 입력으로 사용합니다. 동영상은 첫 프레임 아래 **동영상 열기**로 재생합니다.
5. 이미지 크기는 megapixel 단위로 입력하고 아래 목록에서 화면 비율을 고릅니다. **가로**를 켜면 가로 비율, 끄면 세로 비율 목록이 표시됩니다(1:1은 항상 표시). 비율마다 모양과 픽셀 수가 표시되며 픽셀은 32의 배수로 맞춰집니다. 사용자 비율은 `16:9`, `2.35`처럼 직접 입력합니다. **이미지 열기**로 PNG, JPEG, WebP를 불러오거나 창으로 파일을 드래그합니다. **입력 크기에 맞추기**는 원본 크기에 가까운 지원 해상도를 적용합니다. 전체를 바꾸거나 원본 뷰에서 사각형을 드래그합니다. 정밀 선택은 **마스크 열기**로 흑백 이미지를 지정합니다. 흰색은 변경, 검정은 유지, 회색은 비례 합성합니다. 입력과 마스크는 설정한 출력 크기에 맞춥니다. 원본 크기를 유지하려면 출력 크기를 일치시키세요. 선택 밖은 리사이즈된 RGB 원본으로 복원합니다. 사각형 선택은 경계 안쪽에서 주변의 색과 밝기 차이를 보정하며 부드럽게 합성합니다. 바꿀 대상 주위에 여백을 조금 남기면 경계에서 원본과 겹치는 부분을 줄일 수 있습니다. 픽셀 보존에는 PNG 또는 무손실 WebP를 사용하세요. JPEG는 손실 압축입니다.
6. LoRA를 여러 개 추가하고 개별 강도를 지정할 수 있습니다. Wan 2.2에서 고노이즈용 LoRA는 **High**를 켭니다. 모델과 맞는 LoRA를 선택하세요. 계열이 다른 가중치나 특수 어댑터는 동작하지 않을 수 있습니다.

## 모델과 설정

| 모델 | 기본 스텝 / CFG | 연결 방식 |
|---|---:|---|
| SDXL | 25 / 5.5 | checkpoints/SDXL 통합 모델 또는 sdxl-inpaint + CLIP L/G + SDXL VAE |
| Ideogram 4.6 | 12 / 1 | Qwen3-VL 8B + FLUX.2 VAE |
| MOSS-Image SFT | 20 / 3 | Qwen3.5 9B + FLUX.2 VAE + Qwen3.5 토크나이저 |
| Qwen-Image 2.1 | 20 / 6 | Qwen3-VL 8B + 전용 2.1 VAE |
| Z-Image Turbo | 8 / 1 | Qwen3 4B + ae |
| FLUX.1 dev | 20 / 1 | CLIP L + T5 XXL + ae |
| FLUX.3 Image Klein | 16 / 1 | Qwen3-VL 4B + FLUX.2 VAE |
| Krea 2 Turbo | 8 / 1 | Qwen3-VL 4B + Wan 2.1 VAE |
| `p_h3_image` | 8 / 1 | FL2VA + P-H3 Image LoRA, er_sde, 3360×2496 |
| `pika_h3_flex_fl2va` | 6 / 1 | FL2VA + Pika Flex LoRA, lcm, 첫 프레임 기준 0.6MP |
| `pika_h3_flex_ref2va` | 6 / 1 | REF2VA + Pika Flex LoRA, lcm, 1344×768 |
| MiniMax-H3 Image | 6 / 1 | P-H3 인코더 + MiniMax-H3 Image VAE |
| MiniMax-H3 FL2VA / REF2VA | 20 / 1 | P-H3 인코더 + 영상·오디오 VAE |
| Wan 2.2 A14B | 20 / 3.5 | T2V 또는 I2V의 High/Low 쌍 + UMT5 XXL + Wan 2.1 VAE |

세 워크플로 모델은 해당 LoRA 파일이 있으면 별도 항목으로 표시됩니다. 기본 LoRA 강도는 1이며 기본 스텝 수와 스케줄러 `auto`를 함께 사용하면 워크플로의 수동 시그마 배열을 적용합니다. Pika 두 모델은 24fps, 124프레임입니다. FL2VA는 입력이 없으면 1344×768을 사용합니다. P-H3의 별도 프롬프트 업샘플러는 포함되지 않습니다.

이미지는 기본 1024×1024입니다. SD 1.5는 512×512입니다. SDXL, Z-Image, FLUX.1 등은 초기 이미지와 변경 강도를 사용합니다. 전용 인페인트 모델에는 마스크가 필요합니다. Ideogram, MOSS, Qwen, FLUX.3, Krea, MiniMax-H3 Image는 입력을 참조 이미지로 전달합니다. 이 경우 변경 강도는 쓰이지 않으며 사각형을 선택하면 모델에 위치와 주변 조명·원근·질감을 맞추라는 지시를 추가합니다. 정확한 영역 제한은 결과 합성 단계에서 적용합니다. 모델별 편집 능력과 필요 LoRA가 다릅니다. 프롬프트 **Enhance**는 모델이 이미 쓰는 LLM 텍스트 인코더를 생성 모드로 실행합니다(lm_head 가중치가 있는 인코더만 지원하며, 별도 텍스트 인코더나 외부 API는 쓰지 않습니다).

동영상 인코딩에는 PATH의 FFmpeg가 필요합니다. MP4는 H.264와 가능한 경우 AAC, 애니메이션 WebP와 AVIF는 무음입니다. MiniMax-H3는 기본 864×480, 56프레임, 24fps, Wan은 832×480, 81프레임, 16fps입니다. 모델이 지원하는 길이에 맞춰 실제 프레임 수가 달라질 수 있습니다. Wan T2V는 입력 없이, I2V는 첫 프레임을 열어 사용합니다. MiniMax FL2VA는 텍스트 또는 첫 프레임, REF2VA는 참조 이미지 용도입니다.

## 메모리와 속도

- 창이 열릴 때 폴더 검색을 백그라운드에서 진행합니다. 첫 생성 요청에만 추론 프로세스와 CUDA를 시작합니다. 처음에는 디스크에서 수~수십 GB를 읽는 시간이 추가됩니다.
- 같은 세션에서 모델, LoRA, 메모리 한도, 어텐션 설정이 같으면 컨텍스트와 프롬프트 캐시를 재사용합니다. 10분간 요청이 없으면 추론 프로세스가 종료됩니다. GUI의 **메모리 정리**는 실행 중인 작업이 끝난 다음 적용됩니다. **중지**는 다음 진행 이벤트에서 취소합니다. 편집기와 미리보기 자체 메모리는 창을 닫을 때까지 남습니다.
- VRAM 값은 GiB입니다. 기본 -1.5는 여유 공간을 남기고, 0은 장치의 가용량을 따르며 양수는 관리 대상 메모리의 상한입니다. 엔진은 필요한 가중치를 RAM으로 이동하고 구간별로 GPU에 전송합니다. 드라이버 및 임시 버퍼가 있어 작업 관리자의 사용량과 다를 수 있습니다. 작업 공간 자체가 부족하면 해상도나 프레임 수를 낮추고 VAE 타일링을 켜세요.
- 기본 Flash Attention을 사용합니다. Sage 3는 Blackwell FP4 어텐션을 사용하며 출력이 달라질 수 있습니다. CFG 병렬은 VRAM이 충분하고 CFG가 1보다 클 때 비교해 보세요. 속도는 모델별로 다릅니다.
- GUI, CLI 단일 실행, MCP 연결은 별도 세션입니다. 각각 동시에 실행하면 모델이 중복 로드될 수 있습니다. CLI 단발 실행은 결과 저장 직후 종료합니다. 캐시를 유지하려면 `--count`, `batch` 또는 MCP를 사용하세요.

## CLI

배포 폴더에서 PowerShell로 실행합니다. `--root`로 모델 폴더를, `--output-dir`로 출력 폴더를 해당 실행에서만 임시 변경할 수 있습니다. `IMAGEWORKER_HOME` 환경 변수로 설정 및 기본 출력 위치를 바꿀 수 있습니다.

```powershell
.\iw.exe models
.\iw.exe loras
.\iw.exe upscalers
.\iw.exe defaults z_image_turbo
.\iw.exe generate --help
.\iw.exe upscale -i photo.png -m RealESRGAN_x4plus.safetensors --scale 2 -o big.png
.\iw.exe generate -m z_image_turbo -p "A red lighthouse by the sea" --seed 99 --count 2
.\iw.exe generate -m juggernaut -p "A yellow sailboat" -i input.png --region 150,300,680,500 --strength 0.8 -o edit.png
.\iw.exe generate -m sdxl-inpaint -p "A yellow sailboat" -i input.png --mask mask.png -o detail.webp
.\iw.exe generate -m juggernaut -p "A seaside village" --lora "Hyper-SDXL-8steps-CFG-lora.safetensors:0.8" --steps 8 -o village.jpg
.\iw.exe generate -m wan2.2_t2v -p "Waves breaking on a rocky shore" --frames 33 -o coast.mp4
.\iw.exe generate -m wan2.2_i2v -p "Clouds drifting" -i input.png -o clouds.webp
.\iw.exe generate -m ref2va -p "A lighthouse in the wind" -i input.png -o coast.avif
```

모델명은 전체 ID 또는 유일하게 일치하는 일부 문자열입니다. 파일을 덮어쓰지 않습니다. `-o`를 생략하면 고유 이름으로 저장합니다. 형식을 생략하고 경로를 지정하면 확장자를 따릅니다. `--sage`, `--batched-cfg`, `--tile`, `--vram 12`도 지원합니다.

업스케일은 `upscale_models`·`upscalers`·`esrgan` 폴더(RealESRGAN, MoSR)와 `diffusion_models`의 Kandinsky ImageSR을 자동으로 찾습니다. `generate`에는 `--upscale <id>`와 `--upscale-scale <배율>`(0이면 모델 기본 배율)을, 별도 실행에는 `iw.exe upscale -i 입력 -m <id> --scale <배율>`을 사용합니다. 모델 파일이 지원 아키텍처가 아니면 목록에 나오지 않습니다(예: DAT, SwinIR, HAT).

Kandinsky ImageSR 2.0은 공식 가중치와 ComfyUI용 BF16 및 FP8 파일을 변환 없이 읽습니다. FLUX VAE(`ae.safetensors`)가 필요합니다. 19개 시점만 저장된 모델은 1배 보정에서 사용 가능한 최소 노이즈 값(0.07)을 사용합니다. 2배와 4배는 기존 설정을 유지합니다.

`iw.exe batch`의 표준 입력에 한 줄에 하나씩 JSON 요청을 보냅니다. 요청의 `output`으로 저장 파일을, `output_dir`로 자동 이름 저장 폴더를 지정할 수 있습니다. `clear` 한 줄은 해당 세션의 추론 메모리를 정리합니다.

```json
{"model":"flux3-image","prompt":"A sunny harbour","settings":{"width":1024,"height":1024,"seed":123}}
{"model":"flux3-image","prompt":"Replace the boat with a canoe","input":"input.png","region":[10,20,400,300],"settings":{"format":"webp"}}
```

## MCP

MCP 클라이언트의 stdio 서버 설정 예시입니다. GUI 툴바의 **MCP 설정**을 누르면 현재 실행 파일 위치 기준의 같은 JSON을 표시하고 **JSON 복사**로 클립보드에 복사할 수 있습니다. 실행 파일 위치가 다르면 경로를 수정합니다.

```json
{
  "mcpServers": {
    "imageworker": {
      "command": "D:/ImageWorker/dist/iw.exe",
      "args": ["mcp"]
    }
  }
}
```

도구는 `models`, `loras`, `upscalers`, `upscale`, `generate`, `release_memory`입니다. `generate`의 `settings`에는 `upscale`(업스케일 모델 id)과 `upscale_scale`이 추가되었고, `upscale`은 `input`, `model`, `scale`, `output`, `output_dir`, `format`, `vram`을 받습니다. `generate`의 인수는 위 batch JSON과 같습니다. 입력·출력 경로에는 절대 경로를 권장합니다. MCP `generate`도 `output`(저장 파일)과 `output_dir`(자동 이름 저장 폴더)을 받을 수 있으며, 생략하면 앱의 output 또는 서버 시작 시 `--output-dir`로 지정한 폴더에 저장하고 경로와 시드, 해상도, 시간, 캐시 재사용 여부를 반환합니다. 모델 목록과 설정은 서버 시작 시 읽습니다. 파일이나 프리셋을 변경하면 MCP 서버를 재시작하세요.

## 소스 빌드

Windows x64, Rust 1.100.1 MSVC, Visual Studio 2026 Community의 MSVC 14.44 및 Ninja, CMake, CUDA Toolkit 13.0, Git, FFmpeg와 FFprobe를 사용합니다. 소스 루트에서 `.\build.ps1 -Test`를 실행합니다. 첫 빌드에는 네트워크가 필요합니다. `native` 폴더는 백업하지 않아도 되며 없거나 손상되면 `build.ps1`이 stable-diffusion.cpp를 다시 클론해 `stable-diffusion.patch`와 `kandinsky.patch`를 적용합니다. 네이티브 엔진을 다시 빌드하려면 `-RebuildNative`를 추가합니다. `tests/live-mcp.ps1`은 실제 GPU로 Z-Image Turbo 세 장을 생성하며 캐시 및 60초 만료를 검사합니다.

엔진은 [stable-diffusion.cpp b76a6c3](https://github.com/leejet/stable-diffusion.cpp/tree/b76a6c3a84194cfbfd3cc36c368a825c40129e48)와 해당 버전의 GGML, CUTLASS입니다. 토크나이저는 [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/main/tokenizer)에서 받습니다. 모델 가중치는 포함하지 않으며 각 모델의 사용 조건을 따릅니다.