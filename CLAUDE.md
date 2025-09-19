# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Application Overview

This is a cutting-edge AI-powered image outpainting application called "Cora" that provides intelligent batch image resizing to multiple presets without black bars (cover mode). The app uses state-of-the-art AI outpainting with sophisticated dual focal point detection, seamless 7-level multiband color matching, and automated prompting to expand images to target dimensions while preserving content and maintaining visual consistency.

### Architecture

- **Framework**: FastAPI with embedded HTML/JavaScript frontend
- **Core Module**: `app/main.py` contains the web UI, API endpoints, and batch processing
- **Image Processing**: `app/image_ops.py` handles canvas expansion, multiple focal point detection methods, and masking
- **Job Processing**: `app/jobs.py` manages outpainting workflow, color matching, AI provider integration with fallback support
- **Configuration**: `app/settings.py` with Pydantic settings and `.env` file support

### Advanced Features

- **Multi-Provider AI Support**: Supports Replicate, FAL, and generic HTTP/JSON providers with automatic fallback
- **Dual Focal Point Detection**: Combines face detection (Haar cascades) + saliency analysis (OpenCV contrib) for optimal positioning
- **7-Level Multiband Blending**: Advanced LAB color space matching with Gaussian/Laplacian pyramid blending for seamless edges
- **Dual LLM Auto-prompting**: Palette/brightness analysis enhanced by OpenAI GPT-4o-mini or Google Gemini APIs
- **Batch ZIP Processing**: Upload multiple images and download results as organized ZIP files
- **Smart Canvas Expansion**: Three modes - gravity-based, single focal point, and dual focal point positioning
- **Enhanced Error Handling**: Comprehensive debugging with visible error messages and logging
- **Data URL Support**: Handles both HTTP URLs and base64 data URLs from AI providers
- **Multiple Platform Presets**: Instagram (1:1, 4:5, 9:16), YouTube (16:9), Pinterest (2:3), LinkedIn (1.91:1), and custom ratios

## Development Commands

### Setup and Running
```powershell
# Setup virtual environment and dependencies
.\run.ps1

# Manual setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run development server
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Testing and Quality
```bash
# No specific linting/testing commands found in the codebase
# Add pytest or other testing frameworks as needed
```

## Environment Configuration

Required `.env` variables:
- `PROVIDER`: Set to "replicate", "fal", or "generic" (default: "fal")
- `FAL_API_KEY`: For FAL AI provider
- `FAL_MODEL`: FAL model endpoint (default: "fal-ai/flux-pro/v1/fill")
- `REPLICATE_API_TOKEN`: For Replicate AI provider
- `REPLICATE_MODEL`: Replicate model name
- `REPLICATE_MODEL_VERSION`: Replicate model version
- `OPENAI_API_KEY`: Optional, for LLM-powered auto-prompting with GPT-4o-mini
- `GEMINI_API_KEY`: Optional, alternative LLM provider for auto-prompting
- `ALLOW_FALLBACK`: Enable automatic provider fallback (default: false)
- `RUNS_DIR`: Output directory (default: "runs")
- `HTTP_TIMEOUT`: Request timeout in seconds (default: 120)

## Project Structure

```
app/
├── __init__.py
├── main.py          # FastAPI app with embedded frontend
├── settings.py      # Pydantic configuration
├── jobs.py         # Core outpainting workflow and AI integration
└── image_ops.py    # Image processing utilities and focal point detection

runs/               # Output directory for processed images
requirements.txt    # Python dependencies
run.ps1            # Windows PowerShell startup script
```

## Key Technical Details

### Image Processing Pipeline
1. **Canvas Expansion**: Uses gravity-based or focal point positioning
2. **Mask Generation**: Creates masks for inpainting regions with dilation and feathering
3. **AI Outpainting**: Sends to configured provider (Replicate/FAL/generic)
4. **Color Matching**: Advanced LAB color space transfer with multiband blending
5. **Output**: Returns PNG with seamless extensions

### Advanced Focal Point Detection
**Single Focal Point Mode:**
1. Face detection using Haar cascades (highest priority)
2. Saliency detection using OpenCV contrib StaticSaliencyFineGrained (if available)
3. Sobel gradient-based center of mass analysis (fallback)

**Dual Focal Point Mode:**
1. Face detection + saliency detection (combines both points)
2. Center point + saliency detection (if no face found)
3. Calculates optimal positioning using midpoint of both focal points

### Color Matching PRO System
- Reinhard color transfer in LAB color space for perceptually uniform matching
- 7-level Gaussian/Laplacian pyramid multiband blending for seamless transitions
- Adaptive mask preparation with dilation (28px) and feathering (16px)
- Local statistics extraction from boundary regions for color harmonization
- Ring-based analysis around seam areas for optimal color continuity

### Intelligent Auto-Prompting System
- Palette extraction using K-means clustering (4 dominant colors)
- Brightness analysis for automatic lighting mood detection
- Dual LLM support: OpenAI GPT-4o-mini and Google Gemini Flash-1.5
- Generates technical prompts focusing on seamless continuation and style matching
- Automatic fallback between LLM providers for enhanced reliability

## API Endpoints

- `GET /`: Embedded web interface
- `POST /outpaint/image`: Process single image with outpainting

Parameters for `/outpaint/image`:
- `image`: Image file upload (supports multiple files for batch processing)
- `prompt`: Text prompt for AI generation
- `target_width`, `target_height`: Target canvas dimensions
- `gravity`: Positioning ("center", "top", "bottom", "left", "right")
- `focal`: Enable smart focal point detection (single or dual mode)
- `color_fix`: Enable color matching PRO with 7-level blending
- `auto_prompt`: Generate automatic prompts based on image analysis
- `use_llm`: Use LLM for prompt enhancement (OpenAI or Gemini)

The web interface at `http://127.0.0.1:8000` provides a complete dark-themed UI for uploading images, selecting presets, and configuring outpainting parameters with real-time preview and batch ZIP download.

## Critical Technical Notes

### Data URL Handling
The application correctly handles both HTTP URLs and data URLs (base64 encoded images) from AI providers. The `_download()` function in `app/jobs.py:30-40` automatically detects the URL type and processes accordingly:

```python
def _download(url: str) -> bytes:
    if url.startswith("data:"):
        # Handle data URLs (base64 encoded images)
        header, data = url.split(',', 1)
        return base64.b64decode(data)
    else:
        # Handle regular HTTP URLs
        r = requests.get(url, timeout=settings.HTTP_TIMEOUT, verify=False)
        r.raise_for_status()
        return r.content
```

### Provider Fallback System
When `ALLOW_FALLBACK=true`, the system automatically attempts alternative providers if the primary fails. This is particularly useful for reliability in production environments.

### Troubleshooting Common Issues

**FAL API Issues:**
- Ensure `FAL_API_KEY` is correctly set in `.env`
- Verify the model endpoint in `FAL_MODEL` setting
- Check for data URL vs HTTP URL handling in logs

**Focal Point Detection Failures:**
- OpenCV contrib required for saliency detection
- Falls back to gradient-based analysis if saliency fails
- Face detection requires sufficient face size (minimum 48x48 pixels)

**Color Matching Issues:**
- Requires sufficient boundary pixels for analysis
- Multiband blending may need adjustment for extreme aspect ratios
- Check mask dilation/feathering parameters in `_prepare_mask_for_blend()`