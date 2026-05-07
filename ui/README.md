# V-JEPA Web UI

Web interface for the vllm-omni V-JEPA action recognition demo.

## Features

- **Video Upload**: Drag-and-drop or select video files (up to 500MB)
- **RTSP Streams**: Connect to IP cameras and RTSP sources
- **Browser Camera**: Stream directly from your webcam (Chrome 114+ required)
- **Real-time Predictions**: View action recognition results as they stream

## Architecture

```
Browser ──┬── File Upload ──> POST /api/v1/world/upload ──> vllm-omni
          │
          ├── RTSP URL ─────> POST /api/v1/world/session ──> vllm-omni
          │                                                      │
          └── Camera ───────> WebTransport ──> MoQ Server ───────┤
                                                                 │
                             SSE predictions <───────────────────┘
```

## Quick Start

### Building

```bash
# Build UI container
./build.sh ui

# Build and test
./build.sh test-ui
```

### Running with Docker Compose

```yaml
services:
  vllm-omni:
    image: quay.io/fzdarsky/vllm-omni-jepa-cuda:latest
    command: serve facebook/vjepa2-vitl-fpc16-256-ssv2 --omni --host 0.0.0.0 --port 8080
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  ui:
    image: quay.io/fzdarsky/vllm-omni-ui:latest
    ports:
      - "8080:8080"
    depends_on:
      - vllm-omni
```

### Running Standalone (Development)

```bash
# Start vllm-omni backend
vllm serve facebook/vjepa2-vitl-fpc16-256-ssv2 --omni --port 8080

# Serve UI with a simple HTTP server (for development)
cd ui/static
python -m http.server 3000
```

Note: The standalone approach requires updating the API URLs in `app.js` to point directly to the vllm-omni server instead of using the `/api/` proxy path.

## Configuration

The UI allows configuring inference parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Frames per clip | 16 | Number of frames in each prediction window |
| Frame stride | 8 | Frames to advance between predictions |

Click the gear icon in the header to access settings. Configuration can only be changed when no session is active.

## Browser Compatibility

| Feature | Chrome | Firefox | Safari | Edge |
|---------|--------|---------|--------|------|
| File Upload | Yes | Yes | Yes | Yes |
| RTSP Stream | Yes | Yes | Yes | Yes |
| Camera (WebCodecs) | 114+ | No | No | 114+ |

Camera streaming requires WebCodecs API support, currently only available in Chromium-based browsers.

## API Endpoints

The nginx proxy routes `/api/*` to the vllm-omni backend:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Server health check |
| `/api/v1/world/upload` | POST | Upload video file |
| `/api/v1/world/session` | POST | Create inference session |
| `/api/v1/world/session/{id}/predictions` | GET | SSE prediction stream |
| `/api/v1/world/session/{id}` | DELETE | Stop session |

## File Structure

```
ui/
├── Containerfile       # nginx container build
├── nginx.conf          # Reverse proxy configuration
├── static/
│   ├── index.html      # Alpine.js single-page app
│   ├── app.js          # Application logic
│   └── style.css       # Dark theme styling
└── README.md           # This file
```

## Development

The UI uses [Alpine.js](https://alpinejs.dev/) for reactivity without a build step. Edit files directly and refresh the browser.

### Key Components

- **app()**: Main Alpine.js component with all state and methods
- **Status bar**: Shows connection status, errors, and progress
- **Config panel**: Model configuration (frames, stride)
- **Tabs**: Switch between Upload, RTSP, and Camera modes
- **Predictions list**: Real-time display of action recognition results

### Adding Features

1. Add state variables to the `app()` return object
2. Add methods for user interactions
3. Update HTML with Alpine directives (`x-show`, `@click`, etc.)
4. Add CSS styles as needed

## Troubleshooting

**"Server connection lost"**: The vllm-omni backend is not reachable. Check that:
- The backend container is running
- The nginx upstream configuration matches your deployment
- Network connectivity between containers

**Camera not working**: Requires Chrome 114+ with WebCodecs support. Check:
- Browser version and compatibility
- Camera permissions granted
- No other application using the camera

**Upload fails**: Check:
- File size under 500MB limit
- File is a valid video format
- Backend has sufficient storage space
