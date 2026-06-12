/**
 * V-JEPA2 Action Recognition Demo
 * Alpine.js application for vllm-omni World Model API
 */

function vjepa2App() {
  return {
    // UI state
    tab: 'upload',
    dragover: false,

    // Model state
    modelReady: false,
    modelName: '',
    modelDevice: '',

    // Session state
    streaming: false,
    sessionId: null,
    eventSource: null,

    // Results
    results: [],
    totalClips: 0,

    // Configuration
    topK: 3,
    numFrames: 16,
    stride: 16,

    // Head selection
    heads: [],
    selectedHead: '',

    // Upload state
    videoUrl: null,
    selectedFile: null,
    uploading: false,

    // RTSP state
    rtspUrl: '',

    // Camera state
    cameraStream: null,
    cameraAvailable: false,
    cameraError: '',

    // MoQ state
    moqPublishing: false,
    moqRelayUrl: '',
    moqBroadcastPath: '',

    // Recording timer
    recordingSeconds: 0,
    _recordingTimer: null,

    /**
     * Initialize the application
     */
    init() {
      this.checkModelReady();
      this.checkCameraAvailable();
      this.fetchHeads();
    },

    /**
     * Fetch available classification heads from backend
     */
    async fetchHeads() {
      try {
        const resp = await fetch('/api/v1/world/heads');
        if (!resp.ok) return;
        const data = await resp.json();
        this.heads = data.heads || [];
        const defaultHead = this.heads.find(h => h.is_default);
        this.selectedHead = defaultHead ? defaultHead.name : (this.heads[0]?.name || '');
      } catch {
        // Older backend without head support — leave heads empty
      }
    },

    /**
     * Check camera availability
     */
    async checkCameraAvailable() {
      if (!window.isSecureContext) {
        this.cameraError = 'Camera requires HTTPS';
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        this.cameraError = 'Camera API not available';
        return;
      }
      this.cameraAvailable = true;
      this.cameraError = '';
    },

    /**
     * Check if the model is ready
     */
    async checkModelReady() {
      try {
        // First check health
        const healthResp = await fetch('/api/health');
        if (!healthResp.ok) {
          this.modelReady = false;
          setTimeout(() => this.checkModelReady(), 3000);
          return;
        }

        // Then get model info from /v1/models
        const modelsResp = await fetch('/api/v1/models');
        if (modelsResp.ok) {
          const data = await modelsResp.json();
          if (data.data && data.data.length > 0) {
            const model = data.data[0];
            this.modelReady = true;
            // Extract short model name (e.g., "vjepa2-vitl" from "facebook/vjepa2-vitl-fpc16-256-ssv2")
            const fullName = model.id || 'V-JEPA2';
            const parts = fullName.split('/');
            const modelPart = parts[parts.length - 1];
            // Shorten to just the variant (e.g., "vjepa2-vitl")
            const shortMatch = modelPart.match(/vjepa2?-vit[lg]/i);
            this.modelName = shortMatch ? shortMatch[0] : modelPart.split('-').slice(0, 2).join('-');
            this.modelDevice = 'gpu';  // vLLM-Omni requires GPU
          } else {
            this.modelReady = false;
          }
        } else {
          this.modelReady = false;
        }
      } catch {
        this.modelReady = false;
      }
      if (!this.modelReady) {
        setTimeout(() => this.checkModelReady(), 3000);
      }
    },

    /**
     * Format milliseconds to time string
     */
    formatTime(ms) {
      const s = Math.floor(ms / 1000);
      const m = Math.floor(s / 60);
      const sec = s % 60;
      const frac = Math.floor((ms % 1000) / 100);
      return `${m}:${String(sec).padStart(2, '0')}.${frac}`;
    },

    /**
     * Format recording duration
     */
    formatDuration(seconds) {
      const m = Math.floor(seconds / 60);
      const s = seconds % 60;
      return `${m}:${String(s).padStart(2, '0')}`;
    },

    /**
     * Handle file selection
     */
    handleFileSelect(event) {
      const file = event.target.files[0];
      if (file) {
        this.selectedFile = file;
        this.videoUrl = URL.createObjectURL(file);
      }
    },

    /**
     * Handle file drop
     */
    handleDrop(event) {
      this.dragover = false;
      const file = event.dataTransfer.files[0];
      if (file && file.type.startsWith('video/')) {
        this.selectedFile = file;
        this.videoUrl = URL.createObjectURL(file);
      }
    },

    /**
     * Start processing based on current tab
     */
    async start() {
      this.results = [];
      this.sessionId = null;
      this.totalClips = 0;
      this.recordingSeconds = 0;

      if (this.tab === 'upload') {
        await this.startUpload();
      } else if (this.tab === 'camera') {
        await this.startCamera();
      } else if (this.tab === 'rtsp') {
        await this.startRtsp();
      }
    },

    /**
     * Stop current session
     */
    async stop() {
      this.streaming = false;
      this._stopRecordingTimer();
      this.stopCamera();

      if (this.eventSource) {
        this.eventSource.close();
        this.eventSource = null;
      }

      if (this.sessionId) {
        try {
          await fetch(`/api/v1/world/session/${this.sessionId}`, {
            method: 'DELETE'
          });
        } catch (e) {
          console.error('Failed to stop session:', e);
        }
        this.sessionId = null;
      }
    },

    /**
     * Upload and process a video file
     */
    async startUpload() {
      if (!this.selectedFile) return;

      this.uploading = true;
      this.streaming = true;

      try {
        // Upload the file
        const formData = new FormData();
        formData.append('file', this.selectedFile);

        const uploadResp = await fetch('/api/v1/world/upload', {
          method: 'POST',
          body: formData
        });

        if (!uploadResp.ok) {
          throw new Error('Upload failed');
        }

        const uploadData = await uploadResp.json();

        // Create session with uploaded file
        const sessionResp = await fetch('/api/v1/world/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            source: { type: 'file', uri: uploadData.uri },
            config: {
              num_frames: this.numFrames,
              stride: this.stride,
              top_k: this.topK
            },
            ...(this.selectedHead && { head: this.selectedHead })
          })
        });

        if (!sessionResp.ok) {
          throw new Error('Failed to create session');
        }

        const sessionData = await sessionResp.json();
        this.sessionId = sessionData.session_id;

        // Start listening for predictions
        this.startPredictionStream();

      } catch (error) {
        console.error('Upload error:', error);
        this.streaming = false;
      } finally {
        this.uploading = false;
      }
    },

    /**
     * Start camera capture via MoQ (Media over QUIC)
     *
     * Creates a world session, then activates the <moq-publish> web component
     * to stream camera video to the MoQ relay. The server subscribes to the
     * same broadcast path via GStreamer moqsrc for real-time inference.
     */
    async startCamera() {
      if (!window.isSecureContext) {
        this.cameraError = 'Camera requires HTTPS';
        return;
      }

      this.streaming = true;
      this.recordingSeconds = 0;
      this._startRecordingTimer();

      try {
        const sessionResp = await fetch('/api/v1/world/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            source: { type: 'moq' },
            config: {
              num_frames: this.numFrames,
              stride: this.stride,
              top_k: this.topK
            },
            ...(this.selectedHead && { head: this.selectedHead })
          })
        });

        if (!sessionResp.ok) {
          throw new Error('Failed to create camera session');
        }

        const sessionData = await sessionResp.json();
        this.sessionId = sessionData.session_id;

        // Fetch MoQ relay certificate fingerprint for WebTransport
        // (proxied through nginx to avoid mixed-content blocking)
        const fpResp = await fetch('/moq/certificate.sha256');
        const fpHex = (await fpResp.text()).trim();
        const fpBytes = new Uint8Array(fpHex.match(/.{2}/g).map(b => parseInt(b, 16)));

        // Always use browser's hostname — the server returns an internal
        // container hostname (moq-relay) that the browser can't resolve
        const relayUrl = `https://${location.hostname}:4443`;
        this.moqBroadcastPath = sessionData.moq_broadcast_path
          || `${this.sessionId}.hang`;

        console.log('[MoQ] relay:', relayUrl, 'broadcast:', this.moqBroadcastPath);

        // Create <moq-publish> programmatically so we can inject the
        // certificate fingerprint before the connection starts
        const pub = document.createElement('moq-publish');
        console.log('[MoQ] moq-publish element:', pub.constructor.name, 'connection:', pub.connection);
        pub.setAttribute('video', '');
        pub.setAttribute('source', 'camera');
        pub.setAttribute('name', this.moqBroadcastPath);
        pub.style.cssText = 'position:absolute;top:0;left:0;width:100%;height:100%';
        const video = document.createElement('video');
        video.autoplay = true;
        video.muted = true;
        video.playsInline = true;
        video.className = 'preview';
        pub.appendChild(video);

        // Set fingerprint BEFORE adding to DOM (connectedCallback triggers connect)
        if (pub.connection) {
          pub.connection.webtransport = {
            serverCertificateHashes: [{ algorithm: 'sha-256', value: fpBytes.buffer }]
          };
          pub.connection.url.set(new URL(relayUrl));
          console.log('[MoQ] fingerprint and URL injected into moq-publish');
        } else {
          console.error('[MoQ] pub.connection is undefined — element not upgraded?');
        }

        // Insert into DOM (after the existing preview video, which is hidden via x-show)
        const container = this.$refs.cameraContainer;
        container.appendChild(pub);
        this._moqPublishEl = pub;

        this.moqPublishing = true;
        this.startPredictionStream();

      } catch (error) {
        console.error('Camera session error:', error);
        this.streaming = false;
        this.moqPublishing = false;
        this._stopRecordingTimer();
        this.stopCamera();
      }
    },

    /**
     * Start RTSP stream
     */
    async startRtsp() {
      if (!this.rtspUrl) return;

      this.streaming = true;
      this.recordingSeconds = 0;
      this._startRecordingTimer();

      try {
        const sessionResp = await fetch('/api/v1/world/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            source: { type: 'rtsp', uri: this.rtspUrl },
            config: {
              num_frames: this.numFrames,
              stride: this.stride,
              top_k: this.topK
            },
            ...(this.selectedHead && { head: this.selectedHead })
          })
        });

        if (!sessionResp.ok) {
          throw new Error('Failed to connect to RTSP stream');
        }

        const sessionData = await sessionResp.json();
        this.sessionId = sessionData.session_id;

        this.startPredictionStream();

      } catch (error) {
        console.error('RTSP connection error:', error);
        this.streaming = false;
        this._stopRecordingTimer();
      }
    },

    /**
     * Start SSE stream for predictions
     */
    startPredictionStream() {
      if (!this.sessionId) return;

      if (this.eventSource) {
        this.eventSource.close();
      }

      const url = `/api/v1/world/session/${this.sessionId}/predictions`;
      this.eventSource = new EventSource(url);

      this.eventSource.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);

          if (data.status === 'ended') {
            this.streaming = false;
            this._stopRecordingTimer();
            this.eventSource.close();
            this.eventSource = null;
            return;
          }

          if (data.error) {
            console.error('Prediction error:', data.error);
            return;
          }

          if (data.prediction) {
            this.addPrediction(data.prediction);
          }

          if (data.clips_queued) {
            this.totalClips = data.clips_queued;
          }
        } catch (e) {
          console.error('Failed to parse prediction:', e);
        }
      };

      this.eventSource.onerror = () => {
        this.streaming = false;
        this._stopRecordingTimer();
        this.sessionId = null;
      };
    },

    /**
     * Add a prediction to results
     */
    addPrediction(prediction) {
      // Transform prediction format if needed
      const result = {
        timestamp_ms: prediction.timestamp_ms || (prediction.timestamp_ns ? prediction.timestamp_ns / 1000000 : 0),
        frame_range: prediction.frame_range || prediction.frames,
        predictions: prediction.labels || prediction.predictions || [],
        thumbnail: prediction.thumbnail || null
      };

      this.results.push(result);

      this.$nextTick(() => {
        const list = document.querySelector('.results-list');
        if (list) list.scrollTop = list.scrollHeight;
      });
    },

    /**
     * Stop camera stream and MoQ publisher
     */
    stopCamera() {
      this.moqPublishing = false;
      this.moqBroadcastPath = '';

      if (this._moqPublishEl) {
        this._moqPublishEl.connection.close();
        this._moqPublishEl.remove();
        this._moqPublishEl = null;
      }

      if (this.cameraStream) {
        this.cameraStream.getTracks().forEach(t => t.stop());
        this.cameraStream = null;
      }
    },

    /**
     * Start recording timer
     */
    _startRecordingTimer() {
      this._recordingTimer = setInterval(() => {
        this.recordingSeconds++;
      }, 1000);
    },

    /**
     * Stop recording timer
     */
    _stopRecordingTimer() {
      if (this._recordingTimer) {
        clearInterval(this._recordingTimer);
        this._recordingTimer = null;
      }
    }
  };
}
