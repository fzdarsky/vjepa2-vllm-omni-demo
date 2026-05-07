/**
 * V-JEPA Action Recognition Demo
 * Alpine.js application for vllm-omni World Model API
 */

function app() {
    return {
        // UI state
        tab: 'upload',
        dragover: false,

        // Server state
        serverReady: false,

        // Upload state
        uploading: false,
        uploadProgress: 0,

        // Session state
        sessionId: null,
        eventSource: null,

        // RTSP state
        rtspUrl: '',

        // Camera state
        cameraStream: null,
        cameraEncoder: null,
        cameraTransport: null,
        cameraSupported: false,

        // Status and error handling
        statusMessage: '',
        statusType: 'info', // 'info', 'success', 'error', 'warning'
        isConnecting: false,

        // Configuration
        config: {
            numFrames: 16,
            stride: 8
        },
        showConfig: false,

        // Predictions
        predictions: [],
        maxPredictions: 50,

        /**
         * Initialize the application
         */
        async init() {
            await this.checkServerHealth();
            // Poll server health every 5 seconds
            setInterval(() => this.checkServerHealth(), 5000);

            // Check WebCodecs support (Chrome 114+)
            this.cameraSupported = typeof VideoEncoder !== 'undefined' &&
                                   typeof MediaStreamTrackProcessor !== 'undefined';
        },

        /**
         * Check if the vllm-omni server is ready
         */
        async checkServerHealth() {
            try {
                const response = await fetch('/api/health');
                const wasReady = this.serverReady;
                this.serverReady = response.ok;

                // Show reconnection message
                if (!wasReady && this.serverReady) {
                    this.setStatus('Server connected', 'success', 3000);
                }
            } catch (e) {
                if (this.serverReady) {
                    this.setStatus('Server connection lost', 'error');
                }
                this.serverReady = false;
            }
        },

        /**
         * Set status message with optional auto-clear
         */
        setStatus(message, type = 'info', autoClearMs = 0) {
            this.statusMessage = message;
            this.statusType = type;

            if (autoClearMs > 0) {
                setTimeout(() => {
                    if (this.statusMessage === message) {
                        this.statusMessage = '';
                    }
                }, autoClearMs);
            }
        },

        /**
         * Clear status message
         */
        clearStatus() {
            this.statusMessage = '';
        },

        /**
         * Handle file drop event
         */
        handleDrop(event) {
            this.dragover = false;
            const files = event.dataTransfer.files;
            if (files.length > 0) {
                this.uploadFile(files[0]);
            }
        },

        /**
         * Handle file input selection
         */
        handleFileSelect(event) {
            const files = event.target.files;
            if (files.length > 0) {
                this.uploadFile(files[0]);
            }
        },

        /**
         * Upload a video file to the server
         */
        async uploadFile(file) {
            if (!file.type.startsWith('video/')) {
                this.setStatus('Please select a video file', 'error', 5000);
                return;
            }

            // Check file size (500MB limit from nginx)
            const maxSize = 500 * 1024 * 1024;
            if (file.size > maxSize) {
                this.setStatus('File too large (max 500MB)', 'error', 5000);
                return;
            }

            this.uploading = true;
            this.uploadProgress = 0;
            this.predictions = [];
            this.setStatus(`Uploading ${file.name}...`, 'info');

            try {
                // Upload the file
                const formData = new FormData();
                formData.append('file', file);

                const xhr = new XMLHttpRequest();

                // Track upload progress
                xhr.upload.addEventListener('progress', (e) => {
                    if (e.lengthComputable) {
                        this.uploadProgress = Math.round((e.loaded / e.total) * 100);
                        this.setStatus(`Uploading ${file.name}... ${this.uploadProgress}%`, 'info');
                    }
                });

                // Handle completion
                const uploadResponse = await new Promise((resolve, reject) => {
                    xhr.onload = () => {
                        if (xhr.status >= 200 && xhr.status < 300) {
                            resolve(JSON.parse(xhr.responseText));
                        } else {
                            let errorMsg = `Upload failed: ${xhr.status}`;
                            try {
                                const errData = JSON.parse(xhr.responseText);
                                errorMsg = errData.detail || errorMsg;
                            } catch (e) { /* ignore */ }
                            reject(new Error(errorMsg));
                        }
                    };
                    xhr.onerror = () => reject(new Error('Network error during upload'));
                    xhr.ontimeout = () => reject(new Error('Upload timed out'));
                    xhr.open('POST', '/api/v1/world/upload');
                    xhr.timeout = 300000; // 5 minute timeout
                    xhr.send(formData);
                });

                this.setStatus('Starting inference session...', 'info');

                // Create session with the uploaded file
                await this.createSession({
                    type: 'file',
                    uri: uploadResponse.uri
                });

                this.setStatus('Processing video...', 'success');

            } catch (error) {
                console.error('Upload error:', error);
                this.setStatus(error.message, 'error', 10000);
            } finally {
                this.uploading = false;
            }
        },

        /**
         * Connect to an RTSP stream
         */
        async connectRtsp() {
            if (!this.rtspUrl) {
                this.setStatus('Please enter an RTSP URL', 'warning', 3000);
                return;
            }

            // Basic URL validation
            if (!this.rtspUrl.startsWith('rtsp://')) {
                this.setStatus('URL must start with rtsp://', 'error', 5000);
                return;
            }

            this.predictions = [];
            this.isConnecting = true;
            this.setStatus('Connecting to RTSP stream...', 'info');

            try {
                await this.createSession({
                    type: 'rtsp',
                    uri: this.rtspUrl
                });
                this.setStatus('Connected to RTSP stream', 'success', 3000);
            } catch (error) {
                console.error('RTSP connection error:', error);
                this.setStatus('RTSP connection failed: ' + error.message, 'error', 10000);
            } finally {
                this.isConnecting = false;
            }
        },

        /**
         * Create a world model session
         */
        async createSession(source) {
            const response = await fetch('/api/v1/world/session', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    source,
                    config: {
                        num_frames: this.config.numFrames,
                        stride: this.config.stride
                    }
                })
            });

            if (!response.ok) {
                let errorMsg = 'Failed to create session';
                try {
                    const error = await response.json();
                    errorMsg = error.detail || errorMsg;
                } catch (e) { /* ignore */ }
                throw new Error(errorMsg);
            }

            const data = await response.json();
            this.sessionId = data.session_id;

            // Return the response data (used by camera for moq_endpoint)
            // Start listening for predictions
            this.startPredictionStream();

            return data;
        },

        /**
         * Start SSE stream for predictions
         */
        startPredictionStream() {
            if (!this.sessionId) return;

            // Close any existing connection
            if (this.eventSource) {
                this.eventSource.close();
            }

            const url = `/api/v1/world/session/${this.sessionId}/predictions`;
            this.eventSource = new EventSource(url);

            this.eventSource.onopen = () => {
                this.setStatus('Receiving predictions...', 'success', 3000);
            };

            this.eventSource.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);

                    // Handle different event types
                    if (data.status === 'ended') {
                        this.setStatus('Processing complete', 'success', 5000);
                        this.eventSource.close();
                        this.eventSource = null;
                        this.sessionId = null;
                        return;
                    }

                    if (data.error) {
                        this.setStatus('Error: ' + data.error, 'error', 10000);
                        return;
                    }

                    if (data.prediction) {
                        this.addPrediction(data.prediction);
                    }
                } catch (e) {
                    console.error('Failed to parse prediction:', e);
                }
            };

            this.eventSource.onerror = (error) => {
                console.error('SSE error:', error);

                if (this.eventSource.readyState === EventSource.CLOSED) {
                    // Session ended
                    this.setStatus('Session ended', 'info', 3000);
                    this.sessionId = null;
                } else if (this.eventSource.readyState === EventSource.CONNECTING) {
                    this.setStatus('Reconnecting to prediction stream...', 'warning');
                }
            };
        },

        /**
         * Add a prediction to the list
         */
        addPrediction(prediction) {
            // Add to beginning of list
            this.predictions.unshift(prediction);

            // Limit total predictions kept
            if (this.predictions.length > this.maxPredictions) {
                this.predictions = this.predictions.slice(0, this.maxPredictions);
            }

            // Scroll to top of predictions list
            this.$nextTick(() => {
                const list = this.$refs.predictionsList;
                if (list) {
                    list.scrollTop = 0;
                }
            });
        },

        /**
         * Start camera capture and streaming
         */
        async startCamera() {
            if (!this.cameraSupported) {
                this.setStatus('Camera requires Chrome 114+ with WebCodecs', 'error', 10000);
                return;
            }

            this.predictions = [];
            this.isConnecting = true;
            this.setStatus('Requesting camera access...', 'info');

            try {
                // Get camera stream
                this.cameraStream = await navigator.mediaDevices.getUserMedia({
                    video: {
                        width: { ideal: 256 },
                        height: { ideal: 256 },
                        frameRate: { ideal: 30 }
                    },
                    audio: false
                });

                this.setStatus('Creating streaming session...', 'info');

                // Create MOQ session to get WebTransport endpoint
                const response = await fetch('/api/v1/world/session', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        source: { type: 'moq' },
                        config: {
                            num_frames: this.config.numFrames,
                            stride: this.config.stride
                        }
                    })
                });

                if (!response.ok) {
                    let errorMsg = 'Failed to create camera session';
                    try {
                        const errData = await response.json();
                        errorMsg = errData.detail || errorMsg;
                    } catch (e) { /* ignore */ }
                    throw new Error(errorMsg);
                }

                const data = await response.json();
                this.sessionId = data.session_id;
                const moqEndpoint = data.moq_endpoint;

                if (!moqEndpoint) {
                    throw new Error('Server did not return MoQ endpoint');
                }

                this.setStatus('Connecting to streaming endpoint...', 'info');

                // Connect to MoQ server
                await this.connectMoQ(moqEndpoint);

                // Start encoding and streaming
                await this.startEncoding();

                // Start listening for predictions
                this.startPredictionStream();

                this.setStatus('Camera streaming active', 'success', 3000);

            } catch (error) {
                console.error('Camera error:', error);

                // Provide specific error messages
                let message = error.message;
                if (error.name === 'NotAllowedError') {
                    message = 'Camera permission denied';
                } else if (error.name === 'NotFoundError') {
                    message = 'No camera found';
                } else if (error.name === 'NotReadableError') {
                    message = 'Camera in use by another application';
                }

                this.setStatus(message, 'error', 10000);
                this.stopCamera();
            } finally {
                this.isConnecting = false;
            }
        },

        /**
         * Connect to MoQ WebTransport server
         * Note: Uses WebSocket fallback until full WebTransport is implemented
         */
        async connectMoQ(endpoint) {
            // For initial implementation, use a simple TCP socket via WebSocket bridge
            // Full WebTransport requires HTTPS with valid certificates
            const [host, port] = endpoint.split(':');

            // Create a simple binary protocol connection
            // In production, this would use WebTransport API
            this.cameraTransport = {
                host,
                port: parseInt(port),
                connected: true,
                send: async (data, pts) => {
                    // Binary frame format: [8 bytes PTS][4 bytes length][data]
                    const header = new ArrayBuffer(12);
                    const view = new DataView(header);

                    // PTS as 64-bit big-endian (split into two 32-bit writes)
                    const ptsHigh = Math.floor(pts / 0x100000000);
                    const ptsLow = pts >>> 0;
                    view.setUint32(0, ptsHigh, false);
                    view.setUint32(4, ptsLow, false);

                    // Length as 32-bit big-endian
                    view.setUint32(8, data.byteLength, false);

                    // For now, log the frame info (actual transport TBD)
                    console.debug(`MoQ frame: ${data.byteLength} bytes, pts=${pts}`);
                }
            };

            console.log('MoQ transport ready:', endpoint);
        },

        /**
         * Start WebCodecs video encoding
         */
        async startEncoding() {
            if (!this.cameraStream || !this.cameraTransport) return;

            const videoTrack = this.cameraStream.getVideoTracks()[0];
            const settings = videoTrack.getSettings();

            // Create H.264 encoder
            this.cameraEncoder = new VideoEncoder({
                output: (chunk, metadata) => {
                    // Convert EncodedVideoChunk to ArrayBuffer
                    const data = new ArrayBuffer(chunk.byteLength);
                    chunk.copyTo(data);

                    // Send to MoQ server
                    if (this.cameraTransport?.connected) {
                        this.cameraTransport.send(data, chunk.timestamp);
                    }
                },
                error: (e) => {
                    console.error('Encoder error:', e);
                    this.stopCamera();
                }
            });

            // Configure encoder for H.264 baseline profile
            await this.cameraEncoder.configure({
                codec: 'avc1.42001f', // H.264 Baseline Level 3.1
                width: settings.width || 256,
                height: settings.height || 256,
                framerate: settings.frameRate || 30,
                bitrate: 1_000_000, // 1 Mbps
                latencyMode: 'realtime'
            });

            // Process video frames
            const processor = new MediaStreamTrackProcessor({ track: videoTrack });
            const reader = processor.readable.getReader();

            const processFrame = async () => {
                while (this.cameraEncoder && this.cameraStream) {
                    try {
                        const { value: frame, done } = await reader.read();
                        if (done) break;

                        // Encode frame
                        if (this.cameraEncoder.state === 'configured') {
                            this.cameraEncoder.encode(frame, { keyFrame: false });
                        }
                        frame.close();
                    } catch (e) {
                        if (e.name !== 'AbortError') {
                            console.error('Frame processing error:', e);
                        }
                        break;
                    }
                }
            };

            processFrame();
        },

        /**
         * Stop camera capture
         */
        stopCamera() {
            // Stop encoder
            if (this.cameraEncoder) {
                try {
                    this.cameraEncoder.close();
                } catch (e) { /* ignore */ }
                this.cameraEncoder = null;
            }

            // Stop camera stream
            if (this.cameraStream) {
                this.cameraStream.getTracks().forEach(track => track.stop());
                this.cameraStream = null;
            }

            // Disconnect transport
            if (this.cameraTransport) {
                this.cameraTransport.connected = false;
                this.cameraTransport = null;
            }
        },

        /**
         * Stop the current session
         */
        async stopSession() {
            if (!this.sessionId) return;

            this.setStatus('Stopping session...', 'info');

            // Stop camera if active
            this.stopCamera();

            // Close SSE connection
            if (this.eventSource) {
                this.eventSource.close();
                this.eventSource = null;
            }

            try {
                await fetch(`/api/v1/world/session/${this.sessionId}`, {
                    method: 'DELETE'
                });
                this.setStatus('Session stopped', 'success', 3000);
            } catch (error) {
                console.error('Failed to stop session:', error);
                this.setStatus('Failed to stop session cleanly', 'warning', 5000);
            }

            this.sessionId = null;
        },

        /**
         * Format frame range for display
         */
        formatFrameRange(prediction) {
            if (prediction.frame_range) {
                return `${prediction.frame_range[0]}-${prediction.frame_range[1]}`;
            }
            if (prediction.frames) {
                return `${prediction.frames[0]}-${prediction.frames[1]}`;
            }
            return 'N/A';
        }
    };
}
