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
                this.serverReady = response.ok;
            } catch (e) {
                this.serverReady = false;
            }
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
                alert('Please select a video file');
                return;
            }

            this.uploading = true;
            this.uploadProgress = 0;
            this.predictions = [];

            try {
                // Upload the file
                const formData = new FormData();
                formData.append('file', file);

                const xhr = new XMLHttpRequest();

                // Track upload progress
                xhr.upload.addEventListener('progress', (e) => {
                    if (e.lengthComputable) {
                        this.uploadProgress = Math.round((e.loaded / e.total) * 100);
                    }
                });

                // Handle completion
                const uploadResponse = await new Promise((resolve, reject) => {
                    xhr.onload = () => {
                        if (xhr.status >= 200 && xhr.status < 300) {
                            resolve(JSON.parse(xhr.responseText));
                        } else {
                            reject(new Error(`Upload failed: ${xhr.status}`));
                        }
                    };
                    xhr.onerror = () => reject(new Error('Upload failed'));
                    xhr.open('POST', '/api/v1/world/upload');
                    xhr.send(formData);
                });

                // Create session with the uploaded file
                await this.createSession({
                    type: 'file',
                    uri: uploadResponse.uri
                });

            } catch (error) {
                console.error('Upload error:', error);
                alert('Failed to upload file: ' + error.message);
            } finally {
                this.uploading = false;
            }
        },

        /**
         * Connect to an RTSP stream
         */
        async connectRtsp() {
            if (!this.rtspUrl) return;

            this.predictions = [];

            try {
                await this.createSession({
                    type: 'rtsp',
                    uri: this.rtspUrl
                });
            } catch (error) {
                console.error('RTSP connection error:', error);
                alert('Failed to connect to RTSP stream: ' + error.message);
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
                body: JSON.stringify({ source })
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Failed to create session');
            }

            const data = await response.json();
            this.sessionId = data.session_id;

            // Start listening for predictions
            this.startPredictionStream();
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

            this.eventSource.onmessage = (event) => {
                try {
                    const prediction = JSON.parse(event.data);
                    this.addPrediction(prediction);
                } catch (e) {
                    console.error('Failed to parse prediction:', e);
                }
            };

            this.eventSource.onerror = (error) => {
                console.error('SSE error:', error);
                // Check if session ended normally
                if (this.eventSource.readyState === EventSource.CLOSED) {
                    this.sessionId = null;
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
                alert('Camera streaming requires Chrome 114+ with WebCodecs support');
                return;
            }

            this.predictions = [];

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

                // Create MOQ session to get WebTransport endpoint
                const response = await fetch('/api/v1/world/session', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ source: { type: 'moq' } })
                });

                if (!response.ok) {
                    throw new Error('Failed to create camera session');
                }

                const data = await response.json();
                this.sessionId = data.session_id;
                const moqEndpoint = data.moq_endpoint;

                if (!moqEndpoint) {
                    throw new Error('Server did not return MoQ endpoint');
                }

                // Connect to MoQ server
                await this.connectMoQ(moqEndpoint);

                // Start encoding and streaming
                await this.startEncoding();

                // Start listening for predictions
                this.startPredictionStream();

            } catch (error) {
                console.error('Camera error:', error);
                alert('Failed to start camera: ' + error.message);
                this.stopCamera();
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
            } catch (error) {
                console.error('Failed to stop session:', error);
            }

            this.sessionId = null;
        }
    };
}
