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
         * Stop the current session
         */
        async stopSession() {
            if (!this.sessionId) return;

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
