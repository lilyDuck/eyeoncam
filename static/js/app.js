// ============================================
//  EYEONCAM - Frontend Application Logic
//  Real-time face detection + visitor tracking
// ============================================

const socket = io();

// ── State ────────────────────────────────────
let detectedVisitors = [];
let isConnected = false;
let cameraOnline = true;
let frameCount = 0;
let lastFpsTime = Date.now();
let currentFps = 0;

// ── DOM Elements ─────────────────────────────
const cameraFeed = document.getElementById('camera-feed');
const cameraWrapper = document.getElementById('camera-wrapper');
const cameraToggleBtn = document.getElementById('camera-toggle-btn');
const visitorList = document.getElementById('visitor-list');
const timestampEl = document.getElementById('camera-timestamp');

// Latency HUD elements
const detectHud = document.getElementById('detect-latency-hud');
const recognizeHud = document.getElementById('recognize-latency-hud');
const fpsHud = document.getElementById('fps-hud');

// System info
const cameraStatus = document.getElementById('camera-status');
const detectorType = document.getElementById('detector-type');
const recognizerType = document.getElementById('recognizer-type');
const dbStatus = document.getElementById('db-status');
const telegramStatus = document.getElementById('telegram-status');
const connectionDot = document.getElementById('connection-dot');
const connectionLabel = document.getElementById('connection-label');

// ── Socket.IO Events ────────────────────────

socket.on('connect', () => {
    isConnected = true;
    console.log('[EYEONCAM] Connected to server');
    updateConnectionStatus();
});

socket.on('disconnect', () => {
    isConnected = false;
    console.log('[EYEONCAM] Disconnected');
    updateConnectionStatus();
});

// Receive video frame
socket.on('video_frame', (data) => {
    cameraFeed.src = 'data:image/jpeg;base64,' + data.frame;

    // Update FPS
    frameCount++;
    const now = Date.now();
    if (now - lastFpsTime >= 1000) {
        currentFps = frameCount;
        frameCount = 0;
        lastFpsTime = now;
        if (fpsHud) fpsHud.textContent = currentFps + ' FPS';
    }
});

// Receive detection results
socket.on('detection_result', (data) => {
    // Update latency HUD
    updateLatency(data.latency);

    // Update visitor list
    if (data.visitors && data.visitors.length > 0) {
        updateVisitorList(data.visitors);
    }
});

// Receive system status
socket.on('system_status', (data) => {
    setCameraOnline(!!data.camera);
    if (detectorType) detectorType.textContent = (data.detector || '--').toUpperCase();
    if (recognizerType) recognizerType.textContent = (data.recognizer || '--').toUpperCase();
    if (dbStatus) {
        dbStatus.textContent = data.database ? 'Connected' : 'Offline';
        dbStatus.className = 'system-value ' + (data.database ? 'online' : 'offline');
    }
    if (telegramStatus) {
        telegramStatus.textContent = data.telegram ? 'Active' : 'Disabled';
        telegramStatus.className = 'system-value ' + (data.telegram ? 'online' : 'offline');
    }
});

// Registration response
socket.on('register_response', (data) => {
    const statusEl = document.getElementById('modal-status');
    if (data.success) {
        statusEl.textContent = '✓ Visitor registered successfully';
        statusEl.className = 'modal-status success';
    } else {
        statusEl.textContent = 'Error: ' + (data.error || 'Registration failed');
        statusEl.className = 'modal-status error';
    }
});

// ── Update Functions ─────────────────────────

function updateLatency(latency) {
    if (!latency) return;

    if (detectHud) {
        detectHud.textContent = 'DET ' + (latency.detection || 0).toFixed(0) + 'ms';
    }
    if (recognizeHud) {
        recognizeHud.textContent = 'REC ' + (latency.recognition || 0).toFixed(0) + 'ms';
    }
}

function updateVisitorList(visitors) {
    if (!visitorList) return;

    const now = new Date();

    visitors.forEach(v => {
        const existingIdx = detectedVisitors.findIndex(d => d.name === v.name);
        if (existingIdx >= 0) {
            detectedVisitors[existingIdx].lastSeen = now;
            detectedVisitors[existingIdx].confidence = v.confidence;
        } else {
            detectedVisitors.unshift({
                name: v.name,
                confidence: v.confidence,
                firstSeen: now,
                lastSeen: now,
                isStranger: v.is_stranger
            });
        }
    });

    // Remove visitors not seen for 10 seconds
    detectedVisitors = detectedVisitors.filter(
        d => (now - d.lastSeen) < 10000
    );

    renderVisitorList();
}

function renderVisitorList() {
    if (!visitorList) return;

    if (detectedVisitors.length === 0) {
        visitorList.innerHTML = `
            <div class="no-visitors">
                <p>No visitors detected<br>Monitoring active...</p>
            </div>`;
        return;
    }

    visitorList.innerHTML = detectedVisitors.map((v, i) => {
        const isStranger = v.isStranger || v.name === 'STRANGER';
        const cardClass = isStranger ? 'visitor-card stranger' : 'visitor-card known';
        const badgeClass = isStranger ? 'visitor-badge badge-unknown' : 'visitor-badge badge-known';
        const badgeText = isStranger ? 'Unknown' : 'Known';
        const icon = isStranger ? '?' : v.name.charAt(0).toUpperCase();
        const detail = isStranger
            ? 'No match found'
            : `Known · ${(v.confidence * 100).toFixed(0)}% match`;

        return `
            <div class="${cardClass}" style="animation-delay: ${i * 60}ms">
                <div class="visitor-avatar">${icon}</div>
                <div class="visitor-info">
                    <div class="visitor-name">${escapeHtml(isStranger ? 'Stranger' : v.name)}</div>
                    <div class="visitor-detail">${detail}</div>
                </div>
                <span class="${badgeClass}">${badgeText}</span>
            </div>`;
    }).join('');
}

function updateConnectionStatus() {
    if (connectionDot) {
        const healthy = isConnected && cameraOnline;
        connectionDot.className = 'status-dot ' + (healthy ? 'online' : 'offline');
    }
    if (connectionLabel) {
        if (!isConnected) {
            connectionLabel.textContent = 'Doorcam offline';
        } else {
            connectionLabel.textContent = cameraOnline ? 'Doorcam online' : 'Doorcam stopped';
        }
    }
    if (cameraStatus && !isConnected) {
        cameraStatus.textContent = 'Disconnected';
        cameraStatus.className = 'system-value offline';
    }
}

function setCameraOnline(online) {
    cameraOnline = !!online;

    if (cameraStatus) {
        cameraStatus.textContent = cameraOnline ? 'Online' : 'Offline';
        cameraStatus.className = 'system-value ' + (cameraOnline ? 'online' : 'offline');
    }

    if (cameraToggleBtn) {
        cameraToggleBtn.textContent = cameraOnline ? 'Stop Doorcam' : 'Start Doorcam';
        cameraToggleBtn.className = 'btn ' + (cameraOnline ? 'btn-danger' : 'btn-primary');
    }

    if (cameraWrapper) {
        cameraWrapper.classList.toggle('camera-offline', !cameraOnline);
    }

    if (!cameraOnline) {
        if (cameraFeed) cameraFeed.removeAttribute('src');
        if (fpsHud) fpsHud.textContent = '0 FPS';
        if (detectHud) detectHud.textContent = 'DET 0ms';
        if (recognizeHud) recognizeHud.textContent = 'REC 0ms';
        if (visitorList) {
            visitorList.innerHTML = `
                <div class="no-visitors">
                    <p>Doorcam stopped<br>Monitoring paused.</p>
                </div>`;
        }
        detectedVisitors = [];
    } else if (visitorList && detectedVisitors.length === 0) {
        visitorList.innerHTML = `
            <div class="no-visitors">
                <p>No visitors detected<br>Monitoring active...</p>
            </div>`;
    }

    updateConnectionStatus();
}

async function toggleCamera() {
    if (!cameraToggleBtn) return;

    const action = cameraOnline ? 'stop' : 'start';
    const originalText = cameraToggleBtn.textContent;
    cameraToggleBtn.disabled = true;
    cameraToggleBtn.textContent = action === 'stop' ? 'Stopping…' : 'Starting…';

    try {
        const response = await fetch(`/api/camera/${action}`, { method: 'POST' });
        const data = await response.json().catch(() => ({}));
        if (!response.ok || !data.success) {
            throw new Error(data.error || `HTTP ${response.status}`);
        }
        setCameraOnline(!!data.camera);
    } catch (error) {
        alert(`Could not ${action} the doorcam: ${error.message}`);
        cameraToggleBtn.textContent = originalText;
    } finally {
        cameraToggleBtn.disabled = false;
    }
}

// ── Register Visitor Modal ───────────────────

function openRegisterModal() {
    document.getElementById('register-modal').classList.add('active');
    document.getElementById('visitor-name-input').value = '';
    document.getElementById('modal-status').className = 'modal-status';
    document.getElementById('register-preview').innerHTML =
        '<span class="preview-placeholder">Capturing face...</span>';
    socket.emit('capture_snapshot');
}

function closeRegisterModal() {
    document.getElementById('register-modal').classList.remove('active');
}

socket.on('snapshot', (data) => {
    const preview = document.getElementById('register-preview');
    if (preview && data.frame) {
        preview.innerHTML = `<img src="data:image/jpeg;base64,${data.frame}" alt="Preview">`;
    }
});

function registerVisitor() {
    const name = document.getElementById('visitor-name-input').value.trim();
    if (!name) {
        const statusEl = document.getElementById('modal-status');
        statusEl.textContent = 'Please enter a name';
        statusEl.className = 'modal-status error';
        return;
    }

    const statusEl = document.getElementById('modal-status');
    statusEl.textContent = 'Registering...';
    statusEl.className = 'modal-status success';

    socket.emit('register_visitor', { name: name });
}

// ── Telegram Test ────────────────────────────

function testTelegram() {
    socket.emit('test_telegram');
}

socket.on('telegram_test_result', (data) => {
    if (data.success) {
        alert('✅ Telegram test message sent!');
    } else {
        alert('❌ Telegram test failed: ' + (data.error || 'Check config'));
    }
});

// ── Utilities ────────────────────────────────

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ── Initialize ───────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    console.log('[EYEONCAM] System initialized');
    renderVisitorList();

    setInterval(() => {
        if (isConnected) {
            socket.emit('get_status');
        }
    }, 5000);
});
