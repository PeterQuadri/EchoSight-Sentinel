import eventlet
eventlet.monkey_patch()
import socketio
import numpy as np
import base64
import os
import torch
import warnings
from dotenv import load_dotenv
from flask import Flask, render_template

# Import our system components
from realtime_detection_system import RealTimeDetector, EmergencySoundCNN
from emergency_video_llm import EmergencyVideoAnalyzer
from whatsapp_notifier import WhatsAppNotifier
import whatsapp_server
import supabase_utils

# Suppress warnings
warnings.filterwarnings('ignore')

# Initialize Flask and SocketIO
app = Flask(__name__)
# Enable CORS for all domains (important for Render/Ngrok)
sio = socketio.Server(cors_allowed_origins='*', max_http_buffer_size=5*1024*1024) 
app.wsgi_app = socketio.WSGIApp(sio, app.wsgi_app)

import threading

# Global session manager: { sid: { 'detector': detector, 'analyzer': analyzer, 'packets': { 'audio': 0, 'video': 0 } } }
user_sessions = {}
session_lock = threading.Lock()

# Load system configuration once
load_dotenv()
GROQ_KEY = os.getenv("GROQ_API_KEY")
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'best_model.pth')
TWILIO_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
SANDBOX_NUM = os.getenv("TWILIO_SANDBOX_NUMBER")
YOUR_PHONE = os.getenv("USER_PHONE_NUMBER")
NOTIFIER = WhatsAppNotifier(TWILIO_SID, TWILIO_TOKEN, SANDBOX_NUM, YOUR_PHONE)

# Load and initialize the shared model globally to save memory
shared_model = None
try:
    print(f"📦 Pre-loading shared model from: {MODEL_PATH}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize architecture
    shared_model = EmergencySoundCNN(num_classes=4) # Assuming 4 based on CLASS_NAMES
    
    # Load state dict
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    shared_model.load_state_dict(checkpoint['model_state_dict'])
    shared_model.to(device)
    shared_model.eval()
    
    CLASS_NAMES = checkpoint.get('class_names', ['background', 'glass_breaking', 'gun_shots', 'screams'])
    print("✅ Shared model pre-loaded successfully!")
except Exception as e:
    print(f"❌ Critical Error pre-loading model: {e}")
    CLASS_NAMES = ['background', 'glass_breaking', 'gun_shots', 'screams']

DETECTOR_CONFIG = {
    'sample_rate': 22050,
    'duration': 1.5,
    'chunk_size': 1024,
    'n_mels': 128,
    'confidence_threshold': 0.80,
    'temporal_window': 2,
    'energy_threshold': 0.0005,
    'cooldown_seconds': 5,
    'log_dir': 'detection_logs'
}

def get_or_create_session(sid):
    with session_lock:
        if sid not in user_sessions:
            print(f"🛠️ Creating isolated session for {sid}")
            analyzer = EmergencyVideoAnalyzer(groq_api_key=GROQ_KEY, headless=True)
            analyzer.start()
            
            detector = RealTimeDetector(
                model_path=MODEL_PATH,
                class_names=CLASS_NAMES,
                config=DETECTOR_CONFIG,
                video_analyzer=analyzer,
                whatsapp_notifier=NOTIFIER,
                socketio_server=sio,
                target_sid=sid,
                pretrained_model=shared_model
            )
            detector.start_headless()
            
            user_sessions[sid] = {
                'detector': detector,
                'analyzer': analyzer,
                'packets': {'audio': 0, 'video': 0}
            }
        return user_sessions[sid]

# --- Routes ---
@app.route('/')
def index():
    """Serve the real-time dashboard"""
    return render_template('index.html')

@app.route('/health')
def health():
    return "OK", 200

# --- WhatsApp Webhook ---
from twilio.twiml.messaging_response import MessagingResponse

@app.route("/whatsapp", methods=['POST'])
def whatsapp_reply():
    """Handle incoming WhatsApp messages via the same Flask/SocketIO server"""
    try:
        from flask import request, Response
        incoming_msg = request.values.get('Body', '').lower().strip()
        sender = request.values.get('From', '')
        
        print(f"📥 Received WhatsApp from {sender}: {incoming_msg}")
        
        resp = MessagingResponse()
        
        # Keywords that trigger a status check
        status_keywords = ["status", "check", "how", "situation", "house", "monitoring", "update", "happening"]
        is_status_query = any(kw in incoming_msg for kw in status_keywords)
        
        if is_status_query:
            # We need to find an active analyzer to perform the check.
            # In a multi-user system, we might need a specific 'admin' session or just pick the first active one.
            # For this deployment, we'll try to use the most recently created active session.
            
            target_analyzer = None
            if user_sessions:
                # Get the last created session
                last_sid = list(user_sessions.keys())[-1]
                target_analyzer = user_sessions[last_sid]['analyzer']
                print(f"👁️ Using active session {last_sid} for WhatsApp status check.")
            else:
                print("⚠️ No active user sessions found. Providing general system status only.")
                
            if target_analyzer:
                print("👁️ TRIGGER: Remote Status Check requested via WhatsApp.")
                def perform_check(reply_to):
                    try:
                        result = target_analyzer.verify_alert(audio_class=None)
                        reasoning_text = result.get('reasoning', "I can see the room, but I couldn't generate a detailed description right now.")
                        report = f"🏠 *Home Status Update*\n\n{reasoning_text}"
                        if NOTIFIER:
                             # Send specifically to whoever asked
                             NOTIFIER.send_message(report, to=reply_to)
                        else:
                            print("❌ ERROR: WhatsApp notifier is not initialized!")
                    except Exception as e:
                        print(f"❌ ERROR: Status check thread failed: {e}")
                
                threading.Thread(target=perform_check, args=(sender,), daemon=True).start()
                resp.message("👁️ One moment, checking the live feed from the active Sentinel...")
                return Response(str(resp), mimetype='application/xml')
            else:
                resp.message("⚠️ System is Online, but no active camera sessions are currently connected. Cannot verify visual status.")
                return Response(str(resp), mimetype='application/xml')
                
        # Default help message
        reply = "🤖 *EchoSight Sentinel Bot*\n\nI didn't quite catch that. Send 'status' or 'check' to get a real-time visual update when a camera is active!"
        resp.message(reply)
        return Response(str(resp), mimetype='application/xml')
        
    except Exception as e:
        print(f"❌ WhatsApp Webhook Error: {e}")
        return str(MessagingResponse().message("⚠️ Server Error processing your request."))


# --- Socket Events ---

@sio.event
def connect(sid, environ):
    print(f"✅ Client connected: {sid}")
    # Send recent history to new client
    history = supabase_utils.get_recent_incidents(limit=10)
    if history:
        sio.emit('initial_history', history, to=sid)

@sio.event
def disconnect(sid, reason=None):
    if sid in user_sessions:
        print(f"🧹 Cleaning up session for {sid} (Reason: {reason})")
        sess = user_sessions.pop(sid)
        sess['detector'].is_running = False
        sess['analyzer'].stop()
    print(f"❌ Client disconnected: {sid}")

@sio.event
def audio_data(sid, data):
    sess = get_or_create_session(sid)
    try:
        if isinstance(data, dict) and 'audio' in data:
             audio_bytes = base64.b64decode(data['audio'])
             audio_array = np.frombuffer(audio_bytes, dtype=np.float32)
        elif isinstance(data, bytes):
            audio_array = np.frombuffer(data, dtype=np.float32)
        else:
            audio_array = np.frombuffer(data, dtype=np.float32)
        
        sess['detector'].audio_queue.put(audio_array)
        
        # Diagnostic logging for first few packets
        sess['packets']['audio'] += 1
        if sess['packets']['audio'] <= 20: # Log more to see noise
            rms = np.sqrt(np.mean(audio_array**2))
            level = " [SILENT]" if rms < 0.001 else " [HEARING]"
            print(f"DEBUG [{sid}] Audio #{sess['packets']['audio']}: {len(audio_array)} samples, RMS: {rms:.5f}{level}")
    except Exception as e:
        print(f"Error processing audio data for {sid}: {e}")

@sio.event
def video_data(sid, data):
    sess = get_or_create_session(sid)
    try:
        if isinstance(data, dict) and 'frame' in data:
            frame_b64 = data['frame']
        else:
            frame_b64 = data
            
        sess['analyzer'].add_frame(frame_b64)
        
        # Diagnostic logging for first few packets
        sess['packets']['video'] += 1
        if sess['packets']['video'] <= 5:
            print(f"DEBUG [{sid}] Received video frame #{sess['packets']['video']}: {len(frame_b64)} chars (b64)")
        
        # Emit BACK to the same SID for their own "Live Monitoring" view
        sio.emit('video_feed', frame_b64, to=sid)
    except Exception as e:
        print(f"Error processing video data for {sid}: {e}")

@sio.event
def trigger_manual_check(sid):
    sess = get_or_create_session(sid)
    print(f"⚡ Manual verification requested by {sid}")
    
    def run_check():
        res = sess['analyzer'].verify_alert(audio_class=None)
        sio.emit('status_update', res, to=sid)
        
    import threading
    threading.Thread(target=run_check, daemon=True).start()

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    print("\n" + "="*60)
    print(f"🚀 MULTI-SESSION SERVER RUNNING ON PORT {port}")
    print("="*60 + "\n")
    
    eventlet.wsgi.server(eventlet.listen(('0.0.0.0', port)), app)
