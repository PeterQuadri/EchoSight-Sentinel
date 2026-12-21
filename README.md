# EchoSight Sentinel

A home security system that listens for emergencies and then looks before it raises an alarm.

A CNN listens to a live microphone feed and classifies short audio windows as **background**, **glass breaking**, **gunshots** or **screams**. Sound-only detection produces too many false alarms, so a detection is never sent straight to the user. It triggers a second stage instead: a vision language model looks at frames from the camera and decides whether there is a real emergency. A WhatsApp alert goes out only if the vision check confirms it.

The cheap model runs on everything. The expensive model runs only on what the cheap one flags.

## How it works

```
Microphone ──► Audio CNN (mel spectrogram, 4 classes)
                    │
                    ▼
     Same non-background class in recent windows,
     average confidence > 0.80, outside cooldown?
                    │ yes
                    ▼
Camera frames ──► Vision LLM check (Llama 4 Scout via Groq)
                    │
         "True Emergency"?
                    │ yes
                    ▼
            WhatsApp alert (Twilio)

Everything streams live to a Next.js dashboard over a WebSocket.
```

1. **Audio stage.** Audio is turned into a 128-band mel spectrogram and passed to a CNN trained in PyTorch (`models/best_model.pth`). Very quiet input is treated as silence, so the model is not run on noise.
2. **Smoothing.** A single loud window is not enough. An alert needs the same non-background class to repeat across recent predictions with an average confidence above 0.80, and there is a short cooldown between alerts.
3. **Vision stage.** The backend captures camera frames and asks the vision model whether they show the specific emergency the audio model heard. The model returns a decision and its reasoning.
4. **Alerting.** Confirmed emergencies are sent to WhatsApp with the class, confidence, reasoning and timestamp.
5. **Remote check.** Texting the bot something like "status" or "what's happening" makes it take a fresh look through the camera and reply with a description of the room.

## Stack

| Part | Technology |
|---|---|
| Audio model | PyTorch CNN, librosa |
| Vision check | Llama 4 Scout vision model via Groq, OpenCV |
| Backend | FastAPI, WebSockets, Uvicorn |
| Dashboard | Next.js, React, TypeScript |
| Alerts | Twilio WhatsApp |

## Repository layout

The current version of the system is in two folders:

- **`web_backend/`** is the FastAPI server: audio inference, vision verification, WebSocket stream and WhatsApp webhook.
- **`web_dashboard/`** is the Next.js live dashboard.
- **`models/best_model.pth`** holds the trained audio model weights.

Earlier versions are kept for reference and are not needed to run the system: the scripts in the root folder (`realtime_detection_system.py`, `integrated_system.py` and the training and data scripts such as `complete_cnn_training.py` and `data_augmentation_script.py`) and the `echosightsentinel-v3/` folder.

## Running it locally

You need Python 3.10+, Node.js 18+, a microphone and a camera.

**1. Set up your keys.** Copy `.env.example` to `web_backend/.env` and fill in your Groq and Twilio details.

**2. Start the backend.**

```bash
cd web_backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py                  # runs on http://localhost:8000
```

**3. Start the dashboard** in a second terminal.

```bash
cd web_dashboard
npm install
npm run dev                     # open http://localhost:3000
```

The dashboard connects to `ws://localhost:8000/ws/stream` by default. To point it somewhere else, set `NEXT_PUBLIC_WEBSOCKET_URL`.

**4. WhatsApp (optional).** To receive alerts and use the remote status check, join your Twilio WhatsApp sandbox and point its incoming message webhook at `<your public backend URL>/whatsapp` (for example through an ngrok tunnel).

On Windows, `START_ECHOSIGHT.bat` starts the backend and dashboard together.

## Author

Peter Quadri
