---
title: EchoSight Sentinel
emoji: 📚
colorFrom: indigo
colorTo: red
sdk: docker
pinned: false
---

# EchoSight Sentinel

A home security system that listens for emergencies and then looks before it raises an alarm.

A CNN listens to the microphone and classifies the sound as **background**, **glass breaking**, **gunshots** or **screams**. Sound alone produces too many false alarms, so a detection never goes straight to the user. It triggers a second stage: a vision language model looks at the camera and decides whether it is a true emergency or a false positive. Only true emergencies send a WhatsApp alert.

The cheap model runs on everything. The expensive model runs only on what the cheap one flags.

## How it works

```
Browser (mic + camera)
   │  Socket.IO: audio chunks and video frames
   ▼
Flask + Socket.IO server
   │
   ├─► Audio CNN on mel spectrograms (22,050 Hz)
   │      same class above 80% confidence across 2 windows,
   │      outside a 5-second cooldown?
   │                 │ yes
   │                 ▼
   ├─► Vision check: Llama 4 Scout via Groq looks at recent frames
   │      "True emergency" or "False positive", with reasoning
   │                 │ true emergency
   │                 ▼
   ├─► WhatsApp alert through Twilio
   └─► Every verdict saved to Supabase and shown in the event log
```

1. **Capture.** The dashboard streams microphone audio and camera frames from the browser to the server over Socket.IO, so nothing has to be installed on the user's machine.
2. **Listen.** Audio is converted to mel spectrograms and classified by a CNN trained in PyTorch. Very quiet input is skipped.
3. **Smooth.** A single loud moment is not enough. The same class has to stay above 80% confidence across consecutive windows, with a cooldown between alerts.
4. **Look.** The vision model checks the camera frames for the specific emergency the audio model heard, and returns a verdict and its reasoning.
5. **Alert and log.** True emergencies go to WhatsApp. Every verdict is stored in Supabase and shown in the dashboard's event log.
6. **Remote check.** Texting the WhatsApp bot something like "status" makes it look through the camera and reply with a description of the room. There is also a manual check button on the dashboard.

## Model results

Evaluated on 284 held-out clips:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Background | 0.90 | 0.85 | 0.87 |
| Glass breaking | 1.00 | 0.96 | 0.98 |
| Gunshots | 0.91 | 1.00 | 0.95 |
| Screams | 0.87 | 0.90 | 0.88 |
| **Overall accuracy** | | | **0.91** |

![Confusion matrix](models/confusion_matrix.png)

The main confusion is between screams and background noise: 12 background clips were heard as screams, and 9 screams as background. That is the exact failure the vision stage is there to catch. A scream with nothing alarming on camera is logged as a false positive instead of waking someone up.

Training curves are in `models/training_curves.png` and the full report in `models/test_report.json`.

## Stack

| Part | Technology |
|---|---|
| Audio model | PyTorch CNN, librosa |
| Vision check | Llama 4 Scout via Groq, OpenCV |
| Server | Flask, Socket.IO, eventlet |
| Dashboard | HTML and JavaScript, served by Flask |
| Alerts | Twilio WhatsApp |
| Storage | Supabase |
| Deployment | Docker on Hugging Face Spaces |

## Project structure

```
websocket_server.py          Flask + Socket.IO server, routes and WhatsApp webhook
realtime_detection_system.py Audio CNN, preprocessing and detection logic
emergency_video_llm.py       Vision verification with Groq
whatsapp_notifier.py         WhatsApp alerts through Twilio
supabase_utils.py            Saving and loading incidents
templates/index.html         Live dashboard
models/                      Trained model and evaluation results
docs/                        Deployment and WebSocket notes
Dockerfile                   Container used on Hugging Face Spaces
```

## Running it locally

You need Python 3.10, a webcam and a microphone.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then fill in your keys
python websocket_server.py      # open http://localhost:5000
```

Or with Docker:

```bash
docker build -t echosight .
docker run --env-file .env -p 7860:7860 echosight   # open http://localhost:7860
```

For WhatsApp alerts and the remote status check, join your Twilio WhatsApp sandbox and point its incoming message webhook at `<your public URL>/whatsapp`.

## Author

Peter Quadri
