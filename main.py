import os
import time
import subprocess
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import sounddevice as sd
import whisper
from scipy.io.wavfile import write
from google import genai


def speak_text(text):
    subprocess.run(["say", "-v", "Samantha", text])


def record_and_respond(duration=10, fs=16000):
    print("Listening...")

    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    write("temp.wav", fs, recording)

    print("Processing speech...")
    result = model.transcribe("temp.wav")
    user_text = result["text"].strip()

    if not user_text:
        print("No speech detected.")
        return

    print("You said:", user_text)
    print("Thinking...")

    response = client_gemini.models.generate_content(
        model="gemini-2.0-flash",
        contents=user_text,
    )

    reply = response.text.strip() if response.text else "I didn't get a usable response."

    print("AI:", reply)
    speak_text(reply)


def is_fist(hand_landmarks):
    lm = hand_landmarks

    index_curled = lm[8].y > lm[6].y
    middle_curled = lm[12].y > lm[10].y
    ring_curled = lm[16].y > lm[14].y
    pinky_curled = lm[20].y > lm[18].y

    curled_count = sum([index_curled, middle_curled, ring_curled, pinky_curled])
    return curled_count >= 4


client_gemini = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
model = whisper.load_model("base")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera")
    raise SystemExit

HOLD_TIME = 3
COOLDOWN_TIME = 1.5

fist_start_time = None
last_trigger_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    label = "NO HAND"
    status = "IDLE"
    fist_detected = False
    now = time.time()

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            for lm in hand_landmarks:
                h, w, _ = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

            if is_fist(hand_landmarks):
                label = "FIST"
                fist_detected = True
            else:
                label = "OPEN"

    if fist_detected:
        if fist_start_time is None:
            fist_start_time = now

        held_time = now - fist_start_time
        remaining_cooldown = COOLDOWN_TIME - (now - last_trigger_time)

        if now - last_trigger_time < COOLDOWN_TIME:
            status = f"COOLDOWN {remaining_cooldown:.1f}s"
        elif held_time >= HOLD_TIME:
            status = "TRIGGERED"
            record_and_respond()
            last_trigger_time = time.time()
            fist_start_time = None
        else:
            status = f"HOLDING {held_time:.1f}s"
    else:
        fist_start_time = None
        if now - last_trigger_time < COOLDOWN_TIME:
            remaining_cooldown = COOLDOWN_TIME - (now - last_trigger_time)
            status = f"COOLDOWN {remaining_cooldown:.1f}s"

    cv2.putText(
        frame,
        f"Hand: {label}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"State: {status}",
        (30, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Hand Trigger", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()