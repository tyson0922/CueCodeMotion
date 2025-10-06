from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import mediapipe as mp
import tempfile
import time
import logging
import sys

app = FastAPI()

logging.basicConfig(level=logging.INFO, stream=sys.stdout,
    format='%(asctime)s %(levelname)s %(name)s %(message)s')
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Ensure Uvicorn logs are visible
uvicorn_logger = logging.getLogger("uvicorn")
uvicorn_logger.setLevel(logging.INFO)

# Add StreamHandler if not present
if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}


@app.post("/api/process-motion")
async def process_motion(
    phrase: str = Form(...),
    detectionArea: str = Form(...),
    videoFile: UploadFile = File(...)
):
    # Save uploaded video to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
        temp_video.write(await videoFile.read())
        temp_video_path = temp_video.name

    cap = cv2.VideoCapture(temp_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Loaded video: {temp_video_path}, FPS: {fps}, Total frames: {total_frames}")
    frame_interval = int(fps * 0.05) if fps > 0 else 2  # 50ms interval
    frame_count = 0
    motion_data = {}
    face_blendshapes = []
    hand_landmarks = []

    if detectionArea in ["face", "eyes"]:
        mp_face = mp.solutions.face_mesh
        face_model = mp_face.FaceMesh(static_image_mode=False, refine_landmarks=True)
    elif detectionArea in ["hand", "hands"]:
        mp_hand = mp.solutions.hands
        hand_model = mp_hand.Hands(static_image_mode=False, max_num_hands=2)
    else:
        return JSONResponse(status_code=400, content={"error": "Invalid detectionArea"})

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            logger.info(f"End of video at frame {frame_count}")
            break
        if frame_count % frame_interval == 0:
            timestamp_ms = int(frame_count / fps * 1000) if fps > 0 else frame_count * 50
            logger.info(f"Processing frame {frame_count} at {timestamp_ms}ms")
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if detectionArea in ["face", "eyes"]:
                results = face_model.process(rgb_frame)
                blendshape_values = {}
                if results.multi_face_landmarks:
                    logger.info(f"Detected {len(results.multi_face_landmarks)} face(s) in frame {frame_count}")
                    for idx, lm in enumerate(results.multi_face_landmarks[0].landmark):
                        blendshape_values[f"landmark_{idx}"] = float(lm.x)
                else:
                    logger.info(f"No face detected in frame {frame_count}")
                face_blendshapes.append({
                    "timestamp_ms": timestamp_ms,
                    "values": blendshape_values
                })
            elif detectionArea in ["hand", "hands"]:
                results = hand_model.process(rgb_frame)
                hand_frame = {"timestamp_ms": timestamp_ms, "right_hand": None, "left_hand": None}
                if results.multi_hand_landmarks:
                    logger.info(f"Detected {len(results.multi_hand_landmarks)} hand(s) in frame {frame_count}")
                    for hand_idx, hand_landmarks_obj in enumerate(results.multi_hand_landmarks):
                        hand_landmarks_list = [[float(lm.x), float(lm.y), float(lm.z)] for lm in hand_landmarks_obj.landmark]
                        if hand_idx == 0:
                            hand_frame["right_hand"] = hand_landmarks_list
                        elif hand_idx == 1:
                            hand_frame["left_hand"] = hand_landmarks_list
                else:
                    logger.info(f"No hands detected in frame {frame_count}")
                hand_landmarks.append(hand_frame)
        frame_count += 1
    cap.release()
    logger.info(f"Finished processing video. Total frames processed: {frame_count}")
    if detectionArea in ["face", "eyes"]:
        logger.info(f"Total face_blendshapes frames: {len(face_blendshapes)}")
        motion_data["face_blendshapes"] = face_blendshapes
    if detectionArea in ["hand", "hands"]:
        logger.info(f"Total hand_landmarks frames: {len(hand_landmarks)}")
        motion_data["hand_landmarks"] = hand_landmarks
    response = {
        "phrase": phrase,
        "detectionArea": detectionArea,
        "motion_data": motion_data
    }
    logger.info(f"Returning response with motion_data keys: {list(motion_data.keys())}")
    return JSONResponse(content=response)
