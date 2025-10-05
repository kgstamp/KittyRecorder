import obspython as obs
import numpy as np
import cv2 as cv
import threading
import time
import os
import platform


# Motion Detection Configuration
MOTION_THRESHOLD = int(
    os.getenv("MOTION_THRESHOLD", 1000)
)  # Minimum area of motion to trigger

# Camera Configuration
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 0))
FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", 640))
FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", 480))
#FRAME_WIDTH = 640
#FRAME_HEIGHT = 480


class KittyDetector:
    def __init__(self):
        self.recording_interval = 300
        self.stop_flag = False
        self.thread = None
        self.is_running = False
        self.start_stop_button = None
        self.cap = None
        self.background_subtractor = None

self = KittyDetector()


def initialize_camera():
    global self

    self.cap = cv.VideoCapture('http://192.168.1.81:4747/video')
    self.cap.set(cv.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not self.cap.isOpened():
        raise Exception("Could not open camera")
    
    self.background_subtractor = cv.createBackgroundSubtractorMOG2()
    log_info("Camera initialized")
    ret, frame = self.cap.read()
    cv.imshow('Frame', frame)


def script_description():
    return "Records video whenever movement is detected."


def script_properties():
    global self
    props = obs.obs_properties_create()

    self.start_stop_button = obs.obs_properties_add_button(props, "start_stop_button", "Observation Start/Stop", toggle_loop)
    return props


def script_load(settings):
    log_info("Script loaded.")
    initialize_camera()


def script_unload():
    log_info("Script unloaded.")


def toggle_loop(props, prop):
    global self
    if not self.is_running:
        start_loop()
    else:
        log_info("Stopping...")
        stop_loop()


def start_loop():
    global self
    if self.thread and self.thread.is_alive():
        log_info("Oops")
        return
    self.stop_flag = False

    log_info("Starting detection loop")
    self.thread = threading.Thread(target=detection_loop)
    self.thread.start()


def stop_loop():
    global self
    self.stop_flag = True


def detection_loop():
    global self

    self.is_running = True

    while not self.stop_flag:
        if not obs.obs_frontend_recording_active():
                        
            ret, frame = self.cap.read()
            #cv.imshow('Frame', frame)
            # keyboard = cv.waitKey(30)
            # if keyboard == 'q' or keyboard == 27:
            #     break
            time.sleep(1)

            # apply background subtraction
            fg_mask = self.background_subtractor.apply(frame)

            # find contours (aka forground stuff)
            contours, _ = cv.findContours(fg_mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
            # check for significant motion
            log_info("Checking for motion...")
            motion_detected = False
            for contour in contours:
                #log_info("eeee")
                area = cv.contourArea(contour)
                #log_info(area)
                if area > MOTION_THRESHOLD:
                    motion_detected = True
                    break
            
            # start recording if motion detected
            if motion_detected:
                log_info("Starting recording")
                obs.obs_frontend_recording_start()

                # while recording, wait 5 minutes
                tempo = 0
                while tempo < self.recording_interval and not self.stop_flag:
                    time.sleep(1)
                    tempo += 1

        # if recording, either reached 5 minutes or clicked stop button
        if obs.obs_frontend_recording_active():
            log_info("Stopping recording")
            obs.obs_frontend_recording_stop()

        if self.stop_flag:
            break
        time.sleep(2)

    self.is_running = False


def log_info(msg):
    obs.script_log(obs.LOG_INFO, f"[AutoRec] {msg}")
