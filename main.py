import cv2
import imutils
from flask import Flask, render_template, Response
import torch
# import pandas as pd 
import threading   # Library for threading -- which allows code to run in backend
import playsound   # Library for alarm sound
import smtplib     # Library for email sending
import os
from dotenv import load_dotenv
load_dotenv()



# Initializing the Flask app
app = Flask(__name__)

cascade_path = os.path.join(os.getcwd(), "fire_detection.xml")
fire_cascade = cv2.CascadeClassifier(cascade_path) # To access xml file which includes positive and negative images of fire. (Trained images)

# vid = cv2.VideoCapture(0) # To start camera this command is used "0" for laptop inbuilt camera and "1" for USB attahed camera

def play_alarm_sound_function(): # defined function to play alarm post fire detection using threading
    playsound.playsound('fire_Alarm.mp3',True) # to play alarm 
    print("Fire alarm end") # to print in console

def send_mail_function(): # defined function to send mail post fire detection using threading
    
    # recipientmail = recipientmail.lower() # To lower case mail
    recipientmail = "panduprabhat@gmail.com" # recipients mail
    
    try:
        sender_mail = os.getenv("SENDER_EMAIL")
        sender_password = os.getenv("SENDER_PASSWORD")
        if not sender_mail or not sender_password:
            print("Error: Sender email or password not provided in environment variables.")
            return
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.ehlo()
        server.starttls()
        server.login(sender_mail, sender_password) # Senders mail ID and password
        server.sendmail('add recipients mail', recipientmail, "Warning fire accident has been reported") # recipients mail with mail message
        print("Alert mail sent sucesfully to {}".format(recipientmail)) # to print in consol to whome mail is sent
        server.close() ## To close server
        
    except Exception as e:
        print(e) # To print error if any

# Load the YOLOv5 model into the system
model = torch.hub.load("ultralytics/yolov5", "yolov5s")

# Initialize the webcam 
def get_available_camera_index(max_index=10):
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # CAP_DSHOW fixes some Windows issues
        if cap.read()[0]:
            cap.release()
            print(f"✅ Camera found at index {index}")
            return index
        cap.release()
    print("❌ No camera available.")
    return -1

camera_index = get_available_camera_index()
if camera_index == -1:
    raise RuntimeError("No webcam found (try checking Iriun connection).")

camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

# Function to generate video frames through webcam
def generate_frames():
    runOnce = False
    while True:
        # Read a frame from the camera
        success, frame = camera.read()
        if not success:
            print("Failed to read from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect fire using cascade
        fire = fire_cascade.detectMultiScale(frame, 1.2, 5)
        for (x, y, w, h) in fire:
            cv2.rectangle(frame, (x-20, y-20), (x+w+20, y+h+20), (255, 0, 0), 2)

            # Fire detected actions
            print("Fire alarm initiated")
            threading.Thread(target=play_alarm_sound_function).start()
            if not runOnce:
                print("Mail send initiated")
                threading.Thread(target=send_mail_function).start()
                runOnce = True

        # YOLOv5 object detection
        results = model(frame)
        frame = results.render()[0]

        # Encode frame as JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        # Yield frame in Flask streaming format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# Routing the path for the home page
@app.route('/')
def index():
    return render_template('webcam.html')

# Routing to stream the webcam feed
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Routing the app to the home page
@app.route("/home")
def home():
    return render_template("home.html")

# Routing the app to the image detection page
@app.route("/image")
def image():
    image = cv2.imread("image.jpg")
    image = imutils.resize(image, width=min(500, image.shape[1]))
    
    # Performing object detection using YOLOv5
    results = model(image)
    image = results.render()[0]

    cv2.imshow("Object Detection from Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return render_template("image.html")

# Routing the app to the video detection page
@app.route("/video")
def video():
    cap = cv2.VideoCapture("video.mp4")
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            # Performing object detection using YOLOv5
            results = model(frame)
            frame = results.render()[0]

            cv2.imshow("Object Detection from Video", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cv2.destroyAllWindows()
                break
        else:
            break
    return render_template("video.html")

# Runing the Flask app
if __name__ == '__main__':
    app.run(debug=False)
