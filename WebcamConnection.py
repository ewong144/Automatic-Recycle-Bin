import cv2
import numpy as np
import time
from matplotlib import pyplot as plt
from keras.models import load_model

#Function to move the servo arm on the animation
def servoMove(tar_ang, spd = 2):
    global cur_ang
    delta = spd if tar_ang > cur_ang else -spd
    
    for ang in range(cur_ang, tar_ang + delta, delta):
        theta = np.radians(ang)
        x = alength * np.cos(theta)
        y = alength * np.sin(theta)
        
        l.set_data([0,x], [0,y])
        plt.pause(0.05)
    
    cur_ang = tar_ang
    
#initialize the popup display window
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.set_xlim(-4,4)
ax.set_ylim(-4,4)
ax.set_title("Servo Position")
ax.text(3,-0.2, "Metal", fontsize = 10, color = 'black', rotation = 0)
ax.text(-0.4,3.5, "Paper", fontsize = 10, color = 'black', rotation = 0)
ax.text(-3.7,-0.2, "Plastic", fontsize = 10, color = 'black', rotation = 0)
alength = 2.5
l, = ax.plot([],[], 'r-', lw = 3)
cur_ang = 90
plt.ion()
plt.show()
servoMove(90)

#Preprocesses image - includes normalization and RGB to YUV
def frame_preprocess(frame):
        #Resizes the image
        h, w = 480, 426
        H, W = frame.shape[:2]
        start_y = (H-h)//2
        start_x = (W-w)//2
        frame = frame[start_y:start_y+h, start_x:start_x+w, :]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        frame = frame/255.0
        return frame

#Returns the answer
def classify(frame):
    frame = np.expand_dims(frame, axis=0)  # add batch dimension
    predictions = recycling_model.predict(frame)
    index = np.argmax(predictions[0])
    print(predictions)

    if index == 0:
        answer = 'Metal'
    
    elif index == 1:
        answer = 'Paper'
    
    elif index == 2:
        answer = 'Plastic'

    if predictions[0][index] > 0.92:
        print(answer)
        return index

    return -1
    

#Loads the model
recycling_model = load_model('recyclingmodel.h5')
count = 0
last_answer = 0

#Connecting to webcam
cap = cv2.VideoCapture(0)
while cap.isOpened():
    
    #Gets frame and shows frame
    ret, frame = cap.read()
    cv2.imshow('Webcam', frame)

    frame = frame_preprocess(frame)
    frame = (frame - frame.min()) / (frame.max() - frame.min())
    answer = classify(frame)

    #If the model classifies the object as the same object thresh amount of times then it will move the servo
    if answer == last_answer:
        count+= 1
    
    else:
        count = 0
        last_answer = answer
    
    thresh = 5
    if count == thresh:
        if answer == -1:
            continue
    
        elif answer == 0:
            servoMove(0)
        
        elif answer == 1:
            servoMove(90)
        
        elif answer == 2:
            servoMove(180)
        
    #Checks whether q has been hit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

#releases webcam
cap.release()
#closes the frame
cv2.destroyAllWindows()