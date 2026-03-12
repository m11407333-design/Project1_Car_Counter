import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from ultralytics import YOLO
import cv2
import cvzone
import math

from sort import *

cap = cv2.VideoCapture("D:\Project1_car_counter\Videos\cars.mp4") 

model = YOLO("D:\Project1_car_counter\Yolo-Weights\yolov8l.pt")

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]
mask = cv2.imread("D:\Project1_car_counter\mask.png")

tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

limit=[400,297,673,297]
totoalCount=[]

while True:
    success, img = cap.read()
    # 將 mask 縮放成跟當前影片畫面一樣的大小
    mask_resized = cv2.resize(mask, (img.shape[1], img.shape[0]))
    imgGraphics = cv2.imread("D:\Project1_car_counter\graphics.png", cv2.IMREAD_UNCHANGED)
    img=cvzone.overlayPNG(img, imgGraphics, (0,0))
    imgRegion = cv2.bitwise_and(img, mask_resized)

    results = model(imgRegion, stream=True)
    detection=np.empty((0,5))

        
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
            w, h = x2 - x1, y2 - y1
                
            conf = math.ceil((box.conf[0] * 100)) / 100
                
            cls = int(box.cls[0])
            currentclass = classNames[cls]
                
            if currentclass=="car" or currentclass=="truck"  or currentclass=="bus" or currentclass=="motorbike"and conf>0.3:
                #cvzone.putTextRect(img, f'{currentclass} {conf}', 
                               # (max(0, x1), max(35, y1)), scale=0.6, thickness=1,offset=3)
                #cvzone.cornerRect(img, (x1, y1, w, h),l=9,rt=5)
                currentarray=np.array([x1,y1,x2,y2,conf])
                detection=np.vstack((detection,currentarray))

    resultsTracker = tracker.update(detection)
    cv2.line(img, (limit[0], limit[1]), (limit[2], limit[3]), (0, 0, 255), 5)
    for result in resultsTracker:
        x1, y1, x2, y2, id = result
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        print(result)
        w, h = x2 - x1, y2 - y1
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 0))
        cvzone.putTextRect(img, f'{int(id)}', 
                                (max(0, x1), max(35, y1)), scale=2, thickness=3,offset=10)
        cx, cy = x1 + w // 2, y1 + h // 2
        if limit[0] < cx < limit[2] and limit[1] - 15 < cy < limit[1] + 15:
            if totoalCount.count(id) == 0:
                totoalCount.append(id)
                cv2.line(img, (limit[0], limit[1]), (limit[2], limit[3]), (0, 255, 0), 5)
    #cvzone.putTextRect(img, f'Count: {len(totoalCount)}', (50, 50) )
    cv2.putText(img, str(len(totoalCount)), (255, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (50, 50, 255), 8)
    cv2.imshow("Image", img)
    #cv2.imshow("ImageRegion", imgRegion)
    cv2.waitKey(1)