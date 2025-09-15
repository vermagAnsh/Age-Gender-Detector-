

import cv2
import numpy as np

face_net = cv2.dnn.readNetFromTensorflow("opencv_face_detector_uint8.pb", "opencv_face_detector.pbtxt")
age_net = cv2.dnn.readNet("age_net.caffemodel", "age_deploy.prototxt")
gender_net = cv2.dnn.readNet("gender_net.caffemodel", "gender_deploy.prototxt")

age_list = ['(0-4)', '(4-8)', '(8-12)', '(13-22)', '(25-32)', '(33-43)', '(45-56)', '(57-92)']
gender_list = ['Male', 'Female']

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    h, w = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(frame, size=(300, 300), mean=(104, 117, 123), swapRB=False)
    face_net.setInput(blob)
    detections = face_net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.6:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            blob_face = cv2.dnn.blobFromImage(face, 1.0, (227, 227),
                                              (78.4263377603, 87.7689143744, 114.895847746),
                                              swapRB=False)

            gender_net.setInput(blob_face)
            gender_preds = gender_net.forward()
            gender = gender_list[gender_preds[0].argmax()]

            age_net.setInput(blob_face)
            age_preds = age_net.forward()
            age = age_list[age_preds[0].argmax()]

            label = f"{gender}, {age}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Age & Gender Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()











# For youtube live link

# import cv2
# import numpy as np
# import yt_dlp

# def get_youtube_stream_url(yt_url):
#     ydl_opts = {
#         'format': 'best[ext=mp4]/best',
#         'quiet': True,
#     }
#     with yt_dlp.YoutubeDL(ydl_opts) as ydl:
#         info = ydl.extract_info(yt_url, download=False)
#         return info['url'] 

# face_net = cv2.dnn.readNetFromTensorflow("opencv_face_detector_uint8.pb", "opencv_face_detector.pbtxt")
# age_net = cv2.dnn.readNet("age_net.caffemodel", "age_deploy.prototxt")
# gender_net = cv2.dnn.readNet("gender_net.caffemodel", "gender_deploy.prototxt")

# age_list = ['(0-4)', '(4-8)', '(8-12)', '(13-22)', '(25-32)', '(33-43)', '(45-56)', '(57-92)']
# gender_list = ['Male', 'Female']

# youtube_live_url = "https://www.youtube.com/watch?v=Nq2wYlWFucg"
# stream_url = get_youtube_stream_url(youtube_live_url)
# print(" Live stream URL fetched.")

# cap = cv2.VideoCapture(stream_url)

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print(" Failed to read frame. Reconnecting...")
#         cap.release()
#         cv2.waitKey(1000)
#         cap = cv2.VideoCapture(stream_url)
#         continue

#     frame = cv2.resize(frame, (640, 480))
#     h, w = frame.shape[:2]

#     blob = cv2.dnn.blobFromImage(frame, size=(300, 300), mean=(104, 117, 123), swapRB=False)
#     face_net.setInput(blob)
#     detections = face_net.forward()
#     print(f"Detected faces: {detections.shape[2]}")

#     for i in range(detections.shape[2]):
#         confidence = detections[0, 0, i, 2]
#         if confidence > 0.6:
#             box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
#             x1, y1, x2, y2 = box.astype(int)
#             x1, y1 = max(0, x1), max(0, y1)
#             x2, y2 = min(w - 1, x2), min(h - 1, y2)

#             if y2 - y1 < 10 or x2 - x1 < 10:
#                 continue

#             face = frame[y1:y2, x1:x2]
#             blob_face = cv2.dnn.blobFromImage(face, 1.0, (227, 227),
#                                               (78.4263377603, 87.7689143744, 114.895847746),
#                                               swapRB=False)
#             gender_net.setInput(blob_face)
#             gender_preds = gender_net.forward()
#             gender = gender_list[gender_preds[0].argmax()]

#             age_net.setInput(blob_face)
#             age_preds = age_net.forward()
#             age = age_list[age_preds[0].argmax()]

#             label = f"{gender}, {age}"
#             print(f"Detected: {label} | Confidence: {confidence:.2f}")

#             cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#             cv2.putText(frame, label, (x1, y1 - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

#     cv2.imshow("YouTube Age & Gender Detection", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()









