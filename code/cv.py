import cv2
import numpy as np
from keras.models import load_model

prototxt_path='../model/deploy.prototxt'
caffemodel_path='../model/res10_300x300_ssd_iter_140000.caffemodel'

print("Loading models...")
face_model = cv2.dnn.readNetFromCaffe(prototxt=prototxt_path,caffeModel=caffemodel_path)
emotion_model=load_model("../model/fer2013_mini_XCEPTION.102-0.66.hdf5",compile=False)
print("Done")


target_size=emotion_model.input_shape[1:3]
emotion_labels={0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'sad', 5: 'surprise', 6: 'neutral'}
color={0: (0,0,255), 1: (0,0,100), 2: (230,200,0), 3: (0,255,0), 4: (100,0,0), 5: (0,255,255), 6: (255,0,255)}


def detect_emotion(face_img):

    # Turn to gray image to match the model input and resize
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, target_size)

    # normalize
    x = gray.astype("float32")
    x = x / 255.0
    x = (x - 0.5) * 2.0
    x = np.expand_dims(x, axis=0)
    x = np.expand_dims(x, axis=-1)

    # prediction
    preds = emotion_model.predict(x, verbose=0)
    probs = preds[0]                 
    emotion_id = int(np.argmax(probs))
    return emotion_id, probs



def process(image):
    (h, w) = image.shape[:2]
    output=image.copy()
    blob = cv2.dnn.blobFromImage(cv2.resize(image.copy(), (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_model.setInput(blob)
    detections = face_model.forward()
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence>0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            frame=image[startY:endY, startX:endX]
            emotion=detect_emotion(frame)
            text = emotion_labels[emotion]
            y = startY - 10 if startY - 10 > 10 else startY + 10
            res=cv2.rectangle(output, (startX, startY), (endX, endY),color[emotion], 2)
            cv2.putText(output, text, (startX, y),cv2.FONT_HERSHEY_SIMPLEX, 0.45, color[emotion], 2)
    return output

def process_refine(image):

    (h, w) = image.shape[:2]
    output = image.copy()

    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=1.0,
        size=(300, 300),
        mean=(104.0, 177.0, 123.0),
        swapRB=False,
        crop=False
    )

    face_model.setInput(blob)
    detections = face_model.forward()

   # iterate all faces
    for i in range(detections.shape[2]):
        face_conf = detections[0, 0, i, 2]
        if face_conf < 0.5:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype(int)

        # protect the board, which ai tells that can improve accuracy
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        face_roi = image[y1:y2, x1:x2]
        if face_roi.size == 0:
            continue
            
        emotion_id, probs = detect_emotion(face_roi)
        emotion_name = emotion_labels[emotion_id]
        emotion_conf = probs[emotion_id]

        if emotion_conf < 0.5: ## uncertain case
            emotion_name = "uncertain"
            
        draw_color = color[emotion_id]
        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            draw_color,
            4
        )
        label = f"{emotion_name} ({emotion_conf:.2f})"
        y_text = y1 - 10 if y1 > 20 else y1 + 20

        cv2.putText( ## Draw a rectangle around the face and add emotion label
            output,
            label,
            (x1, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            draw_color,
            3
        )

        top3 = np.argsort(probs)[-3:][::-1] # show other possiable predicts
        for idx, eid in enumerate(top3):
            prob_text = f"{emotion_labels[eid]}: {probs[eid]:.2f}"
            cv2.putText(
                output,
                prob_text,
                (x1, y2 + 15 + idx * 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                draw_color,
                1
            )
    return output

def real_time_feed(video):
    cap=cv2.VideoCapture(video)
    res,frame=cap.read()
    print(frame.shape)
    print("Press 'a' to stop...")
    while(True):
        res,frame=cap.read()
        if frame is None:
            break
        output=process(frame)
        cv2.imshow("Emotion detection", output)
        if cv2.waitKey(1) & 0xFF == ord('a'):
            break
    cap.release()
    cv2.destroyAllWindows()

def annotate_video(input_video_path, output_video_path):
    cap = cv2.VideoCapture(input_video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter( #define a video writer
        output_video_path,
        fourcc,
        fps,
        (width, height)
    )

    print("Processing video...")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        output = process_refine(frame)

        writer.write(output)
        frame_count += 1

        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames")

    cap.release()
    writer.release()
    print("Done.")
    print("Output saved to:", output_video_path)

if __name__ == '__main__' :
    annotate_video(input_video_path='../emotions_2.MOV',output_video_path='../emotions_annotated.mp4')
