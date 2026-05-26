import cv2

try:
    try:
        from fer import FER
    except ImportError:
        from fer.fer import FER
except ImportError as exc:
    raise ImportError(
        "Missing dependency for emotion recognition. Install the required packages with:\n"
        "python -m pip install fer opencv-python tensorflow \"setuptools<81\""
    ) from exc


EMOTION_NAMES = {
    "angry": "Angry",
    "disgust": "Disgust",
    "fear": "Fear",
    "happy": "Happy",
    "sad": "Sad",
    "surprise": "Surprise",
    "neutral": "Neutral",
}


def main():
    detector = FER(mtcnn=False)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Check whether another app is using it.")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Cannot read frame from camera.")
                break

            results = detector.detect_emotions(frame)

            for result in results:
                x, y, w, h = result["box"]
                emotions = result["emotions"]
                emotion, score = max(emotions.items(), key=lambda item: item[1])
                label = f"{EMOTION_NAMES.get(emotion, emotion)} {score:.0%}"

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow("face emotion recognition", frame)

            if cv2.waitKey(1) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
