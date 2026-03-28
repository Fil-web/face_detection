import cv2
import face_recognition


WINDOW_TITLE = "Live Face Detection"


def main():
    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        raise RuntimeError("Could not open the default webcam.")

    try:
        while True:
            ok, frame = video_capture.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the webcam.")

            # Detect on a smaller image for smoother real-time performance.
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = small_frame[:, :, ::-1]
            face_locations = face_recognition.face_locations(rgb_small_frame)

            for top, right, bottom, left in face_locations:
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                cv2.rectangle(frame, (left, top), (right, bottom), (0, 220, 0), 2)

            face_count = len(face_locations)
            status = f"Faces: {face_count} | Press q to quit"
            cv2.putText(
                frame,
                status,
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 220, 0),
                2,
            )

            cv2.imshow(WINDOW_TITLE, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        video_capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
