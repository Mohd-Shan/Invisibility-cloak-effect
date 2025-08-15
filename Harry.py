import cv2
import numpy as np

# ----- Configuration -----
# You can tweak these HSV ranges if your lighting is different.
HSV_RANGES = {
    "red": [
        (np.array([0, 120, 70]),  np.array([10, 255, 255])),
        (np.array([170, 120, 70]), np.array([180, 255, 255]))
    ],
    "blue": [
        (np.array([94, 80, 2]),   np.array([126, 255, 255]))
    ],
    "green": [
        (np.array([35, 52, 72]),  np.array([89, 255, 255]))
    ]
}

TARGET_COLOR = "red"

# Morphology kernels
kernel_open  = np.ones((3, 3), np.uint8)
kernel_dilate = np.ones((7, 7), np.uint8)

def build_mask(hsv, color_name):
    ranges = HSV_RANGES[color_name]
    mask = None
    for lower, upper in ranges:
        m = cv2.inRange(hsv, lower, upper)
        mask = m if mask is None else (mask | m)

    # Clean the mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
    mask = cv2.dilate(mask, kernel_dilate, iterations=1)
    return mask

def main():
    global TARGET_COLOR
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    print("Controls:")
    print("  b = capture background   |  q = quit")
    print("  1 = target red, 2 = blue, 3 = green")
    print("Stand out of frame, then press 'b' to capture background.")

    background = None
    bg_captured = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror for a natural selfie view
        frame = cv2.flip(frame, 1)

        # Capture background when user presses 'b'
        key = cv2.waitKey(1) & 0xFF
        if key == ord('b'):
            # Average multiple frames for a cleaner background
            print("Capturing background... hold still & stay out of frame.")
            accum = None
            N = 40
            for _ in range(N):
                ok, f = cap.read()
                if not ok:
                    continue
                f = cv2.flip(f, 1)
                f = cv2.GaussianBlur(f, (7, 7), 0)
                if accum is None:
                    accum = f.astype(np.float32)
                else:
                    cv2.accumulateWeighted(f, accum, 0.1)
                cv2.imshow("Frame", f)
                cv2.waitKey(1)

            background = cv2.convertScaleAbs(accum)
            bg_captured = True
            print("Background captured!")

        if key == ord('1'):
            TARGET_COLOR = "red";   print("Target color -> RED")
        elif key == ord('2'):
            TARGET_COLOR = "blue";  print("Target color -> BLUE")
        elif key == ord('3'):
            TARGET_COLOR = "green"; print("Target color -> GREEN")
        elif key == ord('q'):
            break

        # If background not captured yet, just show the live frame
        if not bg_captured:
            cv2.imshow("Frame", frame)
            continue

        # Process
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = build_mask(hsv, TARGET_COLOR)
        mask_inv = cv2.bitwise_not(mask)

        # Segment out the cloak from the frame
        res_person = cv2.bitwise_and(frame, frame, mask=mask_inv)
        # Put background in place of cloak
        res_bg = cv2.bitwise_and(background, background, mask=mask)

        final = cv2.addWeighted(res_person, 1, res_bg, 1, 0)

        # Show
        cv2.imshow("Invisibility Cloak (Final)", final)
        cv2.imshow("Mask", mask)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()



