import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_number_plate(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

    h, w = thresh.shape
    plate_region = thresh[int(h*0.5):int(h*0.8), int(w*0.3):int(w*0.7)]

    text = pytesseract.image_to_string(plate_region)

    return text.strip()