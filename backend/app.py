import cv2
from detection import detect_vehicles
from signal_logic import calculate_green_time
from prediction import predict_density
from rerouting import suggest_route
from analytics import save_data
from anpr import extract_number_plate

print("🚦 Urban Pulse Running...")

# Camera start
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

prev_density = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working")
        break

    # 🔥 VEHICLE DETECTION (FIXED)
    density, frame, emergency = detect_vehicles(frame)

    # 📊 PREDICTION
    predicted = predict_density(density, prev_density)

    # 🚦 SIGNAL LOGIC
    green_time = calculate_green_time(density)

    # 🔁 REROUTING
    route = suggest_route(density)

    # 📊 TRAFFIC LEVEL
    if density < 10:
        level = "Low"
    elif density < 20:
        level = "Medium"
    else:
        level = "High"

    # 🚑 EMERGENCY OVERRIDE
    if emergency:
        signal = "GREEN (EMERGENCY)"
    else:
        signal = "GREEN" if density < 20 else "RED"

    # 🔐 ANPR (SAFE)
    try:
        plate_text = extract_number_plate(frame)
    except:
        plate_text = "N/A"

    # 💾 SAVE DATA
    save_data(density)

    prev_density = density

    # 🖥️ DISPLAY TEXT
    cv2.putText(frame, f"Density: {density}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.putText(frame, f"Signal: {signal}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Traffic: {level}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.putText(frame, f"Green Time: {green_time}s", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.putText(frame, route, (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.putText(frame, f"Plate: {plate_text[:10]}", (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # 🖥️ SHOW WINDOW
    cv2.imshow("🚦 Urban Pulse AI Traffic System", frame)

    # ❌ EXIT (ESC key)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# CLEANUP
cap.release()
cv2.destroyAllWindows()