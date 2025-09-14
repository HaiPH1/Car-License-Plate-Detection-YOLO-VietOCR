

from Load_model_yolo import det_model
from Load_VietOCR import ocr_model
import cv2
from PIL import Image
import os

import os

def recognize_license_plate(image_path, save_dir="outputs/crops"):
    img = cv2.imread(image_path)

    # Tạo thư mục nếu chưa có
    os.makedirs(save_dir, exist_ok=True)

    # Detect biển số bằng YOLO
    results = det_model.predict(img, conf=0.25)[0]

    texts = []
    for i, box in enumerate(results.boxes.xyxy.cpu().numpy()):   
        x1, y1, x2, y2 = map(int, box[:4])
        crop = img[y1:y2, x1:x2]

        # Lưu crop vào folder
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        crop_path = os.path.join(save_dir, f"{base_name}_crop_{i}.jpg")
        cv2.imwrite(crop_path, crop)


        # OCR trực tiếp từ crop
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(crop_rgb)
        

        text = ocr_model.predict(pil_img)
        texts.append(text.strip())

    return texts

if __name__ == "__main__":
    '''image_path = "data_test/images/cars2.png"  
    recognized_texts = recognize_license_plate(image_path, save_dir="outputs/crops")

    for i, text in enumerate(recognized_texts):
        print(f"Detected License Plate {i+1}: {text}")'''


    folder_path = "data_test/images"
    valid_exts = [".jpg", ".jpeg", ".png"]

    for f in os.listdir(folder_path):
        if os.path.splitext(f)[1].lower() in valid_exts:
            img_path = os.path.join(folder_path, f)
            print(f"\nĐang xử lý: {img_path}")
        for i, text in enumerate(recognize_license_plate(img_path), 1):
            print(f"  Biển số {i}: {text}")
