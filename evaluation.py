
import json
import os
from difflib import SequenceMatcher
from pipeline_inference import recognize_license_plate  


with open("data_test/test_dataset.json", "r", encoding="utf-8") as f:
    gt_data = json.load(f)

image_dir = "data_test/images"

total_plates = 0
correct_plates = 0
char_accuracy_sum = 0
wrong_predictions = []   


for item in gt_data:
    img_file = item["image"]
    gt_annotations = item["annotations"]

    image_path = os.path.join(image_dir, img_file)
    preds = recognize_license_plate(image_path)

    for gt, pred in zip(gt_annotations, preds):  
        gt_text = gt["text"].strip().upper()
        pred_text = pred.strip().upper()

        
        if gt_text == pred_text:
            correct_plates += 1
        else:
            wrong_predictions.append({
                "image": img_file,
                "gt": gt_text,
                "pred": pred_text
            })

        
        ratio = SequenceMatcher(None, gt_text, pred_text).ratio()
        char_accuracy_sum += ratio

        total_plates += 1


plate_accuracy = correct_plates / total_plates if total_plates else 0
char_accuracy = char_accuracy_sum / total_plates if total_plates else 0

print(" End-to-End Evaluation")
print(f"Total license plates: {total_plates}")
print(f"Exact Match Accuracy: {plate_accuracy:.2%}")
print(f"Character-level Accuracy: {char_accuracy:.2%}")


if wrong_predictions:
    print("\nDanh sách ảnh dự đoán sai:")
    for wp in wrong_predictions:
        print(f"[{wp['image']}] GT: {wp['gt']}  -->  Pred: {wp['pred']}")
else:
    print("\n Tất cả ảnh đều dự đoán đúng")
