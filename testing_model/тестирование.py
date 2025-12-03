import os
import shutil



def test_detector(model_path, input_image, output_image_path=None, confidence_threshold=30):

    try:

        if not os.path.exists(model_path):
            return False, f"Файл модели не найден: {model_path}", None
        if not os.path.exists(input_image):
            return False, f"Изображение не найдено: {input_image}", None


        if output_image_path is None:
            base_name = os.path.splitext(input_image)[0]
            output_image_path = f"{base_name}-detected.jpg"


        from ultralytics import YOLO


        model = YOLO(model_path)


        results = model.predict(
            source=input_image,
            conf=confidence_threshold / 100.0,
            save=True,
            project=os.path.dirname(output_image_path),
            name="predict_results",
            exist_ok=True
        )

        results_dir = os.path.join(os.path.dirname(output_image_path), "predict_results")
        result_image_with_boxes = None

        if os.path.exists(results_dir):
            for file in os.listdir(results_dir):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    result_image_with_boxes = os.path.join(results_dir, file)

                    shutil.copy2(result_image_with_boxes, output_image_path)
                    break


        if not result_image_with_boxes and len(results) > 0:

            import cv2
            image = cv2.imread(input_image)
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf)
                    class_id = int(box.cls)


                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)


                    label = f"{model.names[class_id]} {confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    cv2.rectangle(image, (x1, y1 - label_size[1] - 10),
                                  (x1 + label_size[0], y1), (0, 255, 0), -1)
                    cv2.putText(image, label, (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)


            cv2.imwrite(output_image_path, image)


        formatted_detections = []
        for result in results:
            for box in result.boxes:
                formatted_detection = {
                    "class_name": model.names[int(box.cls)],
                    "confidence": float(box.conf) * 100,
                    "box_points": box.xyxy[0].tolist()
                }
                formatted_detections.append(formatted_detection)

        print(f"✅ Детекция завершена! Найдено объектов: {len(formatted_detections)}")
        return True, None, formatted_detections

    except Exception as e:
        error_msg = f"Ошибка при детекции: {str(e)}"
        print(f"❌ {error_msg}")
        return False, error_msg, None