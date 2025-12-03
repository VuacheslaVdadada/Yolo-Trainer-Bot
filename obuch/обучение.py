import os
import shutil
from ultralytics import YOLO
import json


def train_detector(data_path="./"):
    try:
        print("ОБУЧЕНИЕ")

        # 1. Проверяем наличие необходимых файлов
        classes_file = os.path.join(data_path, "classes.txt")
        notes_file = os.path.join(data_path, "notes.json")
        images_dir = os.path.join(data_path, "images")
        labels_dir = os.path.join(data_path, "labels")

        if not os.path.exists(classes_file):
            return False, "Файл classes.txt не найден", None, None
        if not os.path.exists(notes_file):
            return False, "Файл notes.json не найден", None, None
        if not os.path.exists(images_dir):
            return False, "Папка images не найдена", None, None
        if not os.path.exists(labels_dir):
            return False, "Папка labels не найдена", None, None

        # 2. Читаем классы
        with open(classes_file, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f.readlines() if line.strip()]

        if not classes:
            return False, "Файл classes.txt пустой", None, None

        # 3. Проверяем качество данных
        images = [f for f in os.listdir(images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        '''if len(images) < 50:
            return False, f"Слишком мало изображений для обучения: {len(images)}. Нужно минимум 50", None, None'''

        # 4. Создаем структуру для YOLO
        for folder in ["images/train", "images/val", "labels/train", "labels/val"]:
            os.makedirs(os.path.join(data_path, folder), exist_ok=True)

        # 5. Разделяем данные (80% train, 20% val)
        split_idx = int(len(images) * 0.8)
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        # Перемещаем train данные
        for img in train_images:
            shutil.copy2(
                os.path.join(images_dir, img),
                os.path.join(data_path, "images/train", img)
            )
            label = os.path.splitext(img)[0] + ".txt"
            label_src = os.path.join(labels_dir, label)
            if os.path.exists(label_src):
                shutil.copy2(
                    label_src,
                    os.path.join(data_path, "labels/train", label)
                )

        # Перемещаем val данные
        for img in val_images:
            shutil.copy2(
                os.path.join(images_dir, img),
                os.path.join(data_path, "images/val", img)
            )
            label = os.path.splitext(img)[0] + ".txt"
            label_src = os.path.join(labels_dir, label)
            if os.path.exists(label_src):
                shutil.copy2(
                    label_src,
                    os.path.join(data_path, "labels/val", label)
                )

        # 6. Создаем dataset.yaml с улучшенными параметрами
        dataset_yaml = os.path.join(data_path, "dataset.yaml")
        with open(dataset_yaml, "w", encoding="utf-8") as f:
            f.write(f"""path: {data_path}
train: images/train
val: images/val
nc: {len(classes)}
names: {classes}""")

        # 7. Обучаем модель с улучшенными параметрами
        model = YOLO('yolov8n.pt')

        results = model.train(
            data=dataset_yaml,
            epochs=100,
            imgsz=640,
            device='cpu',
            name='custom_model',
            patience=15,  # Ранняя остановка
            batch=8,  # Размер батча
            lr0=0.01,  # Learning rate
            augment=True,  # Аугментация
            hsv_h=0.015,  # HSV аугментация
            hsv_s=0.7,
            hsv_v=0.4,
            translate=0.1,
            scale=0.5,
            fliplr=0.5,
            mosaic=1.0  # Mosaic аугментация
        )

        # 8. Сохраняем информацию о модели
        json_path = os.path.join(data_path, "model_info.json")
        model_info = {
            "classes": classes,
            "num_classes": len(classes),
            "input_size": 640,
            "model_type": "YOLOv8",
            "training_images": len(train_images),
            "validation_images": len(val_images),
            "epochs": 100,
            "map50": float(results.results_dict.get('metrics/mAP50(B)', 0)),
            "map50_95": float(results.results_dict.get('metrics/mAP50-95(B)', 0))
        }

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(model_info, f, ensure_ascii=False, indent=2)

        # 9. Очистка и сохранение модели
        best_model = "runs/detect/custom_model/weights/best.pt"
        model_path = os.path.join(data_path, "model.pt")

        if os.path.exists(best_model):
            shutil.copy2(best_model, model_path)
        else:
            return False, "Обученная модель не найдена", None, None

        # 10. Очистка временных файлов
        shutil.rmtree("runs", ignore_errors=True)
        files_to_remove = [dataset_yaml, notes_file, classes_file]
        for file in files_to_remove:
            if os.path.exists(file):
                os.remove(file)

        # Удаляем временные папки
        shutil.rmtree(os.path.join(data_path, "images"), ignore_errors=True)
        shutil.rmtree(os.path.join(data_path, "labels"), ignore_errors=True)

        print("✅ Обучение завершено успешно!")
        return True, None, model_path, json_path

    except Exception as e:
        error_msg = f"Ошибка при обучении: {str(e)}"
        print(f"{error_msg}")
        return False, error_msg, None, None


if __name__ == "__main__":
    data_path = "./"
    success, message, model_path, json_path = train_detector(data_path)

    if success:
        print(f"✅ Модель успешно обучена!")
        print(f"📁 Модель сохранена в: {model_path}")
        print(f"📊 Информация о модели: {json_path}")
    else:
        print(f"❌ Ошибка: {message}")