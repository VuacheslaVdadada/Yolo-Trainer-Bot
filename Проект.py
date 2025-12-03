import telebot
from telebot import types
from obuch.обучение import train_detector
import os
import zipfile
import shutil
from testing_model.тестирование import test_detector
from ultralytics import YOLO
import torch
from time import sleep




bot = telebot.TeleBot("")

# Базовая папка для всех пользователей
BASE_OBUCH_PATH = r"C:\Users\Admin\PycharmProjects\PythonProject3\obuch"

m_markup = types.ReplyKeyboardMarkup(resize_keyboard=True, row_width=1)
btn1 = types.KeyboardButton('о боте')
btn2 = types.KeyboardButton('инструкция по созданию модели детектирования')
btn3 = types.KeyboardButton('проверка модели')
btn4 = types.KeyboardButton('обучение модели (в .pt)')
btn5 = types.KeyboardButton('примеры работы модели')
m_markup.add(btn1, btn2, btn3, btn4, btn5 )


def compress_model(model_path, max_size_mb=30):
    try:
        original_size = os.path.getsize(model_path) / (1024 * 1024)
        print(f"📦 Исходный размер модели: {original_size:.1f} MB")

        if original_size <= max_size_mb:
            return model_path


        model = YOLO(model_path)


        compressed_path = model_path.replace('.pt', '_compressed.pt')
        torch.save(model.model.state_dict(), compressed_path)

        compressed_size = os.path.getsize(compressed_path) / (1024 * 1024)
        print(f"📦 Новый размер модели: {compressed_size:.1f} MB")

        if compressed_size <= max_size_mb:

            os.remove(model_path)
            return compressed_path
        else:

            os.remove(compressed_path)
            return model_path

    except Exception as e:
        print(f"❌ Ошибка сжатия модели: {e}")
        return model_path

def get_file_size_mb(file_path):

    return os.path.getsize(file_path) / (1024 * 1024)

def get_user_folder(user_id):

    user_folder = os.path.join(BASE_OBUCH_PATH, f"user_{user_id}")
    if not os.path.exists(user_folder):
        os.makedirs(user_folder)
        print(f"✅ Создана папка пользователя: {user_folder}")
    return user_folder

def test_and_send_results(bot, message, model_path, image_path):
    try:

        result_image_path = os.path.join(
            os.path.dirname(image_path),
            "detected_result.jpg"
        )


        success, error, detections = test_detector(
            model_path=model_path,
            input_image=image_path,
            output_image_path=result_image_path,
            confidence_threshold=30
        )

        if success:

            if os.path.exists(result_image_path):
                with open(result_image_path, 'rb') as photo:
                    bot.send_photo(
                        message.chat.id,
                        photo,
                        caption="🖼️ Результат детекции с bounding boxes"
                    )
            else:
                bot.send_message(message.chat.id, "⚠️ Не удалось создать изображение с детекциями")


            if detections:
                report = "📊 **Найдены объекты:**\n\n"
                class_counts = {}

                for detection in detections:
                    class_name = detection['class_name']
                    confidence = detection['confidence']

                    if class_name not in class_counts:
                        class_counts[class_name] = []
                    class_counts[class_name].append(confidence)

                for class_name, confidences in class_counts.items():
                    avg_confidence = sum(confidences) / len(confidences)
                    report += f"• **{class_name}**: {len(confidences)} шт. (средняя уверенность: {avg_confidence:.1f}%)\n"

                report += f"\n🎯 Всего обнаружено: {len(detections)} объектов"
            else:
                report = "🔍 Объекты не обнаружены"

            bot.send_message(message.chat.id, report, parse_mode='Markdown')


            for temp_file in [image_path, result_image_path, model_path]:
                if os.path.exists(temp_file):
                    os.remove(temp_file)

            return True

        else:
            bot.send_message(message.chat.id, f"❌ Ошибка детекции: {error}")
            return False

    except Exception as e:
        bot.send_message(message.chat.id, f"❌ Ошибка при тестировании: {str(e)}")
        return False

def delete_all_except(folder_path, files_to_keep=[]):
    if not os.path.exists(folder_path):
        return

    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)


        if item in files_to_keep:
            continue

        try:
            if os.path.isfile(item_path):
                os.remove(item_path)
                print(f"🗑️ Удален файл: {item}")
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
                print(f"🗑️ Удалена папка: {item}")
        except Exception as e:
            print(f"❌ Ошибка удаления {item}: {e}")

def cleanup_user_folder(user_id):
    user_folder = get_user_folder(user_id)
    delete_all_except(user_folder)
    print(f"✅ Папка пользователя {user_id} очищена")

def obuchenie_i_otpravka(message):
    try:

        user_folder = get_user_folder(message.from_user.id)
        print(f"Обучение для пользователя: {message.from_user.id}, папка: {user_folder}")


        success, error, model_path, json_path = train_detector(data_path=user_folder)

        if success:

            with open(model_path, 'rb') as model_file:
                bot.send_document(
                    message.chat.id,
                    model_file,
                    caption="🧠 Ваша обученная модель детектора (файл .pt)",
                    visible_file_name="trained_model.pt"
                )


            with open(json_path, 'rb') as json_file:
                bot.send_document(
                    message.chat.id,
                    json_file,
                    caption="📋 Информация о модели (файл .json)",
                    visible_file_name="model_info.json"
                )


            files_to_remove = [model_path, json_path]
            for file_path in files_to_remove:
                if os.path.exists(file_path):
                    os.remove(file_path)


        else:
            bot.send_message(message.chat.id, f"❌ Ошибка обучения: {error}")

    except Exception as e:
        bot.send_message(message.chat.id, f"❌ Ошибка при обучении: {str(e)}")



@bot.message_handler(func=lambda message: message.text == "проверка модели")
def testing(message):
    try:
        user_folder = get_user_folder(message.from_user.id)

        markup = types.ReplyKeyboardMarkup(resize_keyboard=True, row_width=2)
        cancel_btn = types.KeyboardButton('Отменить проверку')
        markup.add(cancel_btn)

        bot.send_message(
            message.chat.id,
            "🔍 **Режим проверки модели**\n\n"
            "Пришлите мне:\n"
            "1. Файл модели (.pt) - **только обученные вами модели**\n"
            "2. Изображение для тестирования\n\n"
            "⚠️ **Ограничения:** \n"
            "• Максимальный размер модели: 30 MB\n"
            "• Поддерживаются только модели v8\n",
            reply_markup=markup,
            parse_mode='Markdown'
        )

        user_files = {
            'model': None,
            'image': None
        }

        def process_test_files(msg):
            nonlocal user_files

            if msg.text == 'Отменить проверку':
                cleanup_user_folder(msg.from_user.id)
                bot.send_message(msg.chat.id, "Проверка отменена", reply_markup=m_markup)
                return

            if msg.document:
                # ЛИМИТ 30 MB для загрузки
                if msg.document.file_size > 30 * 1024 * 1024:
                    bot.send_message(
                        msg.chat.id,
                        f"❌ Файл слишком большой! ({msg.document.file_size / (1024 * 1024):.1f} MB)\n"
                        f"Максимальный размер: 30 MB"
                    )
                    bot.register_next_step_handler(msg, process_test_files)
                    return


                try:
                    file_info = bot.get_file(msg.document.file_id)
                    downloaded_file = bot.download_file(file_info.file_path)
                except Exception as e:
                    bot.send_message(msg.chat.id, f"❌ Ошибка загрузки: {str(e)}")
                    bot.register_next_step_handler(msg, process_test_files)
                    return

                file_name = msg.document.file_name.lower()
                file_path = os.path.join(user_folder, file_name)

                with open(file_path, 'wb') as f:
                    f.write(downloaded_file)

                file_size_mb = get_file_size_mb(file_path)


                if file_size_mb > 30:
                    bot.send_message(
                        msg.chat.id,
                        f"⚠️ Модель большая ({file_size_mb:.1f} MB). Сжимаю до 30 MB..."
                    )

                    compressed_path = compress_model_simple(file_path, max_size_mb=30)
                    compressed_size = get_file_size_mb(compressed_path)

                    if compressed_size <= 30:
                        bot.send_message(msg.chat.id, f"✅ Модель сжата до {compressed_size:.1f} MB")
                        file_path = compressed_path
                        file_size_mb = compressed_size
                    else:
                        bot.send_message(
                            msg.chat.id,
                            f"⚠️ Модель осталась большой ({compressed_size:.1f} MB), но попробую обработать"
                        )

                user_files['model'] = file_path
                bot.send_message(msg.chat.id, f"✅ Модель готова: {file_name} ({file_size_mb:.1f} MB)")

            elif msg.photo:
                try:
                    file_info = bot.get_file(msg.photo[-1].file_id)
                    downloaded_file = bot.download_file(file_info.file_path)
                except Exception as e:
                    bot.send_message(msg.chat.id, f"❌ Ошибка загрузки изображения: {str(e)}")
                    bot.register_next_step_handler(msg, process_test_files)
                    return

                image_path = os.path.join(user_folder, "test_image.jpg")
                with open(image_path, 'wb') as f:
                    f.write(downloaded_file)

                user_files['image'] = image_path
                image_size_mb = get_file_size_mb(image_path)
                bot.send_message(msg.chat.id, f"✅ Изображение сохранено ({image_size_mb:.1f} MB)")


            if user_files['model'] and user_files['image']:
                bot.send_message(msg.chat.id, "✅ Все файлы получены! Выполняю детекцию...")


                test_and_send_results(
                    bot=bot,
                    message=msg,
                    model_path=user_files['model'],
                    image_path=user_files['image']
                )


                cleanup_user_folder(msg.from_user.id)
                bot.send_message(msg.chat.id, "🔙 Возвращаю в меню", reply_markup=m_markup)

            else:

                missing_files = []
                if not user_files['model']:
                    missing_files.append("модель (.pt)")
                if not user_files['image']:
                    missing_files.append("изображение")

                bot.send_message(
                    msg.chat.id,
                    f"📥 Осталось загрузить: {', '.join(missing_files)}!\n"
                    "Пришлите следующий файл или фото",
                    reply_markup=markup
                )
                bot.register_next_step_handler(msg, process_test_files)


        bot.register_next_step_handler(message, process_test_files)

    except Exception as e:
        bot.send_message(message.chat.id, f"❌ Ошибка при запуске проверки: {str(e)}")
        cleanup_user_folder(message.from_user.id)
        bot.send_message(message.chat.id, "🔙 Возвращаю в меню", reply_markup=m_markup)

@bot.message_handler(commands=['start'])
def start(message):

    user_folder = get_user_folder(message.from_user.id)
    bot.send_message(
        message.chat.id,
        "Привет, я бот, который может помочь создать свою модель детективизации",
        reply_markup=m_markup
    )

@bot.message_handler(func=lambda message: message.text == "примеры работы модели")
def primeri(message):
    with open('yolov8n.pt', 'rb') as model_file:
        bot.send_document(
            message.chat.id,
            model_file,
            caption="нано модель yolo",
            visible_file_name="yolov8n.pt"
        )

    with open('kakbilo.jpg', 'rb') as photo:
        bot.send_photo(
            message.chat.id,
            photo,
            caption="📷 Фото без детекции"
        )

    with open('primer.jpg', 'rb') as photo:
        bot.send_photo(
            message.chat.id,
            photo,
            caption="📷 Фото с детекцией"
        )

@bot.message_handler(func=lambda message: message.text == "обучение модели (в .pt)")
def training(message):
    try:

        user_folder = get_user_folder(message.from_user.id)


        cleanup_user_folder(message.from_user.id)


        uploaded_files = []

        markup = types.ReplyKeyboardMarkup(resize_keyboard=True, row_width=2)
        cancel_btn = types.KeyboardButton('Отменить загрузку')
        markup.add(cancel_btn)

        bot.send_message(
            message.chat.id,
            "Присылайте файлы для обучения:\n"
            "• notes.json\n• classes.txt\n• images.zip (для качественной модели нужно не менее 200 изображений)\n• labels.zip\n\n"
            "ZIP архивы будут автоматически распакованы!\n"
            "Для отмены нажмите кнопку ниже",
            reply_markup=markup
        )

        def process_files(msg):
            nonlocal uploaded_files


            if msg.text == 'Отменить загрузку':

                cleanup_user_folder(msg.from_user.id)
                bot.send_message(msg.chat.id, "Загрузка отменена", reply_markup=m_markup)
                return

            if msg.document:
                file_info = bot.get_file(msg.document.file_id)
                downloaded_file = bot.download_file(file_info.file_path)
                file_name = msg.document.file_name


                file_path = os.path.join(user_folder, file_name)
                with open(file_path, 'wb') as f:
                    f.write(downloaded_file)

                if file_name.endswith('.zip'):
                    try:
                        with zipfile.ZipFile(file_path, 'r') as zip_ref:
                            zip_ref.extractall(user_folder)
                        os.remove(file_path)
                        bot.send_message(msg.chat.id, f"✅ Архив распакован: {file_name}")

                        uploaded_files.append(file_name.replace('.zip', ''))
                    except Exception as e:
                        bot.send_message(msg.chat.id, f"❌ Ошибка распаковки: {str(e)}")
                        return
                else:
                    bot.send_message(msg.chat.id, f"✅ Файл сохранен: {file_name}")

                    uploaded_files.append(file_name)

                bot.send_message(msg.chat.id, f"📁 Загружено: {len(uploaded_files)}/4 файлов")


                if len(uploaded_files) > 4:
                    bot.send_message(msg.chat.id,
                                     "❌ Вы загрузили либо не те файлы, либо у некоторых файлов не совпадают названия")

                    cleanup_user_folder(msg.from_user.id)
                    bot.send_message(msg.chat.id, "Загрузка отменена", reply_markup=m_markup)
                    return


                required_files = ['notes.json', 'classes.txt', 'images', 'labels']
                if all(file in uploaded_files for file in required_files):
                    bot.send_message(msg.chat.id,"✅ Все файлы загружены! Начинаю обучение (это может занять много времени)...")
                    obuchenie_i_otpravka(msg)


                    bot.send_message(msg.chat.id, "🔄 Очищаю временные файлы...")
                    cleanup_user_folder(msg.from_user.id)
                    bot.send_message(msg.chat.id, "🔙 Возвращаю вас в меню", reply_markup=m_markup)
                else:
                    bot.send_message(msg.chat.id, "📤 Отправьте следующий файл или нажмите 'Отменить загрузку'")
                    bot.register_next_step_handler(msg, process_files)

        bot.register_next_step_handler(message, process_files)

    except Exception as e:
        bot.send_message(message.chat.id, f"❌ Ошибка: {str(e)}")

        cleanup_user_folder(message.from_user.id)
        bot.send_message(message.chat.id, "🔙 Возвращаю вас в меню", reply_markup=m_markup)

@bot.message_handler(func=lambda message: message.text == 'инструкция по созданию модели детектирования')
def guide(message):
    text1 = """
Установка
pip install label-studio

Запуск
label-studio start"""

    # bot.send_message(message.chat.id, f"<pre>{text}</pre>", parse_mode='HTML')
    bot.send_message(message.chat.id, f"Шаг 1:\nПодготовьте как можно больше изображений того,что будет находить наша модель\n\n\n"
                                      f"Шаг 2:\nОбрабатываем изображения при помощи label studio\n\n"
                                      f"Скачиваем и запускаем label studio в python")
    sleep(1)
    bot.send_message(message.chat.id, f"<pre>{text1}</pre>", parse_mode='HTML')
    sleep(1)
    bot.send_message(message.chat.id, f"\nСоздаем проект и загружаем изображения в него при помощи кнопки 'Import' в правом верхнем углу\n\n"
                                      f"Нажимаем на кнопку 'Settings' чуть выше\n\n"
                                      f"Переходим в вкладку 'Labeling Interface' и нажимаем 'Browse Templates'\n\n"
                                      f"Нажимаем на 'Object Detection with Bounding Boxes' после чего сохраняем изменения и возвращаемся к проекту\n\n"
                                      f"Нажимаем на каждое изображения и выделяем нужные нам объекты своим классом(создаем новые,если нужно)\n\n"
                                      f"Нажимаем 'export', выбираем 'YOLO' и нова нажимаем 'export', после чего у вас начнется загрузка архива \n\n\n"
                                      f"Шаг 3:\nОбучаем модель\n\n"
                                      f"Создаем Папку для обучения модели, в которую распаковываем ранее полученный архив и переносим в нее программу для обучения\n\n\n"
                                      f"Шаг 4:\nРадуемся модели")

    with open("./obuch/обучение.py", 'rb') as file:
        bot.send_document(
            message.chat.id,
            file,
            caption="программа для обучения",
            visible_file_name="обучение.py"
        )

@bot.message_handler(func=lambda message: message.text == 'о боте')
def obote(message):
    text1 = """
🎯 Что умеет бот:
• Обучать модели детекции 

• Тестировать ваши модели на ваших изображениях

• Предоставлять примеры работы YOLO моделей

• Давать пошаговую инструкцию по созданию своих моделей
"""

    text2 = """
🔧 Технические особенности:
• Основан на YOLOv8 — одной из самых современных архитектур для детекции

• Автоматическая обработка данных — бот сам разделяет данные на обучающую и валидационную выборки

• Оптимизация модели — автоматическое сжатие для отправки в Telegram

• Детальные результаты — изображения с bounding boxes и статистика детекции
"""

    text3 = """
⚙️ Требования к данным:
•Минимум 50 изображений для обучения

•Разметка в формате YOLO (txt файлы)

•Классы объектов в файле classes.txt
"""

    text4 = """
📈 Что вы получите:
1.Готовую модель в формате .pt

2.JSON файл с информацией о модели

3.Возможность тестирования на любых изображениях

4.Визуализацию результатов с bounding boxes
"""

    text5 = """
🛡️ Безопасность:
•Каждый пользователь работает в своей изолированной папке

•Все временные файлы автоматически удаляются

•Модели не хранятся на сервере после отправки
"""

    # bot.send_message(message.chat.id, f"<pre>{text}</pre>", parse_mode='HTML')
    bot.send_message(message.chat.id, f"Этот бот — ваш персональный помощник в мире компьютерного зрения и детекции объектов!\n\n")
    sleep(2)
    bot.send_message(message.chat.id, f"<pre>{text1}</pre>", parse_mode='HTML')
    sleep(5)
    bot.send_message(message.chat.id, f"<pre>{text2}</pre>", parse_mode='HTML')
    sleep(5)
    bot.send_message(message.chat.id, f"<pre>{text3}</pre>", parse_mode='HTML')
    sleep(5)
    bot.send_message(message.chat.id, f"<pre>{text4}</pre>", parse_mode='HTML')
    sleep(5)
    bot.send_message(message.chat.id, f"<pre>{text5}</pre>", parse_mode='HTML')

@bot.message_handler(func=lambda message: True)
def echo_all(message):
    bot.reply_to(message, "❌ Проверьте верно ли вы ввели команду")


print("Бот запущен")
bot.polling()