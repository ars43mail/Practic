import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import pandas as pd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import noisereduce as nr
import soundfile as sf
import tempfile
import os
import pygame

audio_data = None
sample_rate = None
file_path = None
original_audio = None
canvas = None
fig = None
ax = None
temp_file_path = None

def voice():
    """Загрузка и сегментация звука (удаление тишины)"""
    global audio_data, sample_rate, file_path, original_audio
    file_path = filedialog.askopenfilename(filetypes=[("Аудио", "*.wav *.mp3 *.ogg")])
    if file_path:
        try:
            audio_data, sample_rate = librosa.load(file_path, sr=None)
            original_audio = audio_data.copy()
            
            intervals = librosa.effects.split(audio_data, top_db=20)
            all_pieces = []
            for start, end in intervals:
                piece = audio_data[start:end]
                all_pieces.append(piece)
            audio_data = np.concatenate(all_pieces)
            
            update_spectrogram()
            messagebox.showinfo("Успех", f"Файл загружен!\nДлительность: {len(audio_data)/sample_rate:.1f} сек")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))


def remove_noise():
    """Очистка от шума с помощью noisereduce"""
    global audio_data, sample_rate
    
    if audio_data is None:
        messagebox.showwarning("", "Сначала загрузите звук!")
        return
    
    try:
        strength = simpledialog.askinteger(
            "Сила очистки", 
            "Введите силу очистки (1-10):\n1 - слабая, 10 - агрессивная",
            minvalue=1, maxvalue=10, initialvalue=5
        )
        if strength is None:
            return
            
        prop_decrease = 0.5 + (strength - 1) * 0.15
        
        messagebox.showinfo("Обработка", "Очищаю от шума...")
        
        noise_sample = audio_data[:int(0.5 * sample_rate)] if len(audio_data) > int(0.5 * sample_rate) else audio_data
        
        clean_audio = nr.reduce_noise(
            y=audio_data,
            sr=sample_rate,
            y_noise=noise_sample,
            prop_decrease=prop_decrease,
            n_fft=2048,
            win_length=2048,
            hop_length=512,
            n_jobs=1
        )
        
        audio_data = clean_audio
        update_spectrogram()
        messagebox.showinfo("Успех", f"Шум удалён!\nСила очистки: {strength}/10")
        
    except Exception as e:
        messagebox.showerror("Ошибка", f"Не удалось очистить шум:\n{str(e)}")


def reset_audio():
    """Вернуть оригинальный звук (без обработки)"""
    global audio_data, original_audio, temp_file_path
    if original_audio is None:
        messagebox.showwarning("", "Нет сохранённого оригинала")
        return
    
    # Удаляем временный файл, если он существует
    if temp_file_path and os.path.exists(temp_file_path):
        try:
            os.unlink(temp_file_path)
            temp_file_path = None
        except:
            pass
    
    audio_data = original_audio.copy()
    update_spectrogram()
    messagebox.showinfo("", "Возвращён оригинальный звук")


def update_spectrogram():
    """Обновление спектрограммы на основном экране"""
    global canvas, fig, ax
    
    if audio_data is None:
        return
    
    try:
        if fig is not None:
            plt.close(fig)
        
        fig, ax = plt.subplots(figsize=(4, 2))
        S = librosa.feature.melspectrogram(y=audio_data, sr=sample_rate, n_mels=128, fmin=500)
        S_dB = librosa.power_to_db(S, ref=np.max)
        librosa.display.specshow(S_dB, sr=sample_rate, x_axis='time', y_axis='mel', fmin=500, ax=ax)
        ax.set_title('Мел-спектрограмма')
        ax.set_xlabel('Время (с)')
        ax.set_ylabel('Частота (Гц)')
        
        if canvas is not None:
            canvas.get_tk_widget().destroy()
        
        canvas = FigureCanvasTkAgg(fig, master=frame_spec)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    except Exception as e:
        messagebox.showerror("Ошибка", f"Не удалось обновить спектрограмму: {e}")


def play_audio():
    """Воспроизведение очищенного звука"""
    global audio_data, sample_rate, temp_file_path
    
    if audio_data is None:
        messagebox.showwarning("", "Сначала загрузите звук!")
        return
    
    try:
        pygame.mixer.init()
        
        # Если есть старый временный файл - удаляем
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
                temp_file_path = None
            except:
                pass
        
        # Создаём новый временный файл
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmpfile:
            sf.write(tmpfile.name, audio_data, sample_rate)
            temp_file_path = tmpfile.name
        
        pygame.mixer.music.load(temp_file_path)
        pygame.mixer.music.play()
        
        messagebox.showinfo("Воспроизведение", "Играет очищенный звук...")
        
        # Ожидаем пока звук играет или пока пользователь не нажмёт ОК
        while pygame.mixer.music.get_busy():
            root.update()
        
        # Удаляем временный файл после воспроизведения
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
                temp_file_path = None
            except:
                pass
        
        pygame.mixer.quit()
        
    except Exception as e:
        messagebox.showerror("Ошибка", f"Не удалось воспроизвести звук:\n{str(e)}")
        # Очищаем временный файл в случае ошибки
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
                temp_file_path = None
            except:
                pass


def shema():
    """Построение мел-спектрограммы (отдельное окно)"""
    global audio_data, sample_rate
    if audio_data is None:
        messagebox.showwarning("", "Сначала загрузите звук!")
        return
    try:
        S = librosa.feature.melspectrogram(y=audio_data, sr=sample_rate, n_mels=128, fmin=500)
        S_dB = librosa.power_to_db(S, ref=np.max)
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(S_dB, sr=sample_rate, x_axis='time', y_axis='mel', fmin=500)
        plt.colorbar(format='%+2.0f dB')
        plt.title('Мел-спектрограмма')
        plt.tight_layout()
        plt.show()
    except Exception as e:
        messagebox.showerror("Ошибка", f"Ошибка при построении: {e}")


def save_cleaned():
    """Сохранить очищенный звук в файл"""
    global audio_data, sample_rate
    if audio_data is None:
        messagebox.showwarning("", "Сначала загрузите звук!")
        return
    try:
        output_path = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("WAV файлы", "*.wav"), ("MP3 файлы", "*.mp3"), ("Все файлы", "*.*")]
        )
        if output_path:
            sf.write(output_path, audio_data, sample_rate)
            messagebox.showinfo("Успех", f"Файл сохранён:\n{output_path}")
    except Exception as e:
        messagebox.showerror("Ошибка", f"Не удалось сохранить:\n{str(e)}")


# --- Интерфейс ---
root = tk.Tk()
root.geometry('500x600')
root.title('Обработка птичьего пения')

style = ttk.Style()

# Основной фрейм для прокрутки (опционально)
main_frame = ttk.Frame(root)
main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

# Кнопки сгруппированы по действиям
ttk.Label(main_frame, text="ШАГ 1: Загрузка", font=('Arial', 10, 'bold')).pack(pady=(0,2))
btn_load = ttk.Button(main_frame, text="Загрузить и сегментировать звук", command=voice)
btn_load.pack(fill='x', pady=(0,5))

ttk.Label(main_frame, text="ШАГ 2: Очистка", font=('Arial', 10, 'bold')).pack(pady=(5,2))
btn_denoise = ttk.Button(main_frame, text="Очистить от шума (noisereduce)", command=remove_noise)
btn_denoise.pack(fill='x', pady=(0,2))
btn_reset = ttk.Button(main_frame, text="Вернуть оригинал", command=reset_audio)
btn_reset.pack(fill='x', pady=(0,5))

# Фрейм для спектрограммы на основном экране
ttk.Label(main_frame, text="Спектрограмма (на основном экране):", font=('Arial', 9, 'bold')).pack(pady=(10,2))
frame_spec = ttk.Frame(main_frame, relief=tk.SUNKEN, borderwidth=2)
frame_spec.pack(fill=tk.BOTH, expand=True, pady=(0,5))
frame_spec.config(height=200)

# Кнопки воспроизведения и сохранения
btn_play = ttk.Button(main_frame, text="▶ Воспроизвести очищенный звук", command=play_audio)
btn_play.pack(fill='x', pady=(0,2))

btn_save = ttk.Button(main_frame, text="4. Сохранить очищенный звук", command=save_cleaned)
btn_save.pack(fill='x', pady=(0,5))

root.mainloop()