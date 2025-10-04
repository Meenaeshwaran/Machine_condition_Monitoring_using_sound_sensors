#!/usr/bin/env python3
#capture_audio.py
import pyaudio
import wave
import numpy as np
import threading
import os
import time
import queue
from datetime import datetime
import socket

# Create a directory for storing raw WAV files if it doesn't exist
os.makedirs("../data/raw", exist_ok=True)

# Audio recording parameters
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 2048  # Number of frames per buffer
RECORD_SECONDS = 5 # Duration of each WAV file

# Create a queue for sharing audio data between threads
audio_queue = queue.Queue(maxsize=100)

# Global flag to control recording
recording = True

class AudioRecorder:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK
        )
        self.frames = []
        self.current_frame_count = 0
        self.frames_per_file = int(RATE / CHUNK * RECORD_SECONDS)
        
    def record_audio(self):
        """Record audio continuously and put frames into the queue."""
        global recording
        print("Starting audio recording...")
        
        try:
            while recording:
                # Read audio data
                data = self.stream.read(CHUNK, exception_on_overflow=False)
                
                # Add to frames buffer for saving to WAV
                self.frames.append(data)
                self.current_frame_count += 1
                
                # Put audio data in the queue for the DB monitoring
                try:
                    audio_queue.put(data, block=False)
                except queue.Full:
                    # If queue is full, remove oldest item
                    audio_queue.get()
                    audio_queue.put(data)
                
                # When we have enough frames for a complete file
                if self.current_frame_count >= self.frames_per_file:
                    # Start a new thread to save the file
                    save_thread = threading.Thread(
                        target=self.save_wav_file,
                        args=(self.frames.copy(),)
                    )
                    save_thread.daemon = True
                    save_thread.start()
                    
                    # Reset frames buffer
                    self.frames = []
                    self.current_frame_count = 0
                    
        except KeyboardInterrupt:
            print("Recording stopped.")
        finally:
            self.cleanup()
    
    def save_wav_file(self, frames):
        """Save the recorded frames to a WAV file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"../data/raw/audio_{timestamp}.wav"
        
        # Save the file
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.p.get_sample_size(FORMAT))
            wf.setframerate(RATE)
            wf.writeframes(b''.join(frames))
        
        print(f"Saved WAV file: {filename}")
    
    def cleanup(self):
        """Close audio stream and terminate PyAudio."""
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.p:
            self.p.terminate()
        print("Audio recording resources released.")

def start_db_monitoring():
    """Start the DB monitoring script by sending audio data via a socket."""
    # First try to connect to the DB monitoring script if it's already running
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_address = ('localhost', 12345)
    
    try:
        # Try to connect to the DB monitoring script
        sock.connect(server_address)
        print("Connected to DB monitoring script.")
        
        # Send audio data to the DB monitoring script
        while recording:
            try:
                # Get audio data from the queue
                data = audio_queue.get(timeout=1)
                # Send the data
                sock.sendall(data)
            except queue.Empty:
                # If queue is empty, wait a bit and try again
                time.sleep(0.1)
            except Exception as e:
                print(f"Error sending data to DB monitoring: {e}")
                break
                
    except ConnectionRefusedError:
        # If connection fails, start the DB monitoring script
        print("DB monitoring script not running. Starting it...")
        import subprocess
        
        # Start the DB monitoring script
        # This assumes db_monitoring.py is in the same directory
        db_monitor_process = subprocess.Popen(["python", "db_monitoring.py"])
        
        # Give it a moment to start up
        time.sleep(2)
        
        # Try to connect again
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect(server_address)
            print("Connected to DB monitoring script.")
            
            # Send audio data to the DB monitoring script
            while recording:
                try:
                    # Get audio data from the queue
                    data = audio_queue.get(timeout=1)
                    # Send the data
                    sock.sendall(data)
                except queue.Empty:
                    # If queue is empty, wait a bit and try again
                    time.sleep(0.1)
                except Exception as e:
                    print(f"Error sending data to DB monitoring: {e}")
                    break
                    
        except Exception as e:
            print(f"Failed to connect to DB monitoring script after starting it: {e}")
    
    finally:
        sock.close()

def main():
    """Main function to start recording and monitoring."""
    global recording
    
    # Create an instance of AudioRecorder
    recorder = AudioRecorder()
    
    try:
        # Create and start the recording thread
        record_thread = threading.Thread(target=recorder.record_audio)
        record_thread.daemon = True
        record_thread.start()
        
        # Create and start the DB monitoring thread
        db_thread = threading.Thread(target=start_db_monitoring)
        db_thread.daemon = True
        db_thread.start()
        
        # Wait for threads to complete (which won't happen unless interrupted)
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\nStopping all threads...")
        recording = False
        # Give threads time to clean up
        time.sleep(1)
        print("Program terminated.")

if __name__ == "__main__":
    main()
