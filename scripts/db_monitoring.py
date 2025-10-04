#!/usr/bin/env python3
#db_monitoring.py
import socket
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import threading
import time
import queue
import pyaudio
import os
import signal
import sys

# Import GPIO conditionally to allow code to run on non-Raspberry Pi systems
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    print("RPi.GPIO not available. Running in simulation mode without buzzer functionality.")

# Audio parameters
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 2048

# DB monitoring parameters
WINDOW_SIZE = 5  # Window size in seconds
MAX_DB = 90
MIN_DB = 20

# Thresholds for warnings (in dB)
THRESHOLD_WARNING = 40
THRESHOLD_DANGER = 50

# Buzzer parameters
BUZZER_PIN = 17  # GPIO pin for the buzzer
BUZZER_FREQUENCY = 2000  # Frequency in Hz
BUZZER_DUTY_CYCLE = 50  # Volume (duty cycle)
DANGER_DURATION_THRESHOLD = 5  # Seconds sound must exceed danger threshold to trigger buzzer

# Create a queue for audio data
audio_queue = queue.Queue(maxsize=100)

# Global variables for monitoring
db_history = []
time_history = []
warning_history = []
danger_history = []
current_db = 0
peak_db = 0
avg_db = 0

# Buzzer control variables
danger_start_time = None
buzzer_active = False
buzzer_pwm = None

# Socket server variable
server_socket = None

# Initialize GPIO for buzzer
def setup_buzzer():
    global buzzer_pwm
    if GPIO_AVAILABLE:
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(BUZZER_PIN, GPIO.OUT)
        # Create PWM instance but don't start it yet
        buzzer_pwm = GPIO.PWM(BUZZER_PIN, BUZZER_FREQUENCY)
    else:
        buzzer_pwm = None

# Start the buzzer
def start_buzzer():
    global buzzer_active, buzzer_pwm
    if not buzzer_active:
        if GPIO_AVAILABLE and buzzer_pwm:
            buzzer_pwm.start(BUZZER_DUTY_CYCLE)
        buzzer_active = True
        print("Buzzer activated - DANGER level exceeded for more than 5 seconds!")

# Stop the buzzer
def stop_buzzer():
    global buzzer_active, buzzer_pwm
    if buzzer_active:
        if GPIO_AVAILABLE and buzzer_pwm:
            buzzer_pwm.stop()
        buzzer_active = False
        print("Buzzer deactivated - Sound level back to normal")

# Check if port is in use and kill process if needed
def is_port_in_use(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0

def kill_process_on_port(port):
    if os.name == 'posix':  # Linux/Mac
        try:
            # Find process using the port
            pid_cmd = f"lsof -i :{port} -t"
            pid = os.popen(pid_cmd).read().strip()
            
            if pid:
                print(f"Found process {pid} using port {port}. Terminating...")
                os.system(f"kill -9 {pid}")
                # Wait for process to terminate
                time.sleep(1)
                return True
        except Exception as e:
            print(f"Failed to kill process on port {port}: {e}")
    else:  # Windows
        try:
            # Find process using the port
            pid_cmd = f"netstat -ano | findstr :{port}"
            output = os.popen(pid_cmd).read()
            
            if output:
                # Extract PID from the output
                pid = output.strip().split()[-1]
                print(f"Found process {pid} using port {port}. Terminating...")
                os.system(f"taskkill /PID {pid} /F")
                # Wait for process to terminate
                time.sleep(1)
                return True
        except Exception as e:
            print(f"Failed to kill process on port {port}: {e}")
    
    return False

# Create socket server to receive audio data
def start_socket_server():
    global server_socket
    port = 12345
    
    # Check if port is already in use
    if is_port_in_use(port):
        print(f"Port {port} is already in use. Attempting to free it...")
        if not kill_process_on_port(port):
            # If we couldn't free the port, try a different one
            port = 12346
            print(f"Using alternative port {port}")
    
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_address = ('localhost', port)
    
    try:
        server_socket.bind(server_address)
        server_socket.listen(1)
        print(f"Listening for audio data on {server_address}")
        
        while True:
            # Wait for a connection
            client_socket, client_address = server_socket.accept()
            print(f"Connected to {client_address}")
            
            try:
                # Receive audio data
                while True:
                    data = client_socket.recv(CHUNK * 2)  # 2 bytes per sample for 16-bit audio
                    if not data:
                        break
                    
                    # Put audio data in the queue
                    try:
                        audio_queue.put(data, block=False)
                    except queue.Full:
                        # If queue is full, remove oldest item
                        audio_queue.get()
                        audio_queue.put(data)
            finally:
                client_socket.close()
                print("Connection closed")
    
    except Exception as e:
        print(f"Socket server error: {e}")
    finally:
        if server_socket:
            server_socket.close()

# Calculate dB from audio data
def calculate_db(audio_data):
    # Convert byte data to numpy array
    data = np.frombuffer(audio_data, dtype=np.int16)
    
    # Prevent division by zero with a small epsilon
    epsilon = 1e-10
    
    # Calculate RMS value
    rms = np.sqrt(np.mean(np.square(data.astype(np.float32))))
    
    # Convert to dB
    if rms < epsilon:
        db = MIN_DB
    else:
        # Reference: 1.0 corresponds to maximum amplitude of 16-bit audio
        db = 20 * np.log10(rms / 32767.0)
        
        # Convert to a more familiar scale (calibrated for typical microphones)
        db = db + 90  # Adjust this value based on your microphone sensitivity
    
    # Ensure dB is within reasonable range
    db = max(min(db, MAX_DB), MIN_DB)
    
    return db

# Process audio data and calculate dB levels
def process_audio():
    global current_db, peak_db, avg_db, db_history, time_history, warning_history, danger_history
    global danger_start_time
    
    start_time = time.time()
    db_values = []
    
    while True:
        try:
            # Get audio data from the queue
            audio_data = audio_queue.get(timeout=1)
            
            # Calculate dB level
            db = calculate_db(audio_data)
            
            # Update current dB level
            current_db = db
            db_values.append(db)
            
            # Update histories
            current_time = time.time() - start_time
            db_history.append(db)
            time_history.append(current_time)
            
            # Add warning/danger flags
            if db >= THRESHOLD_DANGER:
                warning_history.append(None)
                danger_history.append(db)
                
                # Check for continuous danger threshold exceeding
                if danger_start_time is None:
                    danger_start_time = time.time()
                elif time.time() - danger_start_time >= DANGER_DURATION_THRESHOLD and not buzzer_active:
                    start_buzzer()
            elif db >= THRESHOLD_WARNING:
                warning_history.append(db)
                danger_history.append(None)
                
                # Reset danger timer if sound drops below danger threshold
                if danger_start_time is not None:
                    danger_start_time = None
                    
                # Stop buzzer if sound drops below danger threshold
                if buzzer_active:
                    stop_buzzer()
            else:
                warning_history.append(None)
                danger_history.append(None)
                
                # Reset danger timer if sound drops below warning threshold
                if danger_start_time is not None:
                    danger_start_time = None
                    
                # Stop buzzer if sound drops below warning threshold
                if buzzer_active:
                    stop_buzzer()
            
            # Keep only data for the plotting window
            if current_time > WINDOW_SIZE:
                # Find indices to keep
                keep_indices = [i for i, t in enumerate(time_history) if t > current_time - WINDOW_SIZE]
                
                # Update histories
                time_history = [time_history[i] for i in keep_indices]
                db_history = [db_history[i] for i in keep_indices]
                warning_history = [warning_history[i] for i in keep_indices]
                danger_history = [danger_history[i] for i in keep_indices]
            
            # Update peak and average dB levels
            if db_values:
                peak_db = max(db_values)
                avg_db = sum(db_values) / len(db_values)
            
            # Limit the size of db_values to avoid memory issues
            if len(db_values) > 1000:
                db_values = db_values[-1000:]
            
        except queue.Empty:
            # If queue is empty, wait a bit and try again
            time.sleep(0.1)
        except Exception as e:
            print(f"Error processing audio data: {e}")

# Update function for the animation
def update_plot(frame):
    global current_db, peak_db, avg_db, db_history, time_history

    # Clear the axis for redrawing
    ax1.clear()
    ax2.clear()
    ax3.clear()
    
    # If we have data to plot
    if db_history and time_history:
        # Plot dB history
        ax1.plot(time_history, db_history, color='#00FFFF', linewidth=2)
        
        # Plot warning and danger points
        for i, (t, w, d) in enumerate(zip(time_history, warning_history, danger_history)):
            if w is not None:
                ax1.plot(t, w, 'yo', markersize=6)
            if d is not None:
                ax1.plot(t, d, 'ro', markersize=6)
        
        # Set y-axis limits
        ax1.set_ylim(MIN_DB, MAX_DB)
        
        # Set x-axis limits to show the last WINDOW_SIZE seconds
        if time_history[-1] > WINDOW_SIZE:
            ax1.set_xlim(time_history[-1] - WINDOW_SIZE, time_history[-1])
        else:
            ax1.set_xlim(0, WINDOW_SIZE)
        
        # Add horizontal lines for thresholds
        ax1.axhline(y=THRESHOLD_WARNING, color='y', linestyle='--', alpha=0.7)
        ax1.axhline(y=THRESHOLD_DANGER, color='r', linestyle='--', alpha=0.7)
        
        # Add labels and grid
        ax1.set_title('Decibel Level Monitoring', fontsize=16, color='white')
        ax1.set_xlabel('Time (seconds)', fontsize=12, color='white')
        ax1.set_ylabel('dB Level', fontsize=12, color='white')
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Update gauge for current dB level
        gauge_min = MIN_DB
        gauge_max = MAX_DB
        gauge_value = current_db
        
        # Calculate angle for the gauge needle
        angle = (gauge_value - gauge_min) / (gauge_max - gauge_min) * 180 - 90
        
        # Draw the gauge
        ax2.set_xlim(-1.1, 1.1)
        ax2.set_ylim(-1.1, 1.1)
        
        # Draw gauge background
        theta = np.linspace(-np.pi/2, np.pi/2, 100)
        x = np.cos(theta)
        y = np.sin(theta)
        ax2.plot(x, y, color='white', linewidth=2)
        
        # Draw colored sections on the gauge
        # Normal (green)
        theta_normal = np.linspace(-np.pi/2, -np.pi/2 + (THRESHOLD_WARNING - MIN_DB)/(MAX_DB - MIN_DB) * np.pi, 50)
        x_normal = np.cos(theta_normal)
        y_normal = np.sin(theta_normal)
        ax2.plot(x_normal, y_normal, color='green', linewidth=6)
        
        # Warning (yellow)
        theta_warning = np.linspace(-np.pi/2 + (THRESHOLD_WARNING - MIN_DB)/(MAX_DB - MIN_DB) * np.pi, 
                                   -np.pi/2 + (THRESHOLD_DANGER - MIN_DB)/(MAX_DB - MIN_DB) * np.pi, 50)
        x_warning = np.cos(theta_warning)
        y_warning = np.sin(theta_warning)
        ax2.plot(x_warning, y_warning, color='yellow', linewidth=6)
        
        # Danger (red)
        theta_danger = np.linspace(-np.pi/2 + (THRESHOLD_DANGER - MIN_DB)/(MAX_DB - MIN_DB) * np.pi, np.pi/2, 50)
        x_danger = np.cos(theta_danger)
        y_danger = np.sin(theta_danger)
        ax2.plot(x_danger, y_danger, color='red', linewidth=6)
        
        # Draw needle
        angle_rad = np.radians(angle)
        needle_x = 0.8 * np.cos(angle_rad)
        needle_y = 0.8 * np.sin(angle_rad)
        ax2.plot([0, needle_x], [0, needle_y], color='#00FFFF', linewidth=3)
        
        # Add a circle at the base of the needle
        circle = plt.Circle((0, 0), 0.05, color='#00FFFF')
        ax2.add_patch(circle)
        
        # Add text for current dB value
        ax2.text(0, -0.5, f"{current_db:.1f} dB", 
                 horizontalalignment='center', 
                 verticalalignment='center', 
                 fontsize=16, 
                 color='white')
                 
        # Add threshold labels
        ax2.text(0.5, 0.2, f"Warning: {THRESHOLD_WARNING} dB", 
                 horizontalalignment='center', 
                 verticalalignment='center', 
                 fontsize=10, 
                 color='yellow')
        ax2.text(0.5, 0.4, f"Danger: {THRESHOLD_DANGER} dB", 
                 horizontalalignment='center', 
                 verticalalignment='center', 
                 fontsize=10, 
                 color='red')
                 
        ax2.set_title('Current Level', fontsize=14, color='white')
        ax2.axis('off')
        
        # Update statistics
        stats_text = (
            f"Peak: {peak_db:.1f} dB\n"
            f"Average: {avg_db:.1f} dB\n"
            f"Current: {current_db:.1f} dB\n\n"
            f"Status: "
        )
        
        # Add status text with appropriate color
        if current_db >= THRESHOLD_DANGER:
            stats_text += "DANGER"
            status_color = 'red'
            # Add time information if approaching buzzer trigger
            if danger_start_time is not None and not buzzer_active:
                time_in_danger = time.time() - danger_start_time
                if time_in_danger < DANGER_DURATION_THRESHOLD:
                    seconds_left = DANGER_DURATION_THRESHOLD - time_in_danger
                    stats_text += f"\nBuzzer in: {seconds_left:.1f}s"
            elif buzzer_active:
                stats_text += "\nBUZZER ACTIVE"
        elif current_db >= THRESHOLD_WARNING:
            stats_text += "WARNING"
            status_color = 'yellow'
        else:
            stats_text += "NORMAL"
            status_color = 'green'
        
        ax3.text(0.5, 0.5, stats_text, 
                 horizontalalignment='center', 
                 verticalalignment='center', 
                 fontsize=14, 
                 color='white')
                 
        # Add the status color rectangle
        status_rect = plt.Rectangle((0.35, 0.1), 0.3, 0.1, color=status_color)
        ax3.add_patch(status_rect)
        
        ax3.set_title('Statistics', fontsize=14, color='white')
        ax3.axis('off')
    
    # Return the plot objects
    return ax1, ax2, ax3

def cleanup():
    global server_socket
    # Close the server socket
    if server_socket:
        try:
            server_socket.close()
            print("Closed server socket")
        except:
            pass
    
    # Clean up GPIO on program exit
    if buzzer_active:
        stop_buzzer()
    if GPIO_AVAILABLE:
        GPIO.cleanup()
        print("Cleaned up GPIO resources")

def signal_handler(sig, frame):
    print("Received signal to terminate. Cleaning up...")
    cleanup()
    sys.exit(0)

def main():
    global ax1, ax2, ax3
    
    # Register signal handlers for proper cleanup
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Set up buzzer
    setup_buzzer()
    
    # Register cleanup handler
    import atexit
    atexit.register(cleanup)
    
    # Start the socket server thread
    socket_thread = threading.Thread(target=start_socket_server)
    socket_thread.daemon = True
    socket_thread.start()
    
    # Start the audio processing thread
    process_thread = threading.Thread(target=process_audio)
    process_thread.daemon = True
    process_thread.start()
    
    # Create the figure and subplots
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(14, 8), facecolor='#1A1A1A')
    gs = GridSpec(2, 2, figure=fig)
    
    # Main plot for dB history
    ax1 = fig.add_subplot(gs[0, :])
    
    # Gauge for current dB level
    ax2 = fig.add_subplot(gs[1, 0])
    
    # Statistics panel
    ax3 = fig.add_subplot(gs[1, 1])
    
    # Set the figure background color
    fig.patch.set_facecolor('#1A1A1A')
    
    # Add a title to the figure
    fig.suptitle('Machine Condition Monitoring - Audio Decibel Analysis', 
                 fontsize=20, 
                 color='white', 
                 fontweight='bold')
    
    # Create the animation
    ani = animation.FuncAnimation(fig, update_plot, interval=100)
    
    # Adjust layout and display the plot
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Program terminated by user")
    finally:
        cleanup()
